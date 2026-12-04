from contextlib import closing
from decimal import Decimal
from itertools import product
import re
import sqlite3
from types import SimpleNamespace

import pytest

from cardest_doctor.integration.audit_inputs import parse_subquery
from price.sql import parse_sql
from tools.wsp_same_db_export import ExactCounts, _business_draws, _business_grid
from tools.wsp_same_db_preflight import ROLE_DESIGN


class _FixtureCursor:
    def __init__(self, cx):
        self.cursor = cx.cursor()
        self.settings = False

    def execute(self, sql):
        self.settings = sql.startswith("SELECT current_setting(")
        if not self.settings:
            self.cursor.execute(sql)

    def fetchone(self):
        if self.settings:
            return ("on", "repeatable read")
        return self.cursor.fetchone()


@pytest.fixture
def snapshot():
    """A complete synthetic validation tree with missing/NULL FKs and nullable measures."""
    cx = sqlite3.connect(":memory:")
    cx.execute("ATTACH DATABASE ':memory:' AS public")
    edges = [
        ("store_returns", "sr_store_sk", "store", "s_store_sk"),
        ("store_returns", "sr_customer_sk", "customer", "c_customer_sk"),
        ("store_returns", "sr_addr_sk", "customer_address", "ca_address_sk"),
        ("store_returns", "sr_hdemo_sk", "household_demographics", "hd_demo_sk"),
        ("household_demographics", "hd_income_band_sk", "income_band", "ib_income_band_sk"),
    ]
    tables = {
        "store_returns": ["sr_ticket_number", "sr_return_quantity", "sr_store_sk", "sr_customer_sk",
                          "sr_addr_sk", "sr_hdemo_sk"],
        "store": ["s_store_sk"], "customer": ["c_customer_sk"], "customer_address": ["ca_address_sk"],
        "household_demographics": ["hd_demo_sk", "hd_income_band_sk"], "income_band": ["ib_income_band_sk"],
    }
    rows = {
        "store": [(1,), (2,)], "customer": [(1,), (9,)], "customer_address": [(1,), (2,)],
        "household_demographics": [(1, 41), (2, None), (3, 77), (4, 41)], "income_band": [(41,), (42,)],
        "store_returns": [(None if i % 53 == 0 else i // 4, None if i % 7 == 0 else i % 9,
                           (1, 2, None, 4)[i % 4], (1, 9, None)[i % 3], (None, 1, 3, 2)[i % 4],
                           (1, 2, 3, 4, 5, None)[i % 6]) for i in range(1500)],
    }
    for table, cols in tables.items():
        fields = ", ".join(f"{col} INTEGER" for col in cols)
        cx.execute(f"CREATE TABLE public.{table} ({fields})")
        cx.executemany(f"INSERT INTO public.{table} VALUES ({','.join('?' for _ in cols)})", rows[table])
    stats = SimpleNamespace(schema=tables, sizes={t: len(r) for t, r in rows.items()})
    spec = {"fact": "store_returns", "anchor": "sr_ticket_number", "quantity": "sr_return_quantity",
            "tables": sorted(tables), "edges": [{"from": [src, fk], "to": [dst, pk]} for src, fk, dst, pk in edges]}
    client = SimpleNamespace(cursor=_FixtureCursor(cx), connection=SimpleNamespace(cursor=lambda name: closing(cx.cursor())))
    try:
        yield cx, client, stats, spec
    finally:
        cx.close()


def test_exact_counter_handles_nulls_missing_foreign_keys_all_axes_and_two_hop_chain(snapshot):
    cx, client, stats, spec = snapshot
    counter = ExactCounts(client, stats, spec, role="val_judge")
    fact = "store_returns f"
    household = " JOIN household_demographics h ON f.sr_hdemo_sk=h.hd_demo_sk"
    income = " JOIN income_band i ON h.hd_income_band_sk=i.ib_income_band_sk"
    store = " JOIN store s ON s.s_store_sk=f.sr_store_sk"
    from_clauses = [fact, fact + store, fact + household, fact + household + income, fact + household + income + store]
    filters = ["", "f.sr_ticket_number>=64", "f.sr_return_quantity<5", "f.sr_ticket_number=128",
               "f.sr_ticket_number>30 AND f.sr_ticket_number<=321 AND f.sr_return_quantity>=3 AND f.sr_return_quantity<7",
               "f.sr_ticket_number>=80 AND f.sr_ticket_number<80", "f.sr_return_quantity<0",
               "f.sr_ticket_number>=0 AND f.sr_ticket_number<500 AND f.sr_return_quantity>=0"]
    for tables, where in product(from_clauses, filters):
        sql = f"SELECT COUNT(*) FROM {tables}" + (f" WHERE {where}" if where else "")
        want, = cx.execute(sql).fetchone()
        assert counter.check(parse_sql(sql, stats.schema)) == want
    assert counter.metrics["checks"] == len(from_clauses) * len(filters)
    assert counter.metrics["fallback"] == 0


def test_dimensions_keep_unused_rows_and_count_the_standalone_household_income_join(snapshot):
    _, client, stats, spec = snapshot
    counter = ExactCounts(client, stats, spec, role="val_judge")
    assert counter.check(parse_sql("SELECT * FROM income_band")) == 2
    sql = "SELECT * FROM household_demographics h, income_band i WHERE h.hd_income_band_sk=i.ib_income_band_sk"
    assert counter.check(parse_sql(sql)) == 2
    assert counter.metrics["fallback"] == 1


def test_native_aliases_propagated_and_repeated_key_predicates_share_exact_results(snapshot):
    cx, client, stats, spec = snapshot
    counter = ExactCounts(client, stats, spec, role="val_judge")
    first = ("/* joinrel */ SELECT 1 FROM store_returns f, store d WHERE d.s_store_sk=f.sr_store_sk "
             "AND d.s_store_sk=1 AND f.sr_store_sk=1")
    second = "SELECT COUNT(*) FROM store x, store_returns y WHERE y.sr_store_sk=x.s_store_sk AND x.s_store_sk=1"
    native = parse_subquery(first, stats.schema)
    expected, = cx.execute(second).fetchone()
    assert counter.check(native) == expected
    assert counter.check(parse_sql(second, stats.schema)) == expected
    assert (counter.metrics["fallback"], counter.metrics["cache"]) == (1, 1)
    wrong_edge = "SELECT * FROM store s, store_returns f WHERE s.s_store_sk=f.sr_customer_sk"
    assert counter.check(parse_sql(wrong_edge, stats.schema)) == cx.execute(
        wrong_edge.replace("SELECT *", "SELECT COUNT(*)")).fetchone()[0]
    assert counter.metrics["fallback"] == 2


def test_exact_counter_refuses_unregistered_roles_tables_and_out_of_scope_queries(snapshot):
    _, client, stats, spec = snapshot
    with pytest.raises(ValueError, match="development roles"):
        ExactCounts(None, None, {}, role="new_frozen_test")
    with pytest.raises(ValueError, match="physical table"):
        ExactCounts(None, None, dict(spec, tables=[*spec["tables"], "unexpected"]), role="val_judge")
    counter = ExactCounts(client, stats, spec, role="val_judge")
    with pytest.raises(ValueError, match="escapes"):
        counter.count(parse_sql("SELECT * FROM unexpected"))


@pytest.mark.parametrize("pk", [1, None])
def test_exact_counter_rejects_duplicate_or_null_dimension_primary_keys(snapshot, pk):
    cx, client, stats, spec = snapshot
    cx.execute("INSERT INTO public.store VALUES (?)", [pk])
    stats.sizes["store"] += 1
    with pytest.raises(ValueError, match="primary key"):
        ExactCounts(client, stats, spec, role="val_judge")


def test_business_draws_repeat_in_order_and_keep_six_hundred_even_anchors_per_role():
    quantiles = {str(q): 105 + q // 10_000 for bounds in _business_grid() for q in bounds}
    roles, marginals = {}, {}
    for role in ("support", "val_judge"):
        fact, anchor, _, dims = ROLE_DESIGN[role]
        edges = [{"from": ["household_demographics" if dim == "income_band" else fact, f"fk_{dim}"],
                  "to": [dim, "pk"]} for dim in dims]
        roles[role] = {"fact": fact, "anchor": anchor, "edges": edges, "ranges": {anchor: {"min": 2, "max": 160002}}}
        prefix = "cr" if role == "support" else "sr"
        amount = "cr_return_amount" if role == "support" else "sr_return_amt"
        marginals[role] = {field: {"name": name, "scale": 100, "quantiles": quantiles}
                           for field, name in [("amount", amount), ("amount_including_tax", f"{prefix}_return_amt_inc_tax")]}
    plan = {"roles": roles}
    policy = {"quotas": dict.fromkeys(roles, 600), "marginals": marginals}
    first = {role: list(_business_draws(plan, policy, role)) for role in roles}
    assert first == {role: list(_business_draws(plan, policy, role)) for role in reversed(roles)}
    used_tables = {}
    for role, roots in first.items():
        fact, anchor, _, dims = ROLE_DESIGN[role]
        assert len(roots) == len({uid for uid, _ in roots}) == len({sql for _, sql in roots}) == 600
        anchors, used_tables[role] = set(), set()
        for i, (_, sql) in enumerate(roots):
            q = parse_sql(sql)
            assert len(q.joins) == 4 + i % 2
            assert set(q.tables) == {fact, *(dims if i % 2 else dims[:-1])}
            used_tables[role].update(q.tables)
            assert len(q.filters) == 5 and all(p.column.table == fact for p in q.filters)
            ticket, = [p for p in q.filters if p.column.name == anchor]
            assert ticket.op in (">=", "<=") and ticket.value % 2 == 0 and 40002 <= ticket.value <= 120002
            anchors.add(ticket.value)
            for field in marginals[role].values():
                bounds = {p.op: Decimal(str(p.value)) * 100 for p in q.filters if p.column.name == field["name"]}
                assert set(bounds) == {">=", "<="}
                assert bounds[">="] <= bounds["<="]
                assert all(v == v.to_integral_value() for v in bounds.values())
        assert len(anchors) == 600
    assert used_tables["support"].isdisjoint(used_tables["val_judge"])


class _MoneyProjectionCursor(sqlite3.Cursor):
    """Translate only the monetary projection's PostgreSQL bigint cast for this SQL oracle."""

    def execute(self, sql):
        cast = r'\(("[a-z_]+" \* 100)\)::bigint'
        return super().execute(re.sub(cast, r'CAST(ROUND(\1) AS INTEGER)', sql))


def test_business_count_preserves_exact_cents_nulls_join_masks_and_fractional_cent_fallback(snapshot):
    cx, client, stats, spec = snapshot
    fields = ("sr_return_amt", "sr_return_amt_inc_tax")
    for field in fields:
        cx.execute(f"ALTER TABLE public.store_returns ADD COLUMN {field} NUMERIC")
    stats.schema["store_returns"].extend(fields)
    spec["money_columns"] = dict.fromkeys(fields, 100)
    client.connection.cursor = lambda name: closing(cx.cursor(factory=_MoneyProjectionCursor))
    cx.execute("DELETE FROM public.store_returns")
    rows = [(10, "1.05", "1.05", 1, 1), (20, "1.10", "1.10", 2, 2), (30, "1.06", "1.09", 4, 1),
            (40, "1.09", "1.10", None, 3), (50, None, "1.05", 1, 1), (None, "1.05", None, 1, 1),
            (60, "1.04", "1.10", 1, 1), (70, "1.11", "1.10", 1, 1), (None, "1.08", "1.09", 1, 1),
            (80, "1.07", "1.09", 1, 4)]
    cx.executemany("INSERT INTO public.store_returns "
                   "(sr_ticket_number, sr_return_amt, sr_return_amt_inc_tax, sr_store_sk, sr_hdemo_sk) "
                   "VALUES (?,?,?,?,?)", rows)
    stats.sizes["store_returns"] = len(rows)
    counter = ExactCounts(client, stats, spec, role="val_judge")
    rectangle = ("f.sr_return_amt>=1.05 AND f.sr_return_amt<=1.10 AND "
                 "f.sr_return_amt_inc_tax>=1.05 AND f.sr_return_amt_inc_tax<=1.10")
    store = " JOIN store s ON f.sr_store_sk=s.s_store_sk"
    chain = (" JOIN household_demographics h ON f.sr_hdemo_sk=h.hd_demo_sk "
             "JOIN income_band i ON h.hd_income_band_sk=i.ib_income_band_sk")
    cases = [("", rectangle, 6), (store, rectangle, 4), (store + chain, rectangle, 3),
             (store + chain, rectangle + " AND f.sr_ticket_number>=0", 2),
             ("", "f.sr_return_amt=1.05", 2), ("", "f.sr_return_amt=1.10", 1),
             ("", "f.sr_return_amt>1.05 AND f.sr_return_amt<1.10", 4)]
    for joins, filters, expected in cases:
        sql = f"SELECT COUNT(*) FROM store_returns f{joins} WHERE {filters}"
        assert cx.execute(sql).fetchone() == (expected,)
        assert counter.check(parse_sql(sql, stats.schema)) == expected
    assert counter.metrics["fast"] == len(cases) and counter.metrics["fallback"] == 0

    for filters, expected in [("f.sr_return_amt>=1.055 AND f.sr_return_amt<1.10", 4),
                              ("f.sr_return_amt=1.055", 0)]:
        sql = f"SELECT COUNT(*) FROM store_returns f WHERE {filters}"
        assert cx.execute(sql).fetchone() == (expected,)
        assert counter.count(parse_sql(sql, stats.schema)) == expected
    assert counter.metrics["fallback"] == 2
