import contextlib
from copy import deepcopy
from hashlib import sha256
import json
import sqlite3

import pytest

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNAdapter, MSCNExample
from cardest_doctor.adapters.price_adapter import PRICEAdapter
from cardest_doctor.experiment import freeze_id
from cardest_doctor.integration.audit_inputs import (
    AuditInputSource, PostgreSQLInputs, TruthCache, _select, _semantic_key, filtered_cartesian_bound,
    parse_subquery, snapshot_count)
from price.features import build_stats
from price.model import ModelConfig, PRICE
from price.sql import parse_sql


ROOT = "SELECT COUNT(*) FROM a,b,c WHERE a.k=b.k AND b.k=c.k AND a.k>0"
SUB = "/* (b,a) */ SELECT COUNT(*) FROM b bb,a aa WHERE aa.k=bb.k AND bb.k>0"
ONE = "SELECT * FROM a WHERE a.k>0"
CANON_ROOT = "/* (c,a,b) */ SELECT 1 FROM c x,a y,b z WHERE x.k=y.k AND z.k=x.k AND x.k>0"
KEYS = [SUB, ONE, CANON_ROOT]


class LocalCounts:
    def __init__(self):
        self.calls = 0
        self.estimates = 0
        self.db = sqlite3.connect(":memory:")
        self.db.execute("ATTACH DATABASE ':memory:' AS public")
        for name in 'abc':
            self.db.execute(f"CREATE TABLE public.{name}(k integer)")
            self.db.executemany(f"INSERT INTO public.{name} VALUES(?)", [(1,), (1,), (2,)])

    def count(self, q):
        self.calls += 1
        return self.db.execute(_select(q, True)).fetchone()[0]

    def estimate(self, q):
        self.estimates += 1
        return 4


def test_exact_counts_sql_key_mapping_identity_and_resume(tmp_path):
    for t in 'abc':
        (tmp_path / (t + '.csv')).write_text('k\n1\n1\n2\n')
    q = parse_sql(ROOT)
    stats = build_stats(tmp_path, bins=4, joins=tuple(q.joins) + parse_sql(CANON_ROOT.replace("SELECT 1", "SELECT *")).joins)
    adapter = PRICEAdapter(PRICE(ModelConfig.tiny(4)))
    iid = freeze_id(adapter)
    row = {"sql": ROOT, "truth": 9., "candidate": 100., "baseline": 100.}
    request = {"schema": 1, "baseline_id": iid, "candidate_id": iid, "rows": {s: {"0": row} for s in ("golden", "blind")}}
    backend = LocalCounts()
    path = tmp_path / "seen.sqlite"
    try:
        with contextlib.closing(AuditInputSource(request, stats, adapter, adapter, backend, cache_path=path,
                                                snapshot_id="data-v1")) as src:
            vectors = src("golden", "0", KEYS)
            assert vectors["root_key"] == CANON_ROOT
            assert vectors["truth"] == {CANON_ROOT: 9, ONE: 3, SUB: 5}
            assert vectors["candidate"][ONE] == 3
            assert vectors["candidate"][CANON_ROOT] == 100.
            assert vectors["candidate"][SUB] == vectors["baseline"][SUB]
            assert backend.calls == 3 and backend.estimates == 1
        with contextlib.closing(AuditInputSource(request, stats, adapter, adapter, backend, cache_path=path,
                                                snapshot_id="data-v1")) as src:
            assert src("golden", "0", KEYS) == vectors
            assert backend.calls == 3
            row["truth"] = 10.
            with pytest.raises(ValueError, match="root COUNT"):
                src("golden", "0", KEYS)
            row["truth"] = 9.
            with pytest.raises(ValueError, match="semantic root"):
                src("golden", "0", [SUB])
            file = tmp_path / "trusted.json"
            file.write_text(json.dumps({"schema": 1, "snapshot_id": "other", "rows": [{"sql": ONE, "truth": 3}]}))
            checksum = sha256(file.read_bytes()).hexdigest()
            with pytest.raises(ValueError, match="snapshot"):
                src.import_verified(file, checksum)
        # Scope-local P-error does not change the official Q-error label. Both counts
        # are bound into the evidence; exact strict mode above still rejects drift.
        snapshot = "a" * 64
        request["local_plan_snapshot_id"] = snapshot
        row["truth"] = 10.
        with pytest.raises(ValueError, match="differ"):
            AuditInputSource(request, stats, adapter, adapter, backend, cache_path=path, snapshot_id=snapshot)
        with contextlib.closing(AuditInputSource(request, stats, adapter, adapter, backend, cache_path=path,
                                                snapshot_id=snapshot, local_plan_truth=True)) as source:
            vectors = source("golden", "0", KEYS)
            assert vectors["truth"][CANON_ROOT] == 9 and row["truth"] == 10.
            assert vectors["local_plan_truth"] == {"snapshot_id": snapshot, "reference_root_truth": 10.,
                                                   "measured_root_truth": 9}
            assert source.counters["root_label_differences"] == 1
        with contextlib.closing(TruthCache(path, "other-data")) as cache:
            assert cache.get(_semantic_key(q)) is None
    finally:
        backend.db.close()


def test_query_only_mscn_input_keeps_bound_roots_and_exact_single_table_counts(tmp_path):
    schema = {name: ["k"] for name in "abc"}
    baseline = MSCNAdapter(MSCN(1, 1, 1, hidden=2, log_max=3.))
    candidate = MSCNAdapter(deepcopy(baseline.model))
    candidate.apply_patch({"kind": "row_scale", "layer": "output", "factors": [0.5]})
    sample = MSCNExample(samples=[[1.], [1.]], predicates=[[1.]], joins=[[1.]])
    encoded = []

    def encode(query):
        encoded.append(query)
        return sample

    row = {"sql": ROOT, "truth": 9., "baseline": 14., "candidate": 11.}
    request = {"schema": 1, "baseline_id": freeze_id(baseline), "candidate_id": freeze_id(candidate),
               "rows": {split: {"0": row} for split in ("golden", "blind")}}
    backend = LocalCounts()
    with contextlib.closing(backend.db):
        with contextlib.closing(AuditInputSource(request, None, baseline, candidate, backend,
                                               cache_path=tmp_path / "counts.sqlite", snapshot_id="data-v1",
                                               schema=schema, proper_encoder=encode)) as source:
            vectors = source("blind", "0", KEYS)
            assert encoded == [parse_subquery(SUB, schema)]
            assert backend.calls == 3 and backend.estimates == 0
            assert source.counters["pg_explains"] == 0
            assert vectors["truth"] == {CANON_ROOT: 9, ONE: 3, SUB: 5}
            for arm, model in (("baseline", baseline), ("candidate", candidate)):
                assert vectors[arm] == {CANON_ROOT: row[arm], ONE: 3,
                                        SUB: model.predict([sample], return_raw_log=False)[0]}


def test_read_only_driver_uses_select_1_explain_instead_of_count_aggregate():
    class Cursor:
        def __init__(self):
            self.commands = []
        def execute(self, query, args=None):
            self.commands.append(query)
        def fetchone(self):
            return ([{"Plan": {"Node Type": "Seq Scan", "Plan Rows": 47}}],)
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
    class Connection:
        def __init__(self):
            self.cur = Cursor()
        def cursor(self):
            return self.cur
        def commit(self):
            pass
        def rollback(self):
            pass
    conn = Connection()
    backend = PostgreSQLInputs(conn, conn)
    assert backend.estimate(parse_sql(ONE)) == 47
    assert "READ ONLY" in conn.cur.commands[0]
    assert conn.cur.commands[-1].startswith('EXPLAIN (FORMAT JSON) SELECT 1 FROM')
    assert "COUNT" not in conn.cur.commands[-1]


def test_filtered_cartesian_product_keeps_exact_integer_counts():
    q = parse_sql(ROOT)
    counts = iter((2**60 + 1, 2**61 + 3, 11))
    counted = []

    def count(single):
        counted.append(single)
        return next(counts)

    assert filtered_cartesian_bound(q, count) == (2**60 + 1) * (2**61 + 3) * 11
    assert [query.tables for query in counted] == [("a",), ("b",), ("c",)]
    assert [query.filters for query in counted] == [q.filters, (), ()]
    assert all(not query.joins for query in counted)
    assert filtered_cartesian_bound(q, lambda _: 0) == 0
    with pytest.raises(ValueError, match="nonnegative integer"):
        filtered_cartesian_bound(q, lambda _: True)


def test_filtered_bound_receipt_and_snapshot_cache(tmp_path, monkeypatch):
    for table in "abc":
        (tmp_path / (table + ".csv")).write_text("k\n1\n1\n2\n")
    root = parse_sql(ROOT)
    stats = build_stats(tmp_path, bins=4, joins=root.joins + parse_subquery(CANON_ROOT, None).joins)
    baseline = PRICEAdapter(PRICE(ModelConfig.tiny(4)))
    candidate = PRICEAdapter(deepcopy(baseline.model))
    candidate.apply_patch({"kind": "filtered_cartesian"})
    predict = candidate.predict

    def predict_bounded(rows, **kwargs):
        assert [row.filtered_cartesian_bound for row in rows] == [15]
        return predict(rows, **kwargs)

    monkeypatch.setattr(candidate, "predict", predict_bounded)
    parent = {"sql": ROOT, "truth": 9, "baseline": 100, "candidate": 27}
    single = {"sql": ONE, "truth": 3, "baseline": 100, "candidate": 3}
    request = {"schema": 1, "baseline_id": freeze_id(baseline), "candidate_id": freeze_id(candidate),
               "rows": {role: {"parent": parent, "single": single} for role in ("golden", "blind")}}
    backend = LocalCounts()
    with contextlib.closing(backend.db):
        backend.db.executemany("INSERT INTO public.a VALUES(?)", [(0,), (0,)])
        with contextlib.closing(AuditInputSource(request, stats, baseline, candidate, backend,
                                                cache_path=tmp_path / "counts.sqlite", snapshot_id="data-v1")) as source:
            vectors = source("golden", "parent", KEYS)
            # The planner moves the root predicate from a to c. Filtering a,
            # as the original root does, yields 3 × 3 × 3 rather than 5 × 3 × 3.
            assert vectors["filtered_cartesian_bounds"] == {CANON_ROOT: 27, SUB: 15}
            assert vectors["truth"][CANON_ROOT] == 9
            assert source("golden", "single", [ONE])["filtered_cartesian_bounds"] == {ONE: 3}
            assert snapshot_count(parse_subquery(ONE, None), cache=source.cache) == 3
            with pytest.raises(ValueError, match="exact row count missing"):
                snapshot_count(parse_sql("SELECT * FROM a WHERE k > 1"), cache=source.cache)
            measured = backend.calls
            assert source("blind", "parent", KEYS) == vectors
            assert backend.calls == measured


def test_no_query_stacking_and_semantic_equivalence():
    schema = {"a":["k"], "b":["k"], "c":["k"]}
    assert _semantic_key(parse_sql(ROOT)) == _semantic_key(parse_subquery(CANON_ROOT, schema))
    assert _semantic_key(parse_sql(ROOT)) != _semantic_key(parse_sql(ROOT.replace(">0", ">1")))
    with pytest.raises(ValueError):
        parse_subquery("SELECT COUNT(*) FROM a; DELETE FROM a", schema)
