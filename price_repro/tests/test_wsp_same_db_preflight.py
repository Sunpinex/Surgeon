from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from threading import Barrier
from types import SimpleNamespace

import pytest

from price.sql import parse_sql
from tools import wsp_same_db_preflight as preflight
from tools.wsp_same_db_preflight import allocate_regions, scan_workload
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql


QUOTAS = {"support": 600, "val_judge": 600, "new_frozen_test": 600, "golden": 500}


def _tables(prefix, size):
    return tuple(f"{prefix}{i}" for i in range(size))


def test_scan_counts_distinct_sql_semantics_without_interpreting_labels(tmp_path):
    workload = tmp_path / "queries.sql"
    workload.write_text(
        "SELECT * FROM alpha a, beta b WHERE a.id=b.id AND a.score>4 || 12\n"
        "SELECT COUNT(*) FROM beta y, alpha x WHERE 4<x.score AND y.id=x.id || ignored\n"
        "SELECT * FROM alpha a, beta b WHERE a.id=b.id AND a.score>5 || -31\n"
        "SELECT * FROM gamma, delta WHERE gamma.id=delta.id || SELECT * FROM decoy\n",
        encoding="utf-8",
    )

    assert scan_workload(workload) == Counter({("alpha", "beta"): 2, ("delta", "gamma"): 1})


@pytest.mark.parametrize("golden_depth", [2, 8])
def test_allocate_combines_small_templates_and_keeps_singletons_exclusive(golden_depth):
    left = _tables("a", 5)
    right = (*left[:-1], "a5")
    counts = {left: 300, right: 300, _tables("b", 6): 600, _tables("c", 7): 600,
              _tables("g", golden_depth): 500, _tables("h", 5): 2_000}
    forbidden = {"h0"}

    regions = allocate_regions(counts, forbidden, QUOTAS)

    assert regions is not None and regions.keys() == QUOTAS.keys()
    for first, second in combinations(regions.values(), 2):
        assert set(first).isdisjoint(second)
    for role, tables in regions.items():
        assert set(tables).isdisjoint(forbidden)
        capacity = sum(count for root, count in counts.items()
                       if set(root).issubset(tables)
                       and (len(root) >= 2 if role == "golden" else 5 <= len(root) <= 7))
        assert capacity >= QUOTAS[role]


@pytest.mark.parametrize("last_depth", [4, 8])
def test_deep_quota_requires_five_through_seven_tables(last_depth):
    counts = {_tables("a", 5): 600, _tables("b", 7): 600,
              _tables("c", last_depth): 600, _tables("g", 2): 500}

    assert allocate_regions(counts, set(), QUOTAS) is None


def test_shared_single_table_prevents_allocating_all_four_roles():
    counts = {_tables("a", 5): 600, _tables("b", 5): 600,
              _tables("c", 5): 600, ("c0", "gold"): 500}

    assert allocate_regions(counts, set(), QUOTAS) is None


def test_allocator_can_skip_the_largest_template_to_preserve_all_roles():
    deep_roots = [_tables(prefix, 5) for prefix in ("a", "b", "c")]
    blocking_root = ("a0", "b0", "c0", "d0", "e0")
    counts = {blocking_root: 50_000, **dict.fromkeys(deep_roots, 600), _tables("g", 2): 500}

    regions = allocate_regions(counts, set(), QUOTAS)

    assert regions is not None
    for root in deep_roots:
        assert any(set(root).issubset(regions[role]) for role in QUOTAS if role != "golden")
    assert set(_tables("g", 2)).issubset(regions["golden"])


def test_golden_needs_500_multitable_roots_after_historical_exclusions():
    counts = {_tables("a", 5): 600, _tables("b", 5): 600, _tables("c", 5): 600,
              _tables("g", 2): 499, ("extra",): 10_000, ("history", "unused"): 500}

    assert allocate_regions(counts, {"history"}, QUOTAS) is None


def test_seeded_draws_keep_unique_odd_fact_thresholds_and_all_subgraphs_exclusive():
    roles = {}
    for role, (fact, anchor, quantity, dimensions) in preflight.ROLE_DESIGN.items():
        edges = []
        for dimension in dimensions:
            source = "household_demographics" if dimension == "income_band" else fact
            edges.append({"from": [source, f"fk_{dimension}"], "to": [dimension, "id"]})
        roles[role] = {
            "fact": fact, "anchor": anchor, "quantity": quantity, "edges": edges,
            "maximum_draws": 12, "ranges": {anchor: {"min": 10, "max": 80},
                                            quantity: {"min": 2, "max": 4}},
        }
    plan = {"seed": 2024, "roles": roles}
    first = {role: list(preflight.draws(plan, role)) for role in roles}
    second = {role: list(preflight.draws(plan, role)) for role in reversed(roles)}
    assert first == second
    assert first["support"] != list(preflight.draws({**plan, "seed": 2025}, "support"))

    role_subgraphs = {}
    for role, roots in first.items():
        role_spec = roles[role]
        thresholds = set()
        subgraphs = set()
        assert len(roots) == len({uid for uid, _ in roots}) == role_spec["maximum_draws"]
        for index, (_, sql) in enumerate(roots):
            query = parse_sql(sql)
            expected_width = 2 if role == "golden" else 5 + index % 2
            assert len(query.tables) == expected_width
            assert len(query.filters) == 2
            by_column = {(p.column.table, p.column.name): p for p in query.filters}
            anchor = by_column[role_spec["fact"], role_spec["anchor"]]
            quantity = by_column[role_spec["fact"], role_spec["quantity"]]
            assert anchor.op in {">=", "<="} and 10 <= anchor.value <= 80 and anchor.value % 2 == 1
            assert quantity.op in {">=", "<="} and 2 <= quantity.value <= 4
            thresholds.add(anchor.value)
            subgraphs.update(frozenset(child.tables) for child in connected_subqueries(query))
        assert len(thresholds) == len(roots)
        all_tables = {edge[side][0] for edge in role_spec["edges"] for side in ("from", "to")}
        assert all(frozenset([table]) in subgraphs for table in all_tables)
        role_subgraphs[role] = subgraphs
    for left, right in combinations(role_subgraphs.values(), 2):
        assert left.isdisjoint(right)


def test_concurrent_save_publishes_one_complete_receipt_without_overwriting(tmp_path):
    receipt = tmp_path / "receipt.json"
    writers = 8
    gate = Barrier(writers)

    def publish(index):
        gate.wait(timeout=10)
        try:
            return index, preflight._save(receipt, {"writer": index, "items": [index] * 300})
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=writers) as pool:
        outcomes = list(pool.map(publish, range(writers)))
    (winner, digest), = [result for result in outcomes if result is not None]
    payload = receipt.read_bytes()
    assert digest == sha256(payload).hexdigest()
    assert json.loads(payload) == {"writer": winner, "items": [winner] * 300}
    with pytest.raises(FileExistsError):
        preflight._save(receipt, {"replacement": True})
    assert receipt.read_bytes() == payload
    assert set(tmp_path.iterdir()) == {receipt}


def test_native_protocol_rejects_a_fake_client_before_database_access(tmp_path):
    from price.stats import DatabaseStats
    from wsp_card.adapters import PRICEAdapter

    fake = SimpleNamespace(deployment={"deployment_manifest_sha256": "test-engine", "preserve_hash_mem": True})
    stats = DatabaseStats(40, {}, {}, {})
    adapter = object.__new__(PRICEAdapter)
    with pytest.raises(ValueError, match="requires native PostgreSQL"):
        preflight.qualify_native_protocol(fake, stats, adapter, [("parent", "SELECT * FROM alpha")],
                                          database="test", engine_sha256="test-engine", data_directory=tmp_path)


def test_golden_counts_replayed_roots_without_requiring_a_child():
    results = [{"root": "replayed", "child": "not_required"},
               {"root": "native_replay_refused", "child": "not_required"}]

    assert preflight._counts(results, golden=True) == {
        "rows": 2, "root": {"replayed": 1, "native_replay_refused": 1},
        "child": {"not_required": 2}, "qualified": 1,
    }


def test_role_receipt_separates_parent_child_failures_and_full_batch_tail(tmp_path, monkeypatch):
    from cardest_doctor.framework import pilot_client
    from wsp_card.adapters import PRICEAdapter

    role = "support"
    spec = {
        "quota": 2, "maximum_draws": 6, "fact": "fact", "anchor": "ticket", "quantity": "qty",
        "edges": [{"from": ["fact", f"fk_{dim}"], "to": [dim, "id"]} for dim in "abcde"],
        "ranges": {"ticket": {"min": 1, "max": 50}, "qty": {"min": 1, "max": 3}},
    }
    plan = {"runtime": str(tmp_path), "statistics": "stub", "seed": 2024, "batch": 3,
            "database": "fixture", "engine_sha256": "test-engine", "roles": {role: spec}}
    (tmp_path / "provision_receipt.json").write_text(json.dumps({"engine_manifest": "fixture", "config": {}}))
    monkeypatch.setattr(preflight, "_load_registration", lambda *args: plan)
    monkeypatch.setattr(preflight, "_check_live", lambda *args: None)
    monkeypatch.setattr(preflight.DatabaseStats, "load", lambda *_: object())
    monkeypatch.setattr(PRICEAdapter, "from_checkpoint", lambda *args, **kwargs: object())
    monkeypatch.setattr(pilot_client, "PilotClient", lambda config: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(preflight.torch, "set_num_threads", lambda _: None)
    monkeypatch.setenv("DOCTOR_PG_ENGINE_MANIFEST", "fixture")
    monkeypatch.setenv("PGPASSFILE", "fixture")
    roots = list(preflight.draws(plan, role))
    statuses = [("replayed", "unsupported_native"), ("unbounded_baseline", "replayed"),
                ("replayed", "replayed"), ("replayed", "replayed"),
                ("unsupported_native", "unsupported_native"), ("replayed", "replayed")]
    responses = {}
    for (uid, sql), (root_status, child_status) in zip(roots, statuses, strict=True):
        child = next(q for q in connected_subqueries(parse_sql(sql)) if len(q.tables) == 2 and "fact" in q.tables)
        responses[uid] = {"uid": uid, "root": root_status, "child": child_status, "child_sql": render_count_sql(child)}
    calls = []

    def replay_fixture(client, stats, adapter, group, **kwargs):
        calls.append(tuple(uid for uid, _ in group))
        return [responses[uid] for uid, _ in group]

    monkeypatch.setattr(preflight, "qualify_native_protocol", replay_fixture)
    output = tmp_path / "result"
    for _ in range(2):
        assert preflight.run_role(tmp_path / "unused", "fixture-pin", role, output) is True
    assert calls == [tuple(uid for uid, _ in roots[:3]), tuple(uid for uid, _ in roots[3:])]

    receipt = json.loads((output / "support.json").read_bytes())
    assert receipt["selected_in_registration_order"] == {
        "rows": 4, "root": {"replayed": 3, "unbounded_baseline": 1},
        "child": {"replayed": 3, "unsupported_native": 1}, "qualified": 2,
    }
    assert receipt["measured_including_batch_tail"] == {
        "rows": 6, "root": {"replayed": 4, "unbounded_baseline": 1, "unsupported_native": 1},
        "child": {"replayed": 4, "unsupported_native": 2}, "qualified": 3,
    }
    assert set(receipt["batches"]) == {"support-0000.json", "support-0003.json"}
    for filename, digest in receipt["batches"].items():
        assert sha256((output / filename).read_bytes()).hexdigest() == digest


def _batch_fixture(selected, tail, *, golden=False):
    def totals(pairs):
        expanded = [(root, child) for root, child, amount in pairs for _ in range(amount)]
        qualified = sum(root == "replayed" and (golden or child == "replayed") for root, child in expanded)
        return {"rows": len(expanded), "qualified": qualified,
                "root": dict(Counter(root for root, _ in expanded)),
                "child": dict(Counter(child for _, child in expanded))}

    return {"binding": {}, "selected": totals(selected), "measured": totals(selected + tail),
            "outcomes": {"selected": selected, "tail": tail}}


@pytest.mark.parametrize(("selected", "tail", "golden", "remaining", "expected_rows"), [
    ([["native_replay_refused", "replayed", 1], ["replayed", "replayed", 2]],
     [["replayed", "unsupported_native", 2]], False, 2, 5),
    ([["replayed", "unsupported_native", 3]], [], False, 2, 3),
    ([["native_replay_refused", "not_required", 1], ["replayed", "not_required", 1]],
     [["replayed", "not_required", 2]], True, 1, 4),
])
def test_validate_batch_accepts_exact_quota_and_exhausted_draws(selected, tail, golden, remaining, expected_rows):
    payload = _batch_fixture(selected, tail, golden=golden)
    preflight._validate_batch(payload, golden=golden, expected_rows=expected_rows, remaining=remaining)


def test_validate_batch_rejects_false_pairing_even_when_marginal_counts_agree():
    selected = [["replayed", "unsupported_native", 2], ["unsupported_native", "replayed", 2]]
    payload = _batch_fixture(selected, [])
    for scope in ("selected", "measured"):
        payload[scope]["qualified"] = 2

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=False, expected_rows=4, remaining=2)


@pytest.mark.parametrize("scope", ["selected", "measured"])
@pytest.mark.parametrize("field", ["rows", "root", "child", "qualified"])
def test_validate_batch_checks_every_reported_total(scope, field):
    payload = _batch_fixture([["native_replay_refused", "replayed", 1], ["replayed", "replayed", 2]],
                             [["replayed", "unsupported_native", 2]])
    aggregate = payload[scope]
    if field in ("root", "child"):
        counts = aggregate[field]
        counts["replayed"] -= 1
        counts["unbounded_baseline"] = 1
    else:
        aggregate[field] -= 1

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=False, expected_rows=5, remaining=2)


def test_validate_batch_rejects_tail_success_reported_as_selected():
    payload = _batch_fixture([["replayed", "replayed", 1]], [["replayed", "replayed", 2]])
    payload["selected"] = dict(payload["measured"])

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=False, expected_rows=3, remaining=1)


def test_validate_batch_rejects_quota_overshoot_even_when_outcomes_match_aggregates():
    payload = _batch_fixture([["replayed", "replayed", 3]], [])

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=False, expected_rows=3, remaining=2)


def test_validate_batch_rejects_golden_child_replay_even_when_aggregates_agree():
    payload = _batch_fixture([["replayed", "replayed", 1]], [], golden=True)

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=True, expected_rows=1, remaining=1)


def test_validate_batch_rejects_truncation_before_quota_was_reached():
    payload = _batch_fixture([["replayed", "replayed", 1]], [["replayed", "unsupported_native", 2]])

    with pytest.raises(ValueError):
        preflight._validate_batch(payload, golden=False, expected_rows=3, remaining=2)
