"""Unit fixtures are synthetic protocol records, never experimental measurements."""
import copy
import json
from unittest.mock import Mock

import numpy as np
import pytest

from cardest_doctor.framework import pg_audit as pg
from cardest_doctor.framework.judge import Judge, q_metrics


BUILD = {k: "c"*64 for k in ("postgres_sha256", "pg_hint_plan_sha256",
                             "hash_outer_patch_sha256", "preserve_hash_mem_patch_sha256")}
BUILD.update(pg.PATCH_PINS)
BUILD.update(preserve_hash_mem=True, work_mem="4MB", hash_mem_multiplier="1")
COST = {"level": "L1_ablate", "repair_seconds": 0.1, "extra_bytes": 64, "latency_delta_ms": -0.01}


def v4_build():
    return {**BUILD, pg.V4_PATCH_FIELD: pg.V4_PATCH_SHA256, "deployment_manifest_sha256": "d"*64}


def splits(n=3):
    return {s: {str(i): (f"SELECT COUNT(*) FROM {s} WHERE id = {i}", 1, i)
                for i in range(n)} for s in ("blind", "golden")}


def predictor(value):
    return lambda batch: np.full(len(batch), value)


def make_judge(tmp_path, n=3):
    return Judge(**splits(n), audit_dir=tmp_path, baseline_id="a"*64, baseline_predictor=predictor(3))


def fixed_plan(op, cost):
    return {"Plan": {"Node Type": op, "Relation Name": "t", "Total Cost": cost, "Plan Rows": 20}}


def sample_receipt(request, *, regression_count=0):
    data = {"method": pg.METHOD, "request_sha256": pg.digest(request), "server_version_num": 130001,
            "database": "unit_fixture", "snapshot_id": "unit_fixture", "rows": {}, "deployment": BUILD}
    for split, rows in request["rows"].items():
        data["rows"][split] = {}
        for i, (key, row) in enumerate(rows.items()):
            name = row["sql"]
            maps = {s: {name: row[s]} for s in ("truth", "baseline", "candidate")}
            events = {}
            for source, op, cost in (("truth", "Index Only Scan", 10), ("baseline", "Seq Scan", 11),
                                     ("candidate", "Index Scan", 12 if i < regression_count else 10.5)):
                plan = fixed_plan(op, cost)
                events[source] = {"selected": plan, "repeat": plan, "recost": plan, "true_cost": cost,
                                  "selection_card_hash": pg.digest(maps[source]),
                                  "recost_card_hash": pg.digest(maps["truth"])}
            data["rows"][split][key] = {"subqueries": [name], "cards": {**maps, "root_key": name}, "plans": events}
    return data


def pin(directory, request, evidence):
    key = pg.digest(request)
    (directory / f"{key}.json").write_text(json.dumps(evidence))
    (directory / f"{key}.sha256").write_text(pg.digest(evidence))


def test_offset_and_direction():
    result = q_metrics([0, 3, 1], [3, 0, 1])
    assert result["max"] == result["p50"] == 4
    assert result["over"]["n"] == result["under"]["n"] == result["equal"] == 1
    assert q_metrics([1], [1])["under"]["max"] is None
    with pytest.raises(ValueError):
        q_metrics([np.nan], [0])


def test_blind_improvement_does_not_override_missing_plan_audit(tmp_path):
    judge = make_judge(tmp_path)
    result = judge.evaluate(predictor(1), ledger=COST, candidate_id="b"*64)
    assert result["blind"]["candidate"]["p95"] == 1
    assert not result["passed"] and result["status"] == "blocked"
    assert result["audit"]["status"] == "blocked"
    assert "SELECT" not in json.dumps(result)


def test_plan_gate_and_costs(tmp_path):
    judge = make_judge(tmp_path, 100)
    p = predictor(1)
    req = judge.audit_request(p, candidate_id="b"*64)
    evidence = sample_receipt(req)
    pin(tmp_path, req, evidence)
    result = judge.evaluate(p, candidate_id="b"*64, ledger=COST)
    assert result["passed"] and result["audit"]["status"] == "verified"
    assert result["audit"]["blind_p_error"]["baseline"]["p99"] == 1.1
    assert result["audit"]["golden_plan_change_rate"] == 1
    assert not judge.evaluate(p, candidate_id="b"*64)["passed"]
    assert not judge.evaluate(p, candidate_id="c"*64, ledger=COST)["passed"]
    pin(tmp_path, req, sample_receipt(req, regression_count=1))
    result = judge.evaluate(p, candidate_id="b"*64, ledger=COST)
    assert result["status"] == "rejected" and result["audit"]["golden_plan_regression_rate"] == 0.01


@pytest.mark.parametrize("case", ["version", "missing_row", "bad_plan", "negative_cost", "injected_vector",
                                  "partial_cards", "same_plan_different_cost", "corrupt_file"])
def test_invalid_receipts_fail_closed(tmp_path, case):
    req = make_judge(tmp_path).audit_request(predictor(1), candidate_id="b"*64)
    evidence = sample_receipt(req)
    row = evidence["rows"]["blind"]["0"]
    if case == "version":
        evidence["server_version_num"] = 170000
    elif case == "missing_row":
        evidence["rows"]["golden"].pop("0")
    elif case == "bad_plan":
        row["plans"]["candidate"]["repeat"] = fixed_plan("Hash Join", 12)
    elif case == "negative_cost":
        row["plans"]["candidate"]["true_cost"] = -1
    elif case == "injected_vector":
        row["plans"]["candidate"]["selection_card_hash"] = "f"*64
    elif case == "partial_cards":
        row["subqueries"].append("uncovered key")
    elif case == "same_plan_different_cost":
        new = copy.deepcopy(row["plans"]["baseline"])
        for stage in ("selected", "repeat", "recost"):
            new[stage]["Plan"]["Total Cost"] = 8
        new.update(true_cost=8, selection_card_hash=pg.digest(row["cards"]["candidate"]))
        row["plans"]["candidate"] = new
    pin(tmp_path, req, evidence)
    if case == "corrupt_file":
        (tmp_path / f"{pg.digest(req)}.sha256").write_text("0"*64)
    assert pg.review(req, tmp_path)["status"] == "blocked"


@pytest.mark.parametrize("shape,marker", [
    ({"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Simple",
      "Plans": [{"Node Type": "Gather"}]}, {"plain_aggregate_replay": True}),
    ({"Node Type": "Merge Join", "Plans": [{"Node Type": "Sort"}, {
        "Node Type": "Index Only Scan", "Alias": "r"}]}, {"merge_bare_inner_replay": "r"}),
])
def test_v4_replay_witness_needs_pinned_deployment_and_target_shape(tmp_path, shape, marker):
    req = make_judge(tmp_path).audit_request(predictor(1), candidate_id="b"*64)
    evidence = sample_receipt(req)
    event = evidence["rows"]["golden"]["0"]["plans"]["candidate"]
    for phase in ("selected", "repeat", "recost"):
        event[phase] = {"Plan": {**shape, "Total Cost": 10.5}}
    event.update(marker)
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path)["status"] == "blocked"

    evidence.update(method=pg.METHOD_V4, deployment=v4_build())
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path)["method"] == pg.METHOD_V4

    overlay = evidence["deployment"].pop(pg.V4_PATCH_FIELD)
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path)["status"] == "blocked"
    evidence["deployment"][pg.V4_PATCH_FIELD] = overlay
    for phase in ("selected", "repeat", "recost"):
        event[phase] = fixed_plan("Index Scan", 10.5)
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path)["status"] == "blocked"


def test_unchanged_or_bad_prediction(tmp_path):
    judge = make_judge(tmp_path)
    result = judge.evaluate(predictor(3), ledger=COST)
    assert any("preregistered" in s for s in result["reasons"])
    test = Mock()
    test.predict.return_value = [np.nan]
    result = judge.evaluate(test, ledger=COST)
    assert not result["passed"] and result["status"] == "blocked"


def test_native_forcing_order_and_quoted_identifiers():
    from cardest_doctor.framework.pilot_client import _comment, pg_hints
    plan = {"Plan": {"Node Type": "Aggregate", "Plans": [
        {"Node Type": "Nested Loop", "Plans": [
            {"Node Type": "Seq Scan", "Alias": "a"},
            {"Node Type": "Index Only Scan", "Alias": "b", "Index Name": "index with space"},
        ]}
    ]}}
    hints = pg_hints(plan)
    assert 'Leading(("a" "b"))' in hints and 'NestLoop("a" "b")' in hints
    assert 'IndexOnlyScan("b" "index with space")' in hints
    comment = _comment("CARD_PUSH_ANCHOR", {"subquery": ["/* aliased */ SELECT COUNT(*) FROM a"]})
    assert comment.count("/*") == comment.count("*/") == 1
    obj = json.loads(comment.removeprefix("/*pilotscope ").removesuffix(" pilotscope*/"))
    assert obj["anchor"]["CARD_PUSH_ANCHOR"]["subquery"][0].startswith("/* aliased */")


def test_local_truth_is_explicit_and_discrepancies_are_measured(tmp_path):
    judge = make_judge(tmp_path)
    manifest = "c" * 64
    judge.local_snapshot_id = manifest
    req = judge.audit_request(predictor(1), candidate_id="b"*64)
    evidence = sample_receipt(req)
    evidence["snapshot_id"] = manifest
    for s in ("golden", "blind"):
        for i, row in evidence["rows"][s].items():
            cards = row["cards"]
            label = req["rows"][s][i]["truth"]
            local = label + (i == "0")
            cards["local_plan_truth"] = {"snapshot_id": manifest, "reference_root_truth": label,
                                         "measured_root_truth": local}
            cards["truth"][cards["root_key"]] = local
            for source, event in row["plans"].items():
                event["selection_card_hash"] = pg.digest(cards[source])
                event["recost_card_hash"] = pg.digest(cards["truth"])
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path)["status"] == "blocked"
    valid = pg.review(req, tmp_path, local_snapshot_id=manifest)
    assert valid["status"] == "verified" and valid["scope"] == "local_variant"
    assert valid["root_truth_discrepancy"]["blind"] == {"mismatch_count": 1, "max_abs": 1., "max_relative": 1.}
    evidence["rows"]["blind"]["0"]["cards"]["local_plan_truth"]["reference_root_truth"] = 10
    pin(tmp_path, req, evidence)
    assert pg.review(req, tmp_path, local_snapshot_id=manifest)["status"] == "blocked"


def test_unverified_provider_dict_cannot_open_gate(tmp_path):
    judge = make_judge(tmp_path)
    judge.audit_provider = Mock(return_value={"status": "verified", "passed": True})
    result = judge.evaluate(predictor(1), candidate_id="b"*64, ledger=COST)
    judge.audit_provider.assert_called_once()
    assert not result["passed"]


def test_comparator_does_not_collect_live_plan_receipts(tmp_path):
    judge = make_judge(tmp_path)
    judge.audit_provider = Mock()
    judge.evaluate(predictor(1), candidate_id="b"*64, ledger={**COST, "level": "AdamW"})
    judge.evaluate(predictor(1), candidate_id="a"*64, ledger={**COST, "level": "baseline"})
    judge.audit_provider.assert_not_called()


@pytest.mark.parametrize("upgrade", [False, True])
def test_partial_measurement_reused_only_for_its_bound_request(tmp_path, monkeypatch, upgrade):
    req = make_judge(tmp_path, n=1).audit_request(predictor(1), candidate_id="b"*64)
    fixture = sample_receipt(req)
    from cardest_doctor.framework import pilot_client
    client = Mock()
    client.deployment = BUILD
    client.discover.side_effect = lambda sql: [sql]
    monkeypatch.setattr(pilot_client, "PilotClient", lambda config: client)
    monkeypatch.setattr(pg, "_server", lambda config: (130001, "unit_test"))
    monkeypatch.setattr(pg, "_enumerate", lambda pilot, sql: [sql])
    # Build identical events for identical vectors to preserve deterministic costs.
    def measure(pilot, sql, estimates, truth):
        cost = 11. if estimates != truth else 10.
        op = "Seq Scan" if estimates != truth else "Index Only Scan"
        plan = fixed_plan(op, cost)
        return {"selected": plan, "repeat": plan, "recost": plan,
                "true_cost": cost, "selection_card_hash": pg.digest(estimates), "recost_card_hash": pg.digest(truth)}
    client.measure.side_effect = lambda sql, est, truth: measure(client, sql, est, truth)
    failed = True
    calls = []
    def cards(split, row_id, keys):
        calls.append(split)
        if failed and split == "golden":
            raise pg.AuditError("test input incomplete")
        return fixture["rows"][split][row_id]["cards"]
    with pytest.raises(pg.AuditError, match="1/2"):
        pg.collect(req, None, snapshot_id="unit_test", audit_dir=tmp_path, card_source=cards, client="native")
    assert not list(tmp_path.glob("*.sha256"))
    failed = False
    calls.clear()
    if upgrade:
        client.deployment = v4_build()
    summary = pg.collect(req, None, snapshot_id="unit_test", audit_dir=tmp_path, card_source=cards, client="native")
    assert sorted(calls) == (["blind", "golden"] if upgrade else ["golden"])
    assert summary["status"] == "verified"
    assert summary["method"] == (pg.METHOD_V4 if upgrade else pg.METHOD)

    receipt = tmp_path / f"{pg.digest(req)}.json"
    original = receipt.read_bytes()
    client.deployment = BUILD if upgrade else v4_build()
    with pytest.raises(pg.AuditError, match="separate audit directory"):
        pg.collect(req, None, snapshot_id="unit_test", audit_dir=tmp_path, card_source=cards, client="native")
    assert receipt.read_bytes() == original


def test_projection_replay_only_changes_outer_direct_hash_scan_preference():
    from cardest_doctor.framework.pilot_client import _projection_flags
    leaf = {"Node Type": "Seq Scan", "Alias": "a", "Parent Relationship": "Outer", "Output": ["a.x"]}
    inner = {"Node Type": "Hash", "Parent Relationship": "Inner", "Plans": [
        {"Node Type": "Seq Scan", "Alias": "b", "Output": ["b.y"]}]}
    target = {"Node Type": "Hash Join", "Plans": [leaf, inner]}
    replay = copy.deepcopy(target)
    replay["Plans"][0]["Output"].append("a.id")
    assert _projection_flags(target, replay) == ("a", "")
    assert _projection_flags(replay, target) == ("", "a")
    replay["Plans"][1]["Plans"][0]["Output"].append("b.id")
    assert _projection_flags(target, replay) is None
    replay["Inner Unique"] = False
    assert _projection_flags(target, replay) is None


def _hash_replay_plan():
    return {"Node Type": "Hash Join", "Join Type": "Inner", "Inner Unique": True,
            "Hash Cond": "(private_outer.k = private_inner.k)", "Parallel Aware": False,
            "Plans": [
                {"Node Type": "Seq Scan", "Alias": "private_outer", "Parent Relationship": "Outer",
                 "Output": ["private_outer.k"]},
                {"Node Type": "Hash", "Parent Relationship": "Inner", "Plans": [
                    {"Node Type": "Seq Scan", "Alias": "private_inner", "Output": ["private_inner.k"]},
                ]},
            ]}


def _finalize_replay_plan():
    partial = {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Partial",
               "Plans": [_hash_replay_plan()]}
    gather = {"Node Type": "Gather", "Workers Planned": 1, "Single Copy": False, "Plans": [partial]}
    return {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Finalize", "Plans": [gather]}


def _replay_client(target, natural, forced, deployment):
    from cardest_doctor.framework.pilot_client import PilotClient
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = deployment
    selected = {"Plan": dict(copy.deepcopy(target), **{"Total Cost": 12.0})}
    client.explain = Mock(side_effect=lambda sql, cards, hint="": copy.deepcopy(
        selected if cards == {"query": 1} else {"Plan": natural}))
    client._explain_replay = Mock(side_effect=lambda sql, truth, hint, settings: copy.deepcopy({"Plan": forced}))
    return client


@pytest.mark.parametrize("field,value", [
    ("Inner Unique", False), ("Hash Cond", "(private_outer.k = private_inner.other)"),
    ("Parallel Aware", True),
])
def test_closer_finalize_plan_is_private_evidence_and_still_refused(field, value):
    from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_SETTING
    from wsp_card.runs.gate3_judge import _safe_refusal_reason
    target = _finalize_replay_plan()
    forced = copy.deepcopy(target)
    forced["Plans"][0]["Plans"][0]["Plans"][0][field] = value
    natural = {"Node Type": "Aggregate", "Partial Mode": "Simple", "Plans": [
        {"Node Type": "Seq Scan", "Alias": "private_outer"}]}
    client = _replay_client(target, natural, forced, {FINALIZE_REPLAY_PIN: "test"})

    with pytest.raises(pg.AuditError, match="all fixed-plan attempts changed") as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    detail = failed.value.private_detail
    expected = [True, False] if field == "Inner Unique" else "different"
    assert detail["differences"] == [[f"root.0.0.0.{field}", expected]]
    assert pg._physical(detail["closest"]["Plan"]) == forced
    assert detail["settings"] == [[FINALIZE_REPLAY_SETTING, "1"]]
    public = _safe_refusal_reason(failed.value)
    assert field in public
    assert "private_outer" not in public and "private_inner" not in public and "SELECT" not in public
    assert str(failed.value) == "all fixed-plan attempts changed the selected physical plan"


def test_later_finalize_refusal_keeps_the_closest_returned_plan():
    from types import SimpleNamespace
    from cardest_doctor.framework.parallel_finalize_replay import (
        FINALIZE_KEEP_TOP_HASH_SETTING, FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_SETTING,
    )
    target = _finalize_replay_plan()
    forced = copy.deepcopy(target)
    forced["Plans"][0]["Plans"][0]["Plans"][0]["Inner Unique"] = False
    natural = {"Node Type": "Seq Scan", "Alias": "private_outer"}
    client = _replay_client(target, natural, forced, {FINALIZE_REPLAY_PIN: "test"})

    class Unavailable(Exception):
        pgcode = "0A000"
        diag = SimpleNamespace(message_primary="parallel finalize replay: matching path unavailable")

    def explain_replay(sql, truth, hint, settings):
        if (FINALIZE_KEEP_TOP_HASH_SETTING, "on") in settings:
            raise Unavailable()
        return {"Plan": copy.deepcopy(forced)}

    client._explain_replay.side_effect = explain_replay
    with pytest.raises(pg.AuditError) as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert failed.value.private_detail["differences"] == [["root.0.0.0.Inner Unique", [True, False]]]
    assert failed.value.private_detail["settings"] == [[FINALIZE_REPLAY_SETTING, "1"]]
    assert any((FINALIZE_KEEP_TOP_HASH_SETTING, "on") in call.args[3]
               for call in client._explain_replay.call_args_list)


def test_closer_outer_gather_plan_remains_a_strict_mismatch():
    from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_PIN, OUTER_GATHER_REPLAY_SETTING
    gather = {"Node Type": "Gather", "Parent Relationship": "Outer", "Workers Planned": 1,
              "Single Copy": False, "Plans": [
                  {"Node Type": "Seq Scan", "Alias": "private_outer", "Parallel Aware": True}]}
    join = {"Node Type": "Nested Loop", "Join Type": "Inner", "Inner Unique": True,
            "Plans": [gather, {"Node Type": "Seq Scan", "Alias": "private_inner", "Parent Relationship": "Inner"}]}
    target = {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Simple", "Plans": [join]}
    natural = {"Node Type": "Seq Scan", "Alias": "private_outer"}
    forced = copy.deepcopy(target)
    forced["Plans"][0]["Inner Unique"] = False
    client = _replay_client(target, natural, forced, {OUTER_GATHER_REPLAY_PIN: "test"})

    with pytest.raises(pg.AuditError) as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert failed.value.private_detail["differences"] == [["root.0.Inner Unique", [True, False]]]
    assert failed.value.private_detail["settings"] == [[OUTER_GATHER_REPLAY_SETTING, "private_outer:1"]]


def test_closer_index_replay_plan_remains_a_strict_mismatch():
    from cardest_doctor.framework.parameterized_replay import INDEX_REPLAY_PIN, INDEX_REPLAY_SETTING
    target = {"Node Type": "Nested Loop", "Inner Unique": True, "Plans": [
        {"Node Type": "Seq Scan", "Alias": "private_outer", "Parent Relationship": "Outer"},
        {"Node Type": "Index Scan", "Alias": "private_inner", "Index Name": "inner_index",
         "Index Cond": "(private_inner.k = private_outer.k)", "Parent Relationship": "Inner"},
    ]}
    natural = copy.deepcopy(target)
    natural["Plans"][1]["Index Cond"] = "(private_inner.k = other_outer.k)"
    natural["Inner Unique"] = False
    forced = copy.deepcopy(target)
    forced["Inner Unique"] = False
    client = _replay_client(target, natural, forced, {INDEX_REPLAY_PIN: "test"})

    with pytest.raises(pg.AuditError) as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert failed.value.private_detail["differences"] == [["root.Inner Unique", [True, False]]]
    assert failed.value.private_detail["settings"] == [[INDEX_REPLAY_SETTING, "private_inner:inner_index=private_outer"]]


def test_closer_v4_plan_remains_a_strict_mismatch():
    from cardest_doctor.framework import pilot_client
    target = _finalize_replay_plan()
    target["Partial Mode"] = "Simple"
    target["Plans"][0]["Plans"] = [_hash_replay_plan()]
    natural = _finalize_replay_plan()
    forced = copy.deepcopy(target)
    forced["Plans"][0]["Plans"][0]["Inner Unique"] = False
    client = _replay_client(target, natural, forced, {pilot_client._V4_PIN: "test"})

    with pytest.raises(pg.AuditError) as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert failed.value.private_detail["differences"] == [["root.0.0.Inner Unique", [True, False]]]
    assert failed.value.private_detail["settings"] == [[pilot_client._PLAIN_AGGREGATE, "on"]]


def test_projection_attempt_preserves_a_closer_ordinary_plan():
    target = _hash_replay_plan()
    natural = copy.deepcopy(target)
    natural["Plans"][0]["Output"].append("private_outer.extra")
    forced = copy.deepcopy(target)
    forced["Inner Unique"] = False
    forced["Parallel Aware"] = True
    client = _replay_client(target, natural, forced, {})
    projection_active = False

    def execute(sql, values):
        nonlocal projection_active
        projection_active = values != ("", "")

    client.cursor.execute.side_effect = execute
    selected = {"Plan": dict(target, **{"Total Cost": 12.0})}
    client.explain.side_effect = lambda sql, cards, hint="": copy.deepcopy(
        selected if cards == {"query": 1} else {"Plan": forced if projection_active else natural})

    with pytest.raises(pg.AuditError) as failed:
        client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert failed.value.private_detail["differences"] == [["root.0.Output", "different"]]
    assert failed.value.private_detail["settings"] == []
    assert failed.value.private_detail["closest"]["Plan"] == natural
    assert projection_active is False


def test_unique_inner_seqscan_candidate_retains_other_hints_and_requires_exact_plan():
    from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_WITNESS
    from cardest_doctor.framework.pilot_client import _unique_inner_seqscan_hint, pg_hints
    target = _finalize_replay_plan()
    join = target["Plans"][0]["Plans"][0]["Plans"][0]
    join["Plans"][0] = {"Node Type": "Nested Loop", "Parent Relationship": "Outer", "Plans": [
        join["Plans"][0],
        {"Node Type": "Index Only Scan", "Alias": "lookup", "Index Name": "lookup_pk",
         "Index Cond": "(lookup.k = private_outer.k)", "Parent Relationship": "Inner"},
    ]}
    forced = copy.deepcopy(target)
    forced["Plans"][0]["Plans"][0]["Plans"][0]["Inner Unique"] = False
    ordinary_hint = pg_hints({"Plan": target})
    selective_hint = _unique_inner_seqscan_hint(target, ordinary_hint)
    assert 'SeqScan("private_inner")' in ordinary_hint
    assert 'SeqScan("private_inner")' not in selective_hint
    assert 'SeqScan("private_outer")' in selective_hint
    assert 'IndexOnlyScan("lookup" "lookup_pk")' in selective_hint
    assert 'HashJoin(' in selective_hint and 'NestLoop(' in selective_hint and 'Leading(' in selective_hint
    assert pg_hints({"Plan": target}) == ordinary_hint

    client = _replay_client(target, {"Node Type": "Seq Scan", "Alias": "private_outer"}, forced,
                            {FINALIZE_REPLAY_PIN: "test"})
    client._explain_replay.side_effect = lambda sql, truth, hint, settings: {
        "Plan": dict(copy.deepcopy(target if hint == selective_hint else forced), **{"Total Cost": 24.0})}
    event = client.measure("SELECT count(*) FROM private_outer", {"query": 1}, {"query": 2})

    assert event["fixing_hint"] == selective_hint
    assert event["true_cost"] == 24.0 and event[FINALIZE_REPLAY_WITNESS] == 1
    assert pg._physical(event["selected"]["Plan"]) == pg._physical(event["recost"]["Plan"])
    assert event["recost"]["Plan"]["Plans"][0]["Plans"][0]["Plans"][0]["Inner Unique"] is True


@pytest.mark.parametrize("case", [
    "unproven", "non_hash", "outer_join", "missing_join_type", "wrapped_scan", "duplicate_alias",
])
def test_unique_inner_seqscan_candidate_is_limited_to_unambiguous_direct_scans(case):
    from cardest_doctor.framework.pilot_client import _unique_inner_seqscan_hint, pg_hints
    target = _hash_replay_plan()
    hint = pg_hints({"Plan": target})
    if case == "unproven":
        target["Inner Unique"] = False
    elif case == "non_hash":
        target["Node Type"] = "Merge Join"
    elif case == "outer_join":
        target["Join Type"] = "Left"
    elif case == "missing_join_type":
        target.pop("Join Type")
    elif case == "wrapped_scan":
        target["Plans"][1]["Plans"] = [{"Node Type": "Materialize", "Plans": target["Plans"][1]["Plans"]}]
    else:
        target["Plans"][0]["Alias"] = "private_inner"
    before = copy.deepcopy(target)

    assert _unique_inner_seqscan_hint(target, hint) == hint
    assert target == before
