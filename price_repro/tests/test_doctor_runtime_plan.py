"""Protocol tests with fabricated JSON plan fixtures; these are not benchmark readings."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cardest_doctor.integration import runtime_plan as rp


QUERY = "SELECT COUNT(*) FROM title AS t WHERE t.id < 9"
CARDS = {"SELECT count(*) FROM title AS t WHERE t.id < 9": 8.0}


def simple():
    return {"Plan": {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Simple",
                     "Plan Rows": 1, "Total Cost": 3.5, "Output": ["count(*)"],
                     "Plans": [{"Node Type": "Seq Scan", "Alias": "t", "Plan Rows": 8,
                                "Filter": "(t.id < 9)", "Total Cost": 2.3}]}}


def observed(plan):
    doc = deepcopy(plan)
    root = doc["Plan"]
    root.update({k: 0 for k in rp._BUFFER_KEYS})
    root.update({"Actual Loops": 1, "Actual Rows": 1, "Shared Hit Blocks": 3,
                 "I/O Read Time": 0.1})
    root["Plans"][0].update({"Actual Loops": 1, "Actual Rows": 8, "Rows Removed by Filter": 1})
    doc.update({"Execution Time": 0.38, "Planning Time": 0.15})
    return doc


def fake_engine():
    engine = rp.RuntimePlan.__new__(rp.RuntimePlan)
    engine.pilot = Mock()
    engine.timeout_ms = 1000
    engine._validated = {}
    return engine


@pytest.mark.parametrize("key,value", [("Our Filtering", 0), ("Alias", "other"), ("Plan Rows", 9),
                                        ("Total Cost", 2.31), ("Filter", "(t.id < 7)")])
def test_reject_unverified_physical_or_estimated_fields(key, value):
    plan = simple()
    doc = observed(plan)
    doc["Plan"]["Plans"][0][key] = value
    with pytest.raises(rp.RuntimeIntegrityError):
        rp._execution_summary(doc, plan, 8)


def test_counter_output_and_witness():
    plan = simple()
    doc = observed(plan)
    metrics = rp._execution_summary(doc, plan, 8)
    assert metrics["buffers"]["Shared Hit Blocks"] == 3
    assert metrics["io_ms"] == {"I/O Read Time": 0.1}
    assert metrics["execution_ms"] == .38 and metrics["planning_ms"] == .15
    assert metrics["nodes"][1]["path"] == "0.0"
    assert metrics["count_witness"] == {"status": "exact", "lower": 8, "upper": 8,
                                         "actual_loops": 1, "truth_checked": True}
    with pytest.raises(rp.RuntimeIntegrityError, match="join count"):
        rp._execution_summary(doc, plan, 7)


def test_parallel_witness_bounds_and_worker_counts():
    scan = {"Actual Rows": 3, "Actual Loops": 3, "Workers": [
        {"Worker Number": i, "Actual Rows": n, "Actual Loops": 1} for i, n in enumerate((2, 3))]}
    root = {"Node Type": "Aggregate", "Partial Mode": "Finalize", "Strategy": "Plain",
            "Actual Rows": 1, "Actual Loops": 1, "Plans": [
                {"Node Type": "Gather", "Plans": [
                    {"Node Type": "Aggregate", "Partial Mode": "Partial", "Plans": [scan]}]}]}
    result = rp._rows_witness(root, 10)
    assert (result["status"], result["lower"], result["upper"]) == ("rounded_interval", 8, 10)
    with pytest.raises(rp.RuntimeIntegrityError):
        rp._rows_witness(root, 11)
    scan["Workers"].append({"Worker Number": 2, "Actual Rows": 4, "Actual Loops": 1})
    assert rp._rows_witness(root, 9)["status"] == "exact"


def test_online_push_and_preflight_outside_timed_command():
    engine = fake_engine()
    reference = simple()
    live_plan = deepcopy(reference)
    live_plan["Plan"]["Total Cost"] += 0.01
    engine.pilot.explain.return_value = live_plan
    live_cards = {next(iter(CARDS)): 8.00002}
    token = engine.prepare(QUERY, live_cards, reference, reference_cards=CARDS)
    engine.pilot.cursor.fetchone.return_value = ([observed(live_plan)],)
    metrics = engine.run(QUERY, live_cards, reference, prepared=token, true_cardinality=8)
    engine.pilot.explain.assert_called_once_with(QUERY, live_cards)
    stmts = [args.args[0] for args in engine.pilot.cursor.execute.call_args_list]
    assert sum("EXPLAIN" in s for s in stmts) == 1
    stmt = next(s for s in stmts if "EXPLAIN" in s)
    assert "CARD_PUSH_ANCHOR" in stmt and "8.00002" in stmt and "TIMING OFF" in stmt
    assert metrics["status"] == "ok" and metrics["result_received_perf_ns"] > 0
    assert metrics["receipt_plan_comparison"]["changed_fields"] == 1
    assert metrics["receipt_plan_comparison"]["max_total_cost_delta"] == pytest.approx(.01)
    with pytest.raises(rp.RuntimeIntegrityError, match="verified arm"):
        engine.run(QUERY, CARDS, reference, prepared=token)
    with pytest.raises(rp.RuntimeIntegrityError, match="estimates changed"):
        engine.prepare(QUERY, live_cards, reference)
    live_plan["Plan"]["Plans"][0]["Alias"] = "b"
    with pytest.raises(rp.RuntimeIntegrityError, match="physical plan"):
        rp._compare_preflight(reference["Plan"], live_plan["Plan"], online=True)
    with pytest.raises(rp.RuntimeIntegrityError, match="audited inputs"):
        engine.prepare(QUERY, {next(iter(CARDS)): 42}, reference, reference_cards=CARDS)


@pytest.mark.parametrize("replay_matches", [True, False])
def test_out_of_tolerance_online_cost_is_rejected_after_reference_replay(replay_matches):
    engine = fake_engine()
    audit = simple()
    live = deepcopy(audit)
    live["Plan"]["Plans"][0]["Total Cost"] = 2.35
    engine.pilot.explain.side_effect = [live, audit if replay_matches else live]
    online = {next(iter(CARDS)): 8.00002}
    with pytest.raises(rp.RuntimeIntegrityError) as err:
        engine.prepare(QUERY, online, audit, reference_cards=CARDS)
    assert isinstance(err.value, rp.VerifiedEstimateDrift) == replay_matches
    assert "0.0 (Seq Scan), Total Cost: audited=2.3, online=2.35, delta=0.05, limit=0.02" in str(err.value)
    assert ("replay exactly matches" if replay_matches else "replay failed") in str(err.value)
    assert [c.args for c in engine.pilot.explain.call_args_list] == [(QUERY, online), (QUERY, CARDS)]
    assert not engine._validated and not engine.pilot.cursor.execute.called


def test_physical_change_anywhere_prevents_numeric_drift_deferral():
    engine = fake_engine()
    audit = simple()
    live = deepcopy(audit)
    live["Plan"]["Total Cost"] += 10
    live["Plan"]["Plans"][0]["Alias"] = "wrong"
    engine.pilot.explain.return_value = live
    online = {next(iter(CARDS)): 8.00002}
    with pytest.raises(rp.RuntimeIntegrityError, match="physical plan at 0.0") as err:
        engine.prepare(QUERY, online, audit, reference_cards=CARDS)
    assert not isinstance(err.value, rp.VerifiedEstimateDrift)
    engine.pilot.explain.assert_called_once_with(QUERY, online)


def test_cancellation_and_statement_timeout_are_distinguished():
    class Cancelled(Exception):
        pgcode = "57014"
        diag = SimpleNamespace(message_primary="canceling statement due to statement timeout")

    engine = fake_engine()
    plan = simple()
    engine.pilot.explain.return_value = plan
    token = engine.prepare(QUERY, CARDS, plan)

    def execute(sql, *_):
        if "EXPLAIN" in sql:
            raise Cancelled()
    engine.pilot.cursor.execute.side_effect = execute
    result = engine.run(QUERY, CARDS, plan, timeout_ms=7, prepared=token)
    assert result["status"] == "timeout" and result["execution_ms"] is None and result["wall_ms"] >= 0
    calls = [x.args[0] for x in engine.pilot.cursor.execute.call_args_list]
    assert calls[-2:] == ["ROLLBACK TO SAVEPOINT doctor_runtime", "RELEASE SAVEPOINT doctor_runtime"]
    Cancelled.diag.message_primary = "canceling statement due to user request"
    with pytest.raises(Cancelled):
        engine.run(QUERY, CARDS, plan, prepared=token)
