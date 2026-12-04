from copy import deepcopy
from hashlib import sha256
from unittest.mock import Mock

import pytest

from cardest_doctor.integration import runtime_benchmark as bench
from cardest_doctor.integration.runtime_plan import RuntimeIntegrityError, _BUFFER_KEYS
from cardest_doctor.integration.runtime_supplement import SupplementalPlan, deferred_cohort
from cardest_doctor.framework.pg_audit import digest


def test_supplement_requires_exact_frozen_replay_and_executes_exact_online_plan():
    engine = SupplementalPlan.__new__(SupplementalPlan)
    engine.pilot = Mock()
    engine.timeout_ms = 120000
    engine._validated = {}
    sql = "SELECT COUNT(*) FROM title AS t WHERE t.id < 9"
    frozen, cards = {sql: 8.0}, {sql: 8.00001}
    original = {"Plan": {"Node Type": "Seq Scan", "Alias": "t", "Total Cost": 3.0, "Plan Rows": 8}}
    live = deepcopy(original)
    live["Plan"]["Total Cost"] = 4.0
    engine.pilot.explain.side_effect = [live, live]
    with pytest.raises(RuntimeIntegrityError, match="replay failed"):
        engine.prepare(sql, cards, original, reference_cards=frozen)
    physical = deepcopy(live)
    physical["Plan"]["Alias"] = "other"
    engine.pilot.explain.side_effect = [physical]
    with pytest.raises(RuntimeIntegrityError, match="physical plan"):
        engine.prepare(sql, cards, original, reference_cards=frozen)
    engine.pilot.explain.side_effect = [live, original]
    token = engine.prepare(sql, cards, original, reference_cards=frozen)
    assert token.comparison["frozen_replay_exact"] is True
    assert token.comparison["over_limit"] == [dict(path="0", node_type="Seq Scan", field="Total Cost",
                                                  audited=3.0, online=4.0, delta=1.0, limit=.02)]
    analyzed = deepcopy(live)
    analyzed["Plan"].update({k: 0 for k in _BUFFER_KEYS}, **{"Actual Rows": 8, "Actual Loops": 1})
    analyzed.update({"Execution Time": .38, "Planning Time": .15})
    engine.pilot.cursor.fetchone.return_value = ([analyzed],)
    assert engine.run(sql, cards, original, prepared=token)["receipt_plan_comparison"] == token.comparison
    analyzed["Plan"]["Total Cost"] = 4.01
    with pytest.raises(RuntimeIntegrityError, match="estimates changed"):
        engine.run(sql, cards, original, prepared=token)


def test_select_only_finalized_verified_numeric_deferrals(tmp_path):
    row = dict(split="golden", id="q", stage="remaining", measured_pairs=1, first_arm="baseline")
    cohort = [row]
    protocol = dict(workload="paired_runtime", estimator_mode="online", cohort_sha256=digest(cohort))
    journal = bench.Journal(tmp_path, protocol, cohort)
    journal.bind_server({"k": "v"})
    attempt = journal.begin(row, 0)
    journal.fail(attempt, ValueError("physical plan changed"))
    journal.deferred_queries = 1
    journal.progress("preflight_pending")
    with pytest.raises(ValueError, match="no verified numeric deferral"):
        deferred_cohort(tmp_path)
    attempt = journal.begin(row, 0)
    journal.fail(attempt, bench.VerifiedEstimateDrift("preflight failed for golden/q, arm=baseline: drift"))
    journal.progress("running")
    with pytest.raises(ValueError, match="finish the primary"):
        deferred_cohort(tmp_path)
    journal.progress("preflight_pending")
    journal.db.close()
    path = tmp_path / "observations.sqlite"
    before = sha256(path.read_bytes()).digest()
    assert deferred_cohort(tmp_path) == ([{**row, "primary_deferred_arm": "baseline"}], protocol, {"k": "v"})
    assert sha256(path.read_bytes()).digest() == before
