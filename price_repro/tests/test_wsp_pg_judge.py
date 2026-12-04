from dataclasses import replace
import json

import pytest

from cardest_doctor.framework.pg_audit import AuditError, PATCH_PINS, digest
from wsp_card.core.pg_judge import AuditItem, audit_workload


SQL = "SELECT count(*) FROM title t WHERE t.kind_id = 1"
ROOT = "SELECT 1 FROM title WHERE title.kind_id = 1"


class Pilot:
    deployment = {**PATCH_PINS, "preserve_hash_mem": True}

    def __init__(self, *, keys=None, bad_replay=False):
        self.calls = []
        self.keys = [ROOT] if keys is None else keys
        self.bad_replay = bad_replay

    def discover(self, sql):
        self.calls.append(("discover", sql))
        return self.keys

    def measure(self, sql, estimates, truth):
        self.calls.append(("measure", sql, estimates))
        value, = estimates.values()
        node, cost = {0: ("Seq Scan", 10.0), 5: ("Index Scan", 12.0),
                      10: ("Bitmap Heap Scan", 11.0)}[value]
        selected = {"Plan": {"Node Type": node, "Total Cost": 50}}
        recost = {"Plan": {"Node Type": "Result" if self.bad_replay else node, "Total Cost": cost}}
        return {"selected": selected, "repeat": selected, "recost": recost, "true_cost": cost,
                "selection_card_hash": digest(estimates), "recost_card_hash": digest(truth)}


def item(uid="private-query", split="val_judge", kind="subquery"):
    return AuditItem(uid, split, kind, SQL, ROOT, {ROOT: 0}, {ROOT: 10}, {ROOT: 5}, {ROOT: 100})


def test_reports_query_granular_metrics_and_hides_identifiers():
    result = audit_workload(Pilot(), [item(), item("private-golden", "golden", "root")],
                            patch_bytes=499_999, static_inference=True)
    public = result.public
    assert "private-query" not in json.dumps(public) and SQL not in json.dumps(public)
    assert public["groups"]["val_judge"]["subquery"]["q_error"]["candidate"]["p99"] == 5
    assert public["groups"]["val_judge"]["subquery"]["p_error"]["candidate"]["p95"] == 1.2
    assert public["golden_root_safety"] == {"p50_ratio": 0.5, "plan_regression_rate": 1.0, "passed": False}
    assert public["patch"]["below_budget"] is True
    assert result.private_rows[0]["uid"] == "private-query"
    assert result.private_rows[0]["true_costs"]["candidate"] == 12.0
    assert result.private_rows[0]["plan_digests"]["candidate"] != result.private_rows[0]["plan_digests"]["truth"]


@pytest.mark.parametrize("updates", ({"truth": {}}, {"candidate": {ROOT: float("inf")}},
                                    {"upper_bounds": {ROOT: 1}}, {"split": "frozen_test"}))
def test_bad_declared_inputs_fail_before_any_explain(updates):
    pilot = Pilot()
    with pytest.raises(ValueError):
        audit_workload(pilot, [item(), replace(item("second"), **updates)])
    assert not pilot.calls


def test_checks_live_keys_before_recost_and_rejects_nonidentical_replay():
    pilot = Pilot(keys=[ROOT, "SELECT 1 FROM movie_info"])
    with pytest.raises(ValueError, match="planner keys"):
        audit_workload(pilot, [item()])
    assert pilot.calls == [("discover", SQL)]
    with pytest.raises(AuditError, match="changed the plan"):
        audit_workload(Pilot(bad_replay=True), [item()])


def test_final_operator_can_explicitly_audit_frozen_items():
    result = audit_workload(Pilot(), [item(split="frozen_test")], allow_frozen=True)
    assert result.public["groups"]["frozen_test"]["subquery"]["queries"] == 1
