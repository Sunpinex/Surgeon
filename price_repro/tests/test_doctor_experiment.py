from io import StringIO
import json
import sys

import numpy as np
import pytest
import torch

from cardest_doctor.adapters.price_adapter import PRICEAdapter
from cardest_doctor.experiment import ExperimentConfig, freeze_id, run_experiment
from cardest_doctor.framework.orchestrator import DoctorSession
from cardest_doctor.framework.repairs import l1_weight_surgery
from price.data import Example
from price.engine import load_checkpoint
from price.model import ModelConfig, PRICE


class MockAuditGate:
    """Only a test double; production uses framework.judge.Judge."""

    def __init__(self, verified):
        self.verified = verified
        self.states = []

    def evaluate(self, adapter, *, candidate_id, ledger):
        self.states.append(candidate_id)
        assert freeze_id(adapter) == candidate_id
        ok = self.verified and bool(adapter.export_patches())
        return {"status": "passed" if ok else "blocked", "passed": ok, "ledger": ledger,
                "audit": {"status": "verified" if ok else "unavailable"}}


@pytest.mark.parametrize("verified", [True, False])
def test_development_session_export_and_audit_binding(tmp_path, monkeypatch, verified):
    torch.manual_seed(4)
    adapter = PRICEAdapter(PRICE(ModelConfig.tiny(4)), batch_size=4)
    rows = [Example(([[.3, .3, .2, .2]], [[1., 1., 1., 1.]], [[2., 1., 1., 1.]], []),
                    1. + i, 2. + i) for i in range(8)]
    initial = freeze_id(adapter)
    commands = [{"tool": "apply_repair_and_judge", "arguments": {"level": "L3_guard", "config": {}}},
                {"tool": "checkpoint_op", "arguments": {"action": "commit", "reason": "test gate"}},
                {"stop": "done"}]
    monkeypatch.setattr(sys, "stdin", StringIO("\n".join(json.dumps(c) for c in commands)))
    gate = MockAuditGate(verified)
    cfg = ExperimentConfig(adamw_batch_size=2, latency_rows=1, latency_repeats=1)
    result = run_experiment(adapter, rows[:4], rows[4:], gate, tmp_path, config=cfg, controller="stdio")
    assert len(gate.states) == 3
    assert result.report["adamw"]["training"]["seen_queries_per_epoch"] == 4
    assert result.report["adamw"]["training"]["steps"] == 2
    assert result.report["adamw_id"] != initial
    comparator = PRICEAdapter(load_checkpoint(tmp_path / "adamw.pt"))
    assert freeze_id(comparator) == result.report["adamw_id"]
    np.testing.assert_allclose(comparator.predict(rows), result.comparator.predict(rows), rtol=1e-5, atol=1e-6)
    assert result.report["committed"] == result.committed == verified
    assert (result.report["selected_id"] == initial) != verified
    assert (tmp_path / "accepted_patches.json").exists() == verified
    assert (tmp_path / "trace.jsonl").stat().st_size > 0
    assert json.loads((tmp_path / "report.json").read_text())["final_evaluated"] is False


def test_l1_session_reuses_captures_after_rollback_and_refreshes_after_commit(tmp_path, monkeypatch):
    torch.manual_seed(7)
    adapter = PRICEAdapter(PRICE(ModelConfig.tiny(4)), batch_size=4)
    rows = [Example(([[.3, .3, .2, .2]], [[1., 1., 1., 1.]], [[2., 1., 1., 1.]], []),
                    1. + i, 2. + i) for i in range(8)]
    actual_capture = l1_weight_surgery.capture
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["jacobian"])
        return actual_capture(*args, **kwargs)

    def gate(ledger):
        return {"passed": True, "status": "passed", "ledger": ledger, "audit": {"status": "verified"},
                "objective": {"key": "p95"}, "blind": {"candidate": {"p95": 1.2}}}

    monkeypatch.setattr(l1_weight_surgery, "capture", capture)
    session = DoctorSession(adapter, rows[:4], rows[4:], gate, log_path=tmp_path / "trace.jsonl")
    for alpha, final_action in ((.2, "rollback"), (.3, "commit"), (.4, "rollback")):
        result = session.call("apply_repair_and_judge",
                              {"level": "L1_kv_inject", "layer_name": "final_linear2", "config": {"alpha": alpha}})
        expected = "rollback" if alpha == .4 else "await_commit"
        assert result["decision"] == expected, result
        if expected == "await_commit":
            assert session.call("checkpoint_op", {"action": final_action, "reason": "test"})["status"] == "ok"
        assert len(calls) == (4 if alpha == .4 else 2)
    assert calls == [False, True, False, True]
