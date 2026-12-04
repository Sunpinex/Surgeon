"""Budget, split privacy, scoped analysis and transactional gate semantics."""
from io import StringIO
import json
from types import SimpleNamespace
import time

import numpy as np
import pytest

from cardest_doctor.framework.orchestrator import DoctorSession
from cardest_doctor.framework.store import TensorStore, analyze


class Adapter:
    def __init__(self, caps):
        self.caps = caps
        self.weight = self.committed = 0

    def describe_model(self):
        return {"name": "toy", "capabilities": self.caps}

    def predict(self, rows):
        return np.array([np.log1p(r.pg_estimate) for r in rows]) + self.weight

    def apply_patch(self, patch):
        self.weight += patch["delta"]

    def commit(self, tag):
        self.committed = self.weight

    def rollback(self):
        self.weight = self.committed

    def hook_activations(self, rows, layers):
        return {key: np.array([[r.pg_estimate, 1.] for r in rows]) for key in layers}


def session(tmp_path, *, passed=True, audited=True, max_steps=30, builder=None, caps=None, seconds=120):
    adapter = Adapter(caps if caps is not None else ["hook_activations", "weight_delta"])
    records = [SimpleNamespace(cardinality=2, pg_estimate=i) for i in range(1, 5)]
    def default_builder(*args, **kwargs):
        return {"delta": 1}, {"spec_bytes": 70}
    def judge(ledger):
        return {"passed": passed, "status": "passed" if passed else "rejected", "ledger": ledger,
                "audit": {"status": "verified" if audited else "unavailable", "sql": "SQL-PRIVATE"},
                "blind": {"candidate": {"p99": 1.2, "sql": "SQL-PRIVATE", "row_ids": [3]}}}
    return DoctorSession(adapter, records, records, judge, log_path=tmp_path / "trace.jsonl",
                         max_steps=max_steps, candidate_seconds=seconds, repair_builder=builder or default_builder)


def stage(s):
    return s.call("apply_repair_and_judge", {"level": "L1_ablate", "config": {}},
                  hypothesis="tail moves in a single direction", expected="P99 improves")


def commit(s):
    return s.call("checkpoint_op", {"action": "commit", "reason": "met gates"})


def test_scope_and_split_boundary(tmp_path):
    s = session(tmp_path)
    assert "apply_repair_and_judge" in s.registry
    assert "run_grad_attribution" not in s.registry
    assert s.call("run_forward_and_hook", {"split": "blind", "query_ids": [1], "layers": ["x"],
            "save_handle": "a"})["status"] == "error"
    assert s.call("run_analysis_script", {"operation": "svd", "code": "print(1)", "input_handles": ["a.x"]})["status"] == "error"
    out = s.call("run_forward_and_hook", {"split": "golden", "query_ids": [0, 2], "layers": ["x"],
                                          "save_handle": "a"})
    assert out["evidence"]["handles"] == {"a.x": [2, 2]}
    result = s.call("run_analysis_script", {"operation": "svd", "input_handles": ["a.x"]})
    assert result["evidence"]["explained_energy_top5"][0] == pytest.approx(1)
    assert result["steps_remaining"] == 26


def test_restricted_script_combines_local_matrix_operations(tmp_path):
    s = session(tmp_path)
    s.store.put("support", {"a": [[2, 1], [4, 3]], "b": [[1, 1], [2, 3]]})
    result = s.call("run_analysis_script", {
        "input_handles": ["support.a", "support.b"],
        "code": ('x = STORE["support.a"] - STORE["support.b"]\n'
                 '_, singular, _ = np.linalg.svd(x, full_matrices=False)\n'
                 'print(singular[:2])\nprint(np.mean(x))\n'
                 'print(torch.mean(torch.as_tensor(x)))'),
    })
    assert result["status"] == "ok"
    svd, numpy_mean, torch_mean = result["evidence"]["stdout"].splitlines()
    assert json.loads(svd) == pytest.approx([5**.5, 0])
    assert float(numpy_mean) == float(torch_mean) == .75


@pytest.mark.parametrize("code", [
    'import os',
    'print(STORE["support.a"].__class__)',
    'print(STORE["support.b"].shape)',
    'print(STORE["support.a"][0, 0])',
    'print(np.mean(STORE["support.a"][0, 0]))',
    'print(np.mean(STORE["support.a"], axis=()))',
    'x = STORE["support.a"]\nnp.save("/tmp/analysis-output", x)',
])
def test_restricted_script_rejects_unapproved_access_and_output(tmp_path, code):
    s = session(tmp_path)
    s.store.put("support", {"a": [[1, 2], [3, 4]], "b": [[4, 3], [2, 1]]})
    result = s.call("run_analysis_script", {"input_handles": ["support.a"], "code": code})
    assert result["status"] == "error" and result["evidence"]["reason"] == "analysis script rejected"


def test_restricted_script_truncates_stdout_and_obeys_deadline(tmp_path, monkeypatch):
    from cardest_doctor.framework import analysis_script

    s = session(tmp_path)
    s.store.put("a", {"x": [[1, 2], [3, 4]]})
    code = "\n".join(['print("' + "x" * 128 + '")'] * 28)
    args = {"input_handles": ["a.x"], "code": code}
    output = s.call("run_analysis_script", args)
    assert output["status"] == "ok" and len(output["evidence"]["stdout"]) == 3500
    monkeypatch.setattr(analysis_script, "SCRIPT_TIMEOUT", 0)
    output = s.call("run_analysis_script", args)
    assert output["status"] == "error" and output["evidence"]["error"] == "TimeoutError"


@pytest.mark.parametrize("passed,audited", [(False, False), (True, False), (False, True)])
def test_failure_always_rolls_back_without_private_fields(tmp_path, passed, audited):
    s = session(tmp_path, passed=passed, audited=audited)
    assert commit(s)["status"] == "error"
    r = stage(s)
    assert r["decision"] == "rollback"
    assert r["evidence"]["passed"] is False
    assert s.adapter.weight == 0 and s.last_commit is None
    assert commit(s)["status"] == "error"
    text = (tmp_path / "trace.jsonl").read_text()
    assert "SQL-PRIVATE" not in text and "row_ids" not in text
    assert {"hypothesis", "action", "evidence", "decision"} <= json.loads(text.splitlines()[1]).keys()


def test_commit_then_finish_discards_only_new_candidate(tmp_path):
    s = session(tmp_path)
    assert stage(s)["decision"] == "await_commit"
    assert commit(s)["decision"] == "commit"
    assert s.adapter.weight == 1
    assert stage(s)["decision"] == "await_commit"
    s.finish()
    assert s.adapter.weight == 1


def test_budget_limits_stdio_requests_and_rolls_back_uncommitted(tmp_path):
    s = session(tmp_path, max_steps=3)
    hooks = {"query_ids": [0], "layers": ["x"], "save_handle": "abc"}
    requests = [
        {"tool": "run_forward_and_hook", "arguments": hooks},
        {"tool": "run_forward_and_hook", "arguments": hooks},
        {"tool": "apply_repair_and_judge", "arguments": {"level": "L1_ablate", "config": {}}},
        {"tool": "checkpoint_op", "arguments": {"action": "commit", "reason": "wrong"}},
    ]
    source = StringIO("".join(json.dumps(request) + "\n" for request in requests))
    assert s.run_stdio(source, StringIO())["steps"] == 3
    assert s.stopped and s.last_commit is None and s.adapter.weight == 0
    trace = (tmp_path / "trace.jsonl").read_text().splitlines()
    assert json.loads(trace[-1])["decision"] == "rollback_budget"


def test_timeout_rolls_back_partial_mutation(tmp_path):
    def slow(adapter, *a, **k):
        adapter.weight = 9
        time.sleep(.10)
        return {"delta": 1}, {"spec_bytes": 8}
    s = session(tmp_path, seconds=.02, builder=slow)
    assert stage(s)["evidence"]["error"] == "TimeoutError"
    assert s.adapter.weight == 0 and s.pending is None


def test_stdio_eof_and_handles(tmp_path):
    s = session(tmp_path)
    src = StringIO(json.dumps({"tool": "apply_repair_and_judge",
                               "arguments": {"level": "L1_ablate", "config": {}}}) + "\n")
    dst = StringIO()
    s.run_stdio(src, dst)
    responses = [json.loads(line) for line in dst.getvalue().splitlines()]
    assert responses[0]["dossier"]["failure_digest"]["support_tail_ids"]
    assert responses[1]["decision"] == "await_commit" and s.adapter.weight == 0
    store = TensorStore(max_bytes=100)
    store.put("a", {"x": [1, 2, 3], "y": [2, 3, 4]})
    assert analyze(store, "correlation", ["a.x", "a.y"])["pearson_r"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        store.put("a", {"x": [1, 2]})
    with pytest.raises(ValueError):
        store.put("b", {"large": list(range(20))})
    with pytest.raises(ValueError):
        analyze(store, "__import__", ["a.x"])


def test_later_gate_pass_cannot_displace_a_better_verified_commit(tmp_path):
    s = session(tmp_path)
    original_judge = s.judge_candidate
    def judge(ledger):
        report = original_judge(ledger)
        report["objective"] = {"key": "p99"}
        report["blind"]["candidate"]["p99"] = 1.1 if s.adapter.weight == 1 else 1.2
        return report
    s.judge_candidate = judge
    assert stage(s)["decision"] == "await_commit"
    assert commit(s)["decision"] == "commit"
    assert stage(s)["decision"] == "rollback"
    assert s.adapter.weight == 1
