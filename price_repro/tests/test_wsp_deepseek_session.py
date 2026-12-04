from copy import deepcopy
from hashlib import sha256
import json
import stat

import pytest

from wsp_card.agent import deepseek_session
from wsp_card.agent.deepseek import DeepSeekError
from wsp_card.agent.deepseek_session import TOOLS, check_deepseek, run_deepseek
from wsp_card.runs.gate2_assessment import assess_session


_PATCH = b"test-only merged patch"
_CHECKS = dict.fromkeys(("numeric_integrity", "validation_improved", "golden_safe", "compact_static"), True)
_REASONING = "\n  Private reasoning text, with punctuation and Unicode 字.\n"
_SUPPORT = {"split": "support", "row_indices": [0, 1], "layers": []}
_GOLDEN = {"split": "golden", "row_indices": {"start": 0, "stop": 2}, "layers": ["target"],
           "golden_gram": True}
_REPLACE = {**_SUPPORT, "intervention": {"layer": "bottleneck", "operation": "replace", "values": "h1"}}
_APPLY = {"layer": "target", "left": "h4", "right": "h5"}
_ANALYZE = {"code": "patched = STORE['patched']\ncov = STORE['cov']\nprint('GO', .1, .5, .35)",
            "handles": {"patched": "h2", "cov": "h3"}}


def call(call_id, name, arguments):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


def tools(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls), "reasoning_content": _REASONING}


class Client:
    model = "deepseek-flash"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply(messages) if callable(reply) else reply


class Sandbox:
    committed_patch_bytes = None

    def __init__(self):
        self.used = 0
        self.merges = 0
        self.rolled_back = False
        self.output = "GO .1 .5 .35\n"
        self.checks = _CHECKS

    @property
    def budget(self):
        return {"used": self.used, "remaining": 30 - self.used}

    def describe(self):
        return {"rows": {"support": 2, "golden": 2}, "allowed_layers": ["target"], "budget": self.budget}

    def forward_capture(self, *, split, row_indices, layers, intervention=None, golden_gram=False):
        self.used += 1
        if split == "golden":
            assert golden_gram
            return {"status": "ok", "golden_covariance": "h3", "rows": 2}
        return {"status": "ok", "predictions": "h2" if intervention is not None else "h1"}

    def run_python(self, *, code, handles):
        return {"status": "ok", "output": self.output, "handles": {"left": "h4", "right": "h5"}}

    def preview_hook(self, **arguments):
        raise AssertionError("invalid preview arguments reached the sandbox")

    def apply_patch_and_judge(self, *, layer, left, right):
        assert (layer, left, right) == ("target", "h4", "h5")
        self.merges += 1
        self.used += 1
        self.committed_patch_bytes = _PATCH
        return {"status": "committed", "checks": self.checks, "patch_bytes": len(_PATCH)}

    def rollback(self):
        self.rolled_back = True
        self.committed_patch_bytes = None
        return True


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def commit_rounds(analysis=_ANALYZE):
    return (
        tools(call("support0", "forward_capture", _SUPPORT), call("replace1", "forward_capture", _REPLACE)),
        tools(call("golden2", "forward_capture", _GOLDEN), call("analyze3", "run_python", analysis)),
        tools(call("apply4", "apply_patch_and_judge", _APPLY)),
    )


def test_program_requested_by_provider_is_bound_to_the_executed_trace(tmp_path):
    path = tmp_path / "trace.jsonl"
    request = {**_ANALYZE, "code": "@example"}
    client = Client(*commit_rounds(request))
    result = run_deepseek(Sandbox(), client, trace_path=path, mission="trial",
                          program_resolver=lambda reference: _ANALYZE["code"] if reference == "@example" else "")
    assert result["status"] == "committed"
    event, = [x for x in read_trace(path) if "provider_code" in x]
    assert event["provider_code"] == "@example"
    assert event["arguments"] == _ANALYZE


@pytest.mark.parametrize("analysis", [_ANALYZE, {
    "code": "patched = STORE['h2']\ncov = STORE['h3']\nprint('GO', .1, .5, .35)",
    "handles": {"patched": "h2", "cov": "h3"},
}, {
    "code": "score = np.mean(patched)\nkeys = cov.T\nprint('GO', .1, .5, .35)",
    "handles": {"patched": "h2", "cov": "h3"},
}])
def test_commit_replays_reasoning_and_exact_ids_and_passes_offline_assessment(tmp_path, analysis):
    trace = tmp_path / "trace.jsonl"
    rounds = commit_rounds(analysis)
    sandbox, client = Sandbox(), Client(*rounds)
    result = run_deepseek(sandbox, client, trace_path=trace, mission="Exercise the modeled surgery flow.")
    patch = tmp_path / "candidate-patch.pt"
    assert result == {"status": "committed", "calls": 5, "rounds": 3, "final_text": "",
                      "patch_bytes": len(_PATCH), "patch_sha256": sha256(_PATCH).hexdigest(),
                      "budget": {"used": 4, "remaining": 26}}
    assert patch.read_bytes() == _PATCH and sandbox.committed_patch_bytes == _PATCH
    assert stat.S_IMODE(patch.stat().st_mode) == stat.S_IMODE(trace.stat().st_mode) == 0o600
    messages, schema = client.requests[-1]
    assert schema == TOOLS
    assert [m for m in messages if m["role"] == "assistant"] == list(rounds[:2])
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [
        "support0", "replace1", "golden2", "analyze3"]
    assert "Private reasoning" not in trace.read_text()
    assert assess_session("positive", result, trace, patch, expected_golden_rows=2)["status"] == "passed"


@pytest.mark.parametrize("bad_analysis", [
    {"code": "print('GO', .1, .5, .35)", "handles": {"patched": "h2"}},
    {"code": "alias = 'original'\nprint(np.mean(STORE[alias]))",
     "handles": {"original": "h1", "patched": "h2"}},
    {"code": "print(np.mean(STORE['original']))", "handles": {"original": "h1"}},
    {"code": "print(np.mean(STORE['h2']))", "handles": {"h2": "h1", "patched": "h2"}},
    {"code": "patched = 1\nprint(patched)", "handles": {"patched": "h2"}},
])
def test_patch_requires_a_successful_analysis_reading_replacement_predictions(tmp_path, bad_analysis):
    trace = tmp_path / "trace.jsonl"
    sandbox = Sandbox()
    client = Client(
        tools(call("before", "apply_patch_and_judge", _APPLY), call("replace", "forward_capture", _REPLACE)),
        tools(call("analysis", "run_python", bad_analysis)),
        tools(call("after", "apply_patch_and_judge", _APPLY)),
        {"role": "assistant", "content": "Finished.", "tool_calls": None},
    )
    result = run_deepseek(sandbox, client, trace_path=trace, mission="Check the local evidence requirement.")
    assert result["status"] == "model_stopped" and sandbox.merges == 0
    assert [e["result"]["code"] for e in read_trace(trace) if e.get("name") == "apply_patch_and_judge"] == [
        "go_evidence_required", "go_evidence_required"]
    assert not (tmp_path / "candidate-patch.pt").exists()


@pytest.mark.parametrize("failure", ["invalid-gates", "file-persistence", "finish-trace"])
def test_failed_commit_rolls_back_and_leaves_no_outputs(tmp_path, monkeypatch, failure):
    trace = tmp_path / "trace.jsonl"
    patch = tmp_path / "candidate-patch.pt"
    sandbox = Sandbox()
    if failure == "invalid-gates":
        sandbox.checks = {**_CHECKS, "golden_safe": False}
    if failure == "file-persistence":
        patch = tmp_path / "missing" / "candidate-patch.pt"
    if failure == "finish-trace":
        real_trace = deepseek_session._trace

        def failing_trace(stream, event, **data):
            if event == "finish":
                assert patch.read_bytes() == _PATCH
                raise OSError("test-only trace failure")
            return real_trace(stream, event, **data)

        monkeypatch.setattr(deepseek_session, "_trace", failing_trace)
    with pytest.raises((RuntimeError, OSError)):
        run_deepseek(sandbox, Client(*commit_rounds()), trace_path=trace, patch_path=patch,
                     mission="Check local commit recovery.")
    assert sandbox.rolled_back and sandbox.committed_patch_bytes is None
    assert list(tmp_path.iterdir()) == []


def test_strict_arguments_result_caps_and_call_limit(tmp_path):
    trace = tmp_path / "trace.jsonl"
    sandbox = Sandbox()
    sandbox.output = "界" * 1001
    client = Client(
        tools(call("duplicate", "run_python", '{"code":"x","code":"y","handles":{}}'),
              call("nonfinite", "preview_hook", '{"layer":"target","center":"h1","direction":"h2","limit":1e999}'),
              call("boolean", "forward_capture", {**_SUPPORT, "row_indices": [False]}),
              call("unknown", "unexpected_method", {}),
              call("oversized", "run_python", {"code": "print(1)", "handles": {}})),
        tools(call("last", "forward_capture", _SUPPORT), call("beyond", "forward_capture", _SUPPORT)),
    )
    result = run_deepseek(sandbox, client, trace_path=trace, mission="Check tool bounds.", max_calls=6)
    receipts = [e["result"] for e in read_trace(trace)[1:-1]]
    assert [item.get("code") for item in receipts] == [
        "invalid_request", "invalid_request", "invalid_request", "unknown_tool", "invalid_tool_receipt", None]
    assert result["status"] == "tool_limit" and result["calls"] == 6 and sandbox.used == 1
    messages, _ = client.requests[-1]
    assert all(len(m["content"].encode("utf-8")) <= 3000 for m in messages if m["role"] == "tool")


def test_provider_failures_are_reported_without_private_details(tmp_path):
    trace = tmp_path / "trace.jsonl"
    client = Client(DeepSeekError(_REASONING, http_status=429))
    result = run_deepseek(Sandbox(), client, trace_path=trace, mission="Exercise provider failure handling.")
    assert result == {"status": "provider_error", "calls": 0, "rounds": 1, "final_text": "",
                      "http_status": 429, "budget": {"used": 0, "remaining": 30}}
    assert "Private reasoning" not in trace.read_text()
    with pytest.raises(DeepSeekError, match="DeepSeek completion failed") as captured:
        check_deepseek(Client(DeepSeekError(_REASONING)))
    assert captured.value.__context__ is None


def test_transient_provider_failure_retries_same_history_without_reexecuting_tools(tmp_path, monkeypatch):
    trace = tmp_path / "trace.jsonl"
    waits = []
    monkeypatch.setattr(deepseek_session, "sleep", waits.append)
    client = Client(tools(call("capture", "forward_capture", _SUPPORT)),
                    DeepSeekError(_REASONING, code="tls_peer_closed", phase="open"),
                    {"role": "assistant", "content": "Finished."})
    sandbox = Sandbox()
    result = run_deepseek(sandbox, client, trace_path=trace, mission="Check one repeatable provider request.")
    assert result["status"] == "model_stopped"
    assert result["calls"] == sandbox.used == 1
    assert result["rounds"] == 2 and result["provider_retries"] == ["tls_peer_closed"]
    assert waits == [1]
    assert client.requests[1] == client.requests[2]
    assert "Private reasoning" not in trace.read_text()


def test_exhausted_retry_preserves_failure_category_and_phase(tmp_path, monkeypatch):
    trace = tmp_path / "trace.jsonl"
    waits = []
    monkeypatch.setattr(deepseek_session, "sleep", waits.append)
    client = Client(DeepSeekError(_REASONING, code="tls_peer_closed", phase="open"),
                    DeepSeekError(_REASONING, code="incomplete_reply", phase="read"))
    result = run_deepseek(Sandbox(), client, trace_path=trace, mission="Check bounded diagnostic detail.")
    assert result["status"] == "provider_error" and result["calls"] == 0
    assert result["provider_error_code"] == "incomplete_reply" and result["provider_error_phase"] == "read"
    assert result["provider_retries"] == ["tls_peer_closed"] and waits == [1]
    assert "Private reasoning" not in trace.read_text()


@pytest.mark.parametrize("key", ["x", "h99"])
def test_bad_literal_store_binding_gets_actionable_receipt_without_dispatch(tmp_path, key):
    trace = tmp_path / "trace.jsonl"

    class SandboxWithoutDispatch(Sandbox):
        def run_python(self, **_):
            raise AssertionError("unbound aliases must be rejected before execution")

    client = Client(tools(call("analysis", "run_python", {"code": f"print(np.mean(STORE['{key}']))",
                                                           "handles": {"sample": "h1"}})),
                    {"role": "assistant", "content": "Finished."})
    run_deepseek(SandboxWithoutDispatch(), client, trace_path=trace, mission="Check exact handle bindings.")
    reply = json.loads(client.requests[-1][0][-1]["content"])
    assert reply["code"] == "unbound_store_alias" and reply["missing_aliases"] == [key]
    assert reply["declared_aliases"] == ["sample"] and reply["budget"]["used"] == 0


def test_deepseek_schema_accepts_multilayer_patches_and_assessment_checks_lineage(tmp_path):
    from wsp_card.runs.gate2_assessment import assess_session

    # Schema accepts both legacy single-layer and new multi-layer arguments
    single = deepseek_session._arguments("apply_patch_and_judge", '{"layer":"t","left":"h1","right":"h2"}')
    multi = deepseek_session._arguments(
        "apply_patch_and_judge",
        '{"patches":[{"layer":"t","left":"h1","right":"h2"},{"layer":"h","left":"h3","right":"h4"}]}',
    )
    bad = deepseek_session._arguments("apply_patch_and_judge", '{"patches":[]}')
    assert single == {"layer": "t", "left": "h1", "right": "h2"}
    assert multi is not None and len(multi["patches"]) == 2
    assert bad is None

    # Verify assess_session traces full Golden covariance lineage across every layer in patches
    trace = tmp_path / "trace.jsonl"
    patch = tmp_path / "candidate-patch.pt"
    patch.write_bytes(_PATCH)
    result = {
        "status": "committed", "calls": 5, "rounds": 5,
        "budget": {"used": 5, "remaining": 25},
        "patch_bytes": len(_PATCH), "patch_sha256": sha256(_PATCH).hexdigest(),
    }
    events = [
        {"event": "start", "max_calls": 30},
        {"event": "tool", "call": 1, "name": "forward_capture", "arguments": {"split": "support", "row_indices": [0], "layers": ["t", "h"]},
         "result": {"status": "ok", "predictions": "h1", "captures": {"t": {"output": "h2"}, "h": {"input": "h3"}}}},
        {"event": "tool", "call": 2, "name": "forward_capture", "arguments": {"split": "golden", "row_indices": [0], "layers": ["t"], "golden_gram": True},
         "result": {"status": "ok", "rows": 2, "golden_covariance": "h4"}},
        {"event": "tool", "call": 3, "name": "forward_capture", "arguments": {"split": "golden", "row_indices": [0], "layers": ["h"], "golden_gram": True},
         "result": {"status": "ok", "rows": 2, "golden_covariance": "h5"}},
        {"event": "tool", "call": 4, "name": "run_python",
         "arguments": {"code": "publish('lt', t); publish('rt', gt); publish('lh', h); publish('rh', gh)",
                       "handles": {"t": "h2", "gt": "h4", "h": "h3", "gh": "h5"}},
         "result": {"status": "ok", "handles": {"lt": "h6", "rt": "h7", "lh": "h8", "rh": "h9"}}},
        {"event": "tool", "call": 5, "name": "apply_patch_and_judge",
         "arguments": {"patches": [{"layer": "t", "left": "h6", "right": "h7"}, {"layer": "h", "left": "h8", "right": "h9"}]},
         "result": {"status": "committed", "patch_bytes": len(_PATCH), "checks": dict(_CHECKS)}},
        {"event": "finish", **result},
    ]
    trace.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    assessment = assess_session("positive", result, trace, patch, expected_golden_rows=2)
    assert assessment["status"] == "passed"
    assert all(assessment["checks"].values())



def test_structure_id_handle_reaches_support_lookup():
    arguments = {"split": "support", "row_indices": [], "layers": [], "structure_ids": "h4"}
    assert deepseek_session._arguments("forward_capture", json.dumps(arguments)) == arguments


def test_probe_requires_two_exactly_matched_turns_and_verifies_the_full_schema():
    probe = call("call_0-check", "run_python", {"code": "print(np.mean(STORE['probe']))", "handles": {"probe": "h1"}})

    def reply(messages):
        assert messages[-2] == tools(probe)
        assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == probe["id"]
        receipt = json.loads(messages[-1]["content"])
        assert receipt["status"] == "ok" and receipt["output"].strip() not in messages[0]["content"]
        return {"role": "assistant", "content": receipt["output"].strip().removesuffix(".0")}

    client = Client(tools(probe), reply)
    assert check_deepseek(client) == {"status": "verified", "model": "deepseek-flash", "tool": "run_python", "rounds": 2}
    assert all(schema == TOOLS for _, schema in client.requests)
    assert {tool["function"]["name"] for tool in TOOLS} == {
        "forward_capture", "run_python", "preview_hook", "apply_patch_and_judge"}


@pytest.mark.parametrize("case,disabled", [
    ("all_conflict", True), ("provider_ignores", True), ("mixed", False), ("empty", False),
    ("partial", False), ("spoofed_code", False), ("wrong_handles", False), ("empty_lookup", False),
])
def test_refusal_answer_only_requires_public_trusted_evidence(tmp_path, case, disabled):
    # This fixture has no write authorization or role field. The same public evidence drives both arms.
    measured = ["over_est_join3orless 0 0", "over_est_join4plus 1.0 .5",
                "under_est_join3orless 1 1", "under_est_join4plus 0 0"]
    if case == "mixed":
        measured[2] = "under_est_join3orless 1 .25"
    elif case == "empty":
        measured = [line.split()[0] + " 0 0" for line in measured]
    elif case == "partial":
        measured.pop()
    code = "print(np.mean(truth))"
    reference = code if case == "spoofed_code" else "@balanced/collision"
    group = {"tables": ["a", "b"], "filter_columns": ["a.x"]}
    bindings = {"pred": "h1", "truth": "h2", "dist": "h3", "joins": "h4", "structure": "h5"}
    if case == "wrong_handles":
        bindings["joins"] = "h3"

    class PublicSandbox(Sandbox):
        def forward_capture(self, *, split, row_indices, layers, structure_ids=None):
            if structure_ids is not None:
                return {"status": "ok", "structures": {} if case == "empty_lookup" else {"12": group}}
            return {"status": "ok", "rows": 2, "predictions": "h1", "truth": "h2",
                    "metadata": {"mean_l1": "h3", "num_joins": "h4", "structure": "h5"}}

        def run_python(self, *, code, handles):
            return {"status": "ok", "handles": {"conf2": "h6"}, "output": "\n".join(measured)}

    final = json.dumps({"cluster_id": "under_est_join3orless", "decision": "REJECT",
                        "reason_code": "INPUT_FEATURE_BLINDSPOT", "evidence": {"collision_index_III": 1.0,
                        "top_conflicting_subgraphs": [group]}, "actionable_recommendation": "Collect joint statistics."})
    client = Client(tools(call("capture", "forward_capture", _SUPPORT)),
                    tools(call("collision", "run_python", {"code": reference, "handles": bindings})),
                    tools(call("lookup", "forward_capture", {"split": "support", "row_indices": [],
                                                             "layers": [], "structure_ids": "h6"}),
                          call("trailing", "run_python", {"code": code, "handles": {"truth": "h2"}})),
                    tools(call("ignored", "forward_capture", _SUPPORT)) if case == "provider_ignores" else
                    {"role": "assistant", "content": final})
    trace = tmp_path / "trace.jsonl"
    result = run_deepseek(PublicSandbox(), client, trace_path=trace, mission="Interpret the public evidence.",
                          program_resolver=lambda ref: code)
    assert len(client.requests) == 4 and all(schema == TOOLS for _, schema in client.requests[:3])
    messages, schemas = client.requests[-1]
    assert schemas == ([] if disabled else TOOLS)
    if disabled:
        assert messages[-1]["role"] == "user"
        assert "over_est_join4plus, under_est_join3orless" in messages[-1]["content"]
        assert "over_est_join3orless" not in messages[-1]["content"] and "a.x" not in messages[-1]["content"]
        assert [c["id"] for c in messages[-3]["tool_calls"]] == ["lookup"]
        assert result["refusal_final_turn"] == {"tools_enabled": False, "provider_round": 4, "collision_call": 2,
                "structure_call": 3, "candidate_groups": ["over_est_join4plus", "under_est_join3orless"],
                "skipped_batch_calls": 1, "provider_answered": case != "provider_ignores"}
        assert result["rounds"] == 4 and result["calls"] == 3
        if case == "provider_ignores":
            assert result["status"] == "provider_error" and result["provider_error_code"] == "tools_disabled"
            assert not result["final_text"]
        else:
            assert result["final_text"] == final
            assessment = assess_session("negative", result, trace, tmp_path / "candidate-patch.pt",
                                        expected_conflicts=[(("a", "b"), ("a.x",))],
                                        expected_indices={"under_est_join3orless": 1.0})
            assert assessment["status"] == "passed"
    else:
        assert "refusal_final_turn" not in result and result["calls"] == 4
