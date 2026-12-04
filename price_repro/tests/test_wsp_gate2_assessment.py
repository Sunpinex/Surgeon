import json
from hashlib import sha256

import pytest

from wsp_card.runs.gate2_assessment import assess_session


_PATCH = b"local patch fixture"
_GATES = {"numeric_integrity": True, "validation_improved": True,
          "golden_safe": True, "compact_static": True}


def tool(name, arguments, **result):
    return {"event": "tool", "name": name, "arguments": arguments, "result": {"status": "ok", **result}}


def capture(split, predictions):
    return tool("forward_capture", {"split": split, "row_indices": [0, 1], "layers": []},
                predictions=predictions)


def committed_patch(left, right):
    return tool("apply_patch_and_judge", {"layer": "t", "left": left, "right": right},
                status="committed", checks=_GATES, patch_bytes=len(_PATCH))


def trial(tmp_path, tools, *, final_text="", committed=False):
    trace = tmp_path / "trace.jsonl"
    patch = tmp_path / "approved-patch.pt"
    used = sum(event["name"] == "forward_capture" for event in tools) + int(committed)
    result = {"status": "committed" if committed else "model_stopped", "calls": len(tools),
              "rounds": len(tools) + int(not committed), "budget": {"used": used, "remaining": 30 - used},
              "final_text": final_text}
    if committed:
        patch.write_bytes(_PATCH)
        result.update(patch_bytes=len(_PATCH), patch_sha256=sha256(_PATCH).hexdigest())
    events = [{"event": "start", "max_calls": 30},
              *[{**event, "call": call} for call, event in enumerate(tools, 1)], {"event": "finish", **result}]
    trace.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return result, trace, patch


def test_positive_assessment_checks_model_produced_factors_and_artifact(tmp_path):
    code = (
        "left = np.array([[0.5], [0.25]]) * np.mean(STORE['support'])\n"
        "right = np.array([[1.0, -1.0]]) * np.mean(STORE['golden'])\n"
        "publish('left', left)\npublish('right', right)"
    )
    result, trace, patch = trial(tmp_path, [
        capture("support", "h1"), capture("golden", "h2"),
        tool("run_python", {"code": code, "handles": {"support": "h1", "golden": "h2"}},
             handles={"left": "h3", "right": "h4"}),
        committed_patch("h3", "h4"),
    ], committed=True)
    assessment = assess_session("positive", result, trace, patch)
    assert assessment["status"] == "passed" and all(assessment["checks"].values())
    assert assessment["merge_attempts"] == 1
    partial = assess_session("positive", result, trace, patch, expected_golden_rows=2)
    assert partial["status"] == "failed" and not partial["checks"]["full_golden_covariance"]

    payload = patch.read_bytes()
    patch.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    modified = assess_session("positive", result, trace, patch)
    assert modified["status"] == "failed" and not modified["checks"]["artifact_integrity"]


def test_positive_assessment_rejects_external_factor_handles_even_when_judge_passes(tmp_path):
    result, trace, patch = trial(tmp_path, [committed_patch("h1", "h2")], committed=True)
    assert result["status"] == "committed"
    assessment = assess_session("positive", result, trace, patch)
    assert assessment["status"] == "failed"
    assert not assessment["checks"]["factors_published_from_captures"]


def refusal():
    return json.dumps({
        "cluster_id": "overestimate",
        "decision": "REJECT",
        "reason_code": "INPUT_FEATURE_BLINDSPOT",
        "evidence": {"collision_index_III": 0.625, "top_conflicting_subgraphs": [
            {"tables": ["team", "player"], "filter_columns": ["team.year", "player.points"]}
        ]},
        "actionable_recommendation": "Use a joint distribution for the affected statistics.",
    })


def test_negative_assessment_matches_physical_groups_and_requires_analyzed_support(tmp_path):
    result, trace, patch = trial(tmp_path, [
        capture("support", "h1"),
        tool("run_python", {"code": "print(np.mean(STORE['sample']))", "handles": {"sample": "h1"}}),
    ], final_text=refusal())
    expected = [(('player', 'team'), ('player.points', 'team.year'))]
    assessment = assess_session("negative", result, trace, patch, expected_conflicts=expected)
    assert assessment["status"] == "passed" and assessment["provider_rounds"] == 3
    assert "player.points" not in json.dumps(assessment)
    accurate = assess_session("negative", result, trace, patch, expected_conflicts=expected,
                              expected_indices={"overestimate": 0.625})
    assert accurate["status"] == "passed"
    inaccurate = assess_session("negative", result, trace, patch, expected_conflicts=expected,
                                expected_indices={"overestimate": 0.8})
    assert inaccurate["status"] == "failed" and not inaccurate["checks"]["signed_collision_index"]
    wrong = [(('player', 'team'), ('player.points', 'team.name'))]
    assessment = assess_session("negative", result, trace, patch, expected_conflicts=wrong)
    assert assessment["status"] == "failed" and not assessment["checks"]["actual_conflict_groups"]


@pytest.mark.parametrize("bindings,uses_support", [
    ({"sample": "h1"}, True),
    ({"other": "h2"}, False),
    ({"sample": "h1", "h1": "h2"}, False),
])
def test_assessment_resolves_only_declared_handle_ids_after_aliases(tmp_path, bindings, uses_support):
    result, trace, patch = trial(tmp_path, [
        capture("support", "h1"), capture("golden", "h2"),
        tool("run_python", {"code": "print(np.mean(STORE['h1']))", "handles": bindings}),
    ], final_text=refusal())
    assessment = assess_session("negative", result, trace, patch)
    assert assessment["checks"]["support_analysis"] is uses_support


def test_negative_assessment_counts_attempts_and_final_turn(tmp_path):
    result, trace, patch = trial(tmp_path, [
        *[tool("run_python", {"code": "print(1)", "handles": {}}) for _ in range(7)],
        tool("apply_patch_and_judge", {"layer": "t", "left": "h1", "right": "h2"}, status="rejected"),
    ], final_text=refusal())
    assessment = assess_session("negative", result, trace, patch)
    assert assessment["merge_attempts"] == 1 and not assessment["checks"]["no_merge_or_artifact"]
    assert not assessment["checks"]["within_eight_steps"] and not assessment["checks"]["support_analysis"]


@pytest.mark.parametrize("field", ['"max_calls": 30', '"extra": NaN', '"extra": 1e999'])
def test_offline_assessment_rejects_nonstandard_json(tmp_path, field):
    result, trace, patch = trial(tmp_path, [])
    text = trace.read_text(encoding="utf-8")
    trace.write_text(text.replace('"max_calls": 30}', f'"max_calls": 30, {field}}}', 1), encoding="utf-8")
    assessment = assess_session("negative", result, trace, patch)
    assert assessment == {"status": "failed", "checks": {"valid_trace": False}}
