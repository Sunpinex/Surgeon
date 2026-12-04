"""Replay the approved Day 5 intervention using its signed fitting inputs."""

from dataclasses import dataclass
import ast
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import torch

from wsp_card.adapters import PRICEAdapter
from wsp_card.agent.deepseek_session import _dispatch, _go_evidence
from wsp_card.agent.sandbox import SurgerySandbox
from wsp_card.runs.gate1_data import load_fit_data
from wsp_card.runs.gate2_3_run_doctor import _digest, _inventory
from wsp_card.runs.gate2_assessment import _parse_json
from wsp_card.runs.gate2_cohorts import build_blind_cohorts


# This was the passing DeepSeek trial selected before inspecting the frozen data.
APPROVED_REPORT_SHA256 = "f2dbf3069057f16a1f428a89b65cbc88c7905fa0d6139aaa1ef300bed436fb51"
APPROVED_LAMBDA = 0.1
LAMBDA_GRID = (0.001, 0.01, 0.03, APPROVED_LAMBDA, 0.3, 1.0, 10.0)
_LAMBDA_ASSIGNMENT = "\nlam = 0.1\n"
_PROJECTION = "\nP = lam * np.linalg.solve(cov104 + lam * I, K)\n"


@dataclass(frozen=True)
class Day5Replay:
    layer: str
    candidate: torch.Tensor
    ablation: torch.Tensor
    sweep: dict[float, torch.Tensor]
    receipt: dict


def _read_bound(path, expected, limit):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("missing or invalid approved Day 5 artifact")
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit or sha256(payload).hexdigest() != expected:
        raise ValueError("approved Day 5 artifact differs from its pinned digest")
    return payload


def _trial_path(report, relative):
    relative = Path(relative)
    root = report.parent.resolve()
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("approved Day 5 artifact is outside the report directory")
    path = report.parent / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError("approved Day 5 artifact is outside the report directory")
    return path


def _projected_script(code, lam):
    if code.count(_LAMBDA_ASSIGNMENT) != 1 or code.count(_PROJECTION) != 1:
        raise ValueError("approved Day 5 script does not contain the expected projection")
    if lam is None:
        return code.replace(_PROJECTION, "\nP = K\n")
    return code.replace(_LAMBDA_ASSIGNMENT, f"\nlam = {lam!r}\n")


def _replay_tools(sandbox, events):
    replaced_predictions = set()
    go = False
    for event in events:
        name, arguments, recorded = event["name"], event["arguments"], event["result"]
        if name not in {"forward_capture", "run_python"}:
            raise ValueError("approved Day 5 trace contains an unexpected pre-merge tool")
        # Rejected calls published no handles and performed no forward work in this trace.
        if recorded["status"] != "ok":
            continue
        result = _dispatch(sandbox, name, arguments, go)
        # Forward summaries can vary with numerical libraries. Handle allocation, cohort
        # sizes, and forward accounting must still match the recorded trial exactly.
        compared = recorded.keys() - {"output", "summary"}
        if any(result.get(key) != recorded[key] for key in compared):
            raise ValueError(f"Day 5 trace replay diverged at tool call {event['call']}")
        intervention = arguments.get("intervention")
        if (name == "forward_capture" and arguments["split"] == "support" and intervention
                and intervention["operation"] == "replace"):
            replaced_predictions.add(result["predictions"])
        if name == "run_python" and not go:
            go = _go_evidence(arguments, result, replaced_predictions)
    if not go or sandbox.committed_patch_bytes is not None:
        raise ValueError("Day 5 replay did not reproduce the pre-merge GO evidence")


def _variant_delta(sandbox, layer, solve, lam):
    variant = {"code": _projected_script(solve["code"], lam), "handles": solve["handles"]}
    result = sandbox.run_python(**variant)
    if result.get("status") != "ok" or set(result.get("handles", ())) != {"fL", "fR"}:
        raise ValueError("matched Day 5 projection variant failed")
    handles = result["handles"]
    delta, _, _ = sandbox._patch_entry(layer, handles["fL"], handles["fR"])
    return delta.float()


@torch.no_grad()
def replay_day5(day1: Path, checkpoint: Path, day5_report: Path, *, device: str = "cpu") -> Day5Replay:
    """Return the approved patch and support-only projection variants as CPU float32 deltas."""
    report_path = Path(day5_report)
    report = _parse_json(_read_bound(report_path, APPROVED_REPORT_SHA256, 64 * 1024))
    entry = report["sessions"]["positive"]
    trace = _read_bound(_trial_path(report_path, entry["trace"]), entry["trace_sha256"], 8 * 1024**2)
    start, *tools, finish = (_parse_json(line) for line in trace.splitlines())
    merge = tools[-1]
    solve = tools[-2]["arguments"]
    if (finish["status"] != "committed" or merge["name"] != "apply_patch_and_judge"
            or merge["result"]["status"] != "committed" or tools[-2]["name"] != "run_python"
            or tools[-2]["result"]["handles"] != {"fL": merge["arguments"]["left"],
                                                      "fR": merge["arguments"]["right"]}):
        raise ValueError("approved Day 5 trace does not bind the final projection and merge")
    layer = merge["arguments"]["layer"]
    artifact = _read_bound(_trial_path(report_path, entry["patch"]), finish["patch_sha256"], 499_999)
    if len(artifact) != finish["patch_bytes"] or len(artifact) != merge["result"]["patch_bytes"]:
        raise ValueError("approved Day 5 artifact size differs from its trace")
    patch = torch.load(BytesIO(artifact), map_location="cpu", weights_only=True)
    if patch["layer"] != layer or patch["left"].shape[1] != 8 or patch["right"].shape[0] != 8:
        raise ValueError("approved Day 5 artifact differs from the recorded layer or rank")
    candidate = (patch["left"] @ patch["right"]).float()

    fit = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    if fit.manifest_sha256 != report["manifest_sha256"] or _digest(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Day 5 trial differs from the signed fitting inputs or checkpoint")
    positive = build_blind_cohorts(fit)["positive"]
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    # Only the row counts are used by the sandbox to reconstruct its original inventory.
    costs = start["inventory"]["forward_cost"]
    budget_only = SimpleNamespace(preview_rows=costs["preview_hook"] * 1024,
                                  judge_rows=costs["apply_patch_and_judge"] * 1024)
    sandbox = SurgerySandbox(adapter, support=positive.examples, golden=fit.golden_examples,
                             support_truth=positive.truth, golden_occurrences=fit.golden_occurrences,
                             support_metadata=positive.metadata, support_structures=positive.structures,
                             judge=budget_only, allowed_layers=(layer,), write_authorized=False)
    inventory = _inventory(sandbox, positive)
    if any(value != entry.get(key) for key, value in inventory.items()) or sandbox.describe() != start["inventory"]:
        raise ValueError("signed inputs do not reconstruct the approved Day 5 trial cohort")

    _replay_tools(sandbox, tools[:-1])
    replay, _, _ = sandbox._patch_entry(layer, merge["arguments"]["left"], merge["arguments"]["right"])
    replay = replay.float()
    bitwise_match = torch.equal(replay, candidate)
    if not torch.allclose(replay, candidate, rtol=2e-6, atol=1e-9):
        raise ValueError("replayed Day 5 update does not match the approved float32 artifact")

    ablation = _variant_delta(sandbox, layer, solve, None)
    sweep = {lam: candidate if lam == APPROVED_LAMBDA else _variant_delta(sandbox, layer, solve, lam)
             for lam in LAMBDA_GRID}
    receipt = {
        "day5_report_sha256": APPROVED_REPORT_SHA256,
        "positive_trace_sha256": entry["trace_sha256"],
        "approved_patch_sha256": finish["patch_sha256"],
        "approved_patch_bytes": len(artifact),
        "approved_lambda": APPROVED_LAMBDA,
        "lambda_grid": list(LAMBDA_GRID),
        "rank": 8,
        "scale": -0.5,
        "device": str(device),
        "replay_bitwise_float32_match": bitwise_match,
        "replay_max_float32_absolute_error": float((replay - candidate).abs().max()),
        "support_cohort_sha256": positive.selection_sha256,
        "golden_rows": len(fit.golden_examples),
    }
    return Day5Replay(layer, candidate, ablation, sweep, receipt)


class _ScaleProjection(ast.NodeTransformer):
    """Change only the declared soft projection. The rest of the solve is replayed."""

    def __init__(self, multiplier):
        self.multiplier = multiplier
        self.count = 0

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "soft_project"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "np"):
            if len(node.args) != 3 or node.keywords:
                raise ValueError("invalid soft projection in approved trace")
            self.count += 1
            if self.multiplier is None:
                return node.args[1]
            node.args[2] = ast.BinOp(node.args[2], ast.Mult(), ast.Constant(self.multiplier))
        return node


def _balanced_replay(trace, sandbox, selected, multiplier):
    steps = 0
    chosen = False
    gram_layers = {}
    edited = set()
    for event in trace:
        if event.get("event") != "tool":
            continue
        name, recorded, args = event["name"], event["result"], event["arguments"]
        if name == "apply_patch_and_judge":
            if recorded.get("attempt") == selected:
                chosen = True
                break
            continue
        if recorded["status"] != "ok":
            continue
        if name not in {"forward_capture", "run_python"}:
            raise ValueError("independent replay accepts only support, Golden and numeric tools")
        if name == "run_python":
            code = ast.parse(args["code"])
            for call in ast.walk(code):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "soft_project"):
                    cov = call.args[0]
                    if isinstance(cov, ast.Name):
                        handle = args["handles"].get(cov.id)
                    elif (isinstance(cov, ast.Subscript) and isinstance(cov.value, ast.Name)
                          and cov.value.id == "STORE" and isinstance(cov.slice, ast.Constant)):
                        handle = args["handles"].get(cov.slice.value, cov.slice.value)
                    else:
                        handle = None
                    if handle not in gram_layers:
                        raise ValueError("soft projection must use a bound full Golden covariance")
                    edited.add(gram_layers[handle])
            transform = _ScaleProjection(multiplier)
            variant = transform.visit(code)
            steps += transform.count
            if transform.count and multiplier != 1.0:
                args = {**args, "code": ast.unparse(ast.fix_missing_locations(variant))}
        result = getattr(sandbox, name)(**args)
        if (result.get("status") != "ok" or any(result.get(key) != recorded[key] for key in
                recorded.keys() - {"budget", "summary", "output", "status"})):
            raise ValueError(f"balanced replay disagrees at tool call {event['call']}")
        if (name == "forward_capture" and args["split"] == "golden" and args.get("golden_gram")
                and result["rows"] == trace[0]["inventory"]["rows"]["golden"]):
            gram_layers[result["golden_covariance"]] = args["layers"][0]
    if (not chosen or not args.get("patches") or steps < 2 * len(args["patches"])
            or not {p["layer"] for p in args["patches"]} <= edited):
        raise ValueError("selected trial lacks replayable multilayer soft projections")
    specs = sandbox._patch_specs(None, None, None, args["patches"])
    _, raw = sandbox._build_patches(specs)
    return raw, steps


@torch.no_grad()
def replay_balanced(day1, checkpoint, day5_report, *, device):
    report = _parse_json(Path(day5_report).read_bytes())
    positive = report["sessions"]["positive"]
    events = [_parse_json(line) for line in _read_bound(
        _trial_path(day5_report, positive["trace"]), positive["trace_sha256"], 8 * 1024**2).splitlines()]
    start, finish = events[0], events[-1]
    selected = finish["selected_attempt"]
    if (report.get("status") != "passed" or report.get("protocol", {}).get("balanced") is not True
            or report["protocol"].get("two_rounds") is not True or finish["status"] != "committed"
            or finish.get("judge_attempts") != 2 or selected not in (1, 2)
            or len(set(finish.get("judge_rounds", []))) != 2):
        raise ValueError("two independently scored provider proposals are required before final preparation")
    official = _read_bound(_trial_path(day5_report, positive["patch"]), finish["patch_sha256"], 499_999)
    fit = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    cohort = build_blind_cohorts(fit, mode="balanced")["positive"]
    if fit.manifest_sha256 != report["manifest_sha256"] or cohort.selection_sha256 != positive["selection_sha256"]:
        raise ValueError("balanced replay differs from the signed cohort")
    inventory = start["inventory"]
    judge = SimpleNamespace(preview_rows=1024 * inventory["forward_cost"]["preview_hook"],
                            judge_rows=1024 * inventory["forward_cost"]["apply_patch_and_judge"])
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    variants = {}
    truth = torch.load(BytesIO(official), map_location="cpu", weights_only=True)
    layers = truth.get("layers", {})
    if truth.get("schema") != 2 or len(layers) < 2:
        raise ValueError("upgraded trial must publish a multilayer static patch")
    for scale in (1.0, None, 0.1, 0.3, 3.0, 10.0):
        sandbox = SurgerySandbox(adapter, support=cohort.examples, golden=fit.golden_examples,
                                 support_truth=cohort.truth, golden_occurrences=fit.golden_occurrences,
                                 support_metadata=cohort.metadata, support_structures=cohort.structures,
                                 judge=judge, max_units=45, max_judge_attempts=2, allowed_layers=tuple(layers))
        raw, count = _balanced_replay(events, sandbox, selected, scale)
        parts = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)["layers"]
        if set(parts) != set(layers):
            raise ValueError("counterfactual changed the set of edited layers")
        for layer, ref in layers.items():
            equal = all(torch.equal(parts[layer][side], ref[side]) for side in ("left", "right"))
            if (scale == 1.0 and not equal) or (scale is None and equal):
                raise ValueError(f"independent projection replay failed on layer {layer}")
        variants[scale] = official if scale == 1.0 else raw
    return variants, {"approved_lambda": 1.0, "lambda_unit": "multiplier_for_both_approved_layer_lambdas",
                      "rank": {key: item["rank"] for key, item in layers.items()},
                      "approved_patch_sha256": finish["patch_sha256"], "selected_attempt": selected,
                      "positive_trace_sha256": positive["trace_sha256"], "projection_calls": count,
                      "replay_bitwise_float32_match": True, "factors_bitwise_equal": True}
