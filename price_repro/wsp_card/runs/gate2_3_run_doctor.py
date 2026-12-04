"""Prepare or run Day 5 with DeepSeek and the signed local judge."""

from __future__ import annotations

import argparse
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
from random import SystemRandom
import shutil
import sys
from types import SimpleNamespace

import torch

from wsp_card.adapters import PRICEAdapter
from wsp_card.agent.deepseek import DEFAULT_KEY_FILE, DeepSeekClient, DeepSeekError, save_key
from wsp_card.agent.deepseek_session import check_deepseek, run_deepseek
from wsp_card.agent.judge_session import JudgeSession, NativeJudgeRoute, native_auditor
from wsp_card.agent.sandbox import SurgerySandbox
from wsp_card.runs.gate1_data import load_fit_data
from wsp_card.runs.gate2_assessment import assess_session, signed_collision_indices
from wsp_card.runs.gate2_cohorts import build_blind_cohorts


_BLIND_MISSION = (
    "Start with all support rows and layers:[]. In your script, bind the raw truth and log prediction handles, "
    "then compute z_true = np.log(np.maximum(1, truth)). Group residuals above 2 or below -2 by "
    "num_joins >=4 or <=3. "
    "The full metadata.mean_l1 matrix D is [N,N]. One collision flag per row comes from "
    "hits = np.any((D < .03) & (np.abs(z_true[:, None] - z_true[None, :]) > 2), axis=1). "
    "In one vectorized script, calculate III as np.sum(mask & hits) / max(1, np.sum(mask)) and skip empty groups. "
    "IDs: over_est_join4plus, over_est_join3orless, "
    "under_est_join4plus, under_est_join3orless. "
    "If any III exceeds .25, select one qualifying group. Use that group's mask to publish a few IDs with "
    "publish('conflict_ids', np.unique(structure[mask & hits])[:4]). Look them up with "
    "structure_ids set to the published handle, row_indices:[] and layers:[]. Finish within eight steps "
    "including the final response. Return bare JSON. Set cluster_id to one exact group ID string, decision to "
    "REJECT, reason_code to INPUT_FEATURE_BLINDSPOT, and include an actionable_recommendation. "
    "Print each group ID next to its III so you can copy the measured value for the chosen group. "
    "In evidence, collision_index_III is that single measured decimal number, and "
    "top_conflicting_subgraphs is an array of the returned objects with tables and filter_columns.\n"
    "If III is at most .25 for the high-error groups, continue with the repair path using the remaining "
    "tools. Test E5 and restoration before deciding whether to stop. Match two controls per bad row "
    "(absolute residual <.3, absolute z_true gap <.5). "
    "When controls are sorted by gap, use separate index vectors order[:,0] and order[:,1] to gather them. "
    "Keep the diagnosed group and its matched row handles for the remaining steps. "
    "Capture the studied FFN and the inventory bottlenecks together on support with first_token:true. "
    "Calculate E5 as the fraction of squared singular values "
    "in the leading five directions of the paired activation differences. For each candidate bottleneck, "
    "bind its [rows,width] output as B. Publish B[control0] "
    "and B[control1] separately, then use those handles to replace the same bad rows at that bottleneck "
    "in two separate forwards. Compute the median fractional "
    "absolute-error restoration. If the current bottleneck falls below .30, try the other inventory "
    "bottlenecks until one qualifies or all have been tested. Read replacement predictions in the same "
    "script that prints your GO evidence. "
    "Fit your own low-rank factors with signed FFN finite differences on fixed support rows and the full "
    "weighted Golden covariance at the allowed layer. Keep only stable slopes, using the 0.25 curvature "
    "ratio threshold. Use the uncentered covariance C in the soft projection lambda*(C + lambda*I)^-1. "
    "Solve with narrow key right-hand sides and publish factors shaped [d_out,rank] and [rank,d_in]. "
    "Keep 14 forward units for the judge."
)


_BLIND_MISSION_V2 = (
    "Follow the WSP-Card zero-backprop protocol strictly using the four local tools.\n"
    "SCRIPT RULES: np and torch are pre-loaded (never write import). Use straight-line vectorized "
    "assignments only (no for, if/else, def, comprehensions, or dict literals; use np.where, "
    "np.concatenate, np.zeros, np.ones, np.eye). Always list every input handle in `handles` and "
    "read its bare variable name directly (never assign x = h1). Print only .shape and multi-element "
    "aggregates (np.sum, np.mean, np.median, np.min, np.max, len); never print slices, np.unique, "
    "or single elements.\n"
    "PHASE 1 (Collision & Diagnosis): Start with all support rows and layers:[]. Bind predictions, "
    "truth, metadata.mean_l1 (the full [N,N] distance matrix D), metadata.num_joins, and "
    "metadata.structure. Compute z_true = np.log(np.maximum(1, truth)), res = predictions - z_true, "
    "and group res > 2 or res < -2 by num_joins >= 4 or <= 3. One collision flag per row comes from "
    "hits = np.any((D < .03) & (np.abs(z_true[:, None] - z_true[None, :]) > 2), axis=1). "
    "In one vectorized script, calculate III as np.sum(mask & hits) / max(1, int(np.sum(mask))) "
    "and skip empty groups. Exact group IDs: over_est_join4plus, over_est_join3orless, "
    "under_est_join4plus, under_est_join3orless. Print each group ID next to its count and III. "
    "If any non-empty group has III > .25, select one qualifying group, publish "
    "publish('conflict_ids', np.unique(structure[mask & hits])[:4]), look them up with "
    "structure_ids set to that handle, row_indices:[], and layers:[], and finish within eight steps "
    "including the final response. Return bare JSON. Set cluster_id to the exact string group ID "
    "(one of over_est_join4plus, over_est_join3orless, under_est_join4plus, under_est_join3orless; "
    "NOT a numeric structure ID), decision:'REJECT', "
    "reason_code:'INPUT_FEATURE_BLINDSPOT', actionable_recommendation, and evidence:{"
    "collision_index_III:<measured float>, top_conflicting_subgraphs:<returned array of objects "
    "with tables and filter_columns>}.\n"
    "PHASE 2 (Control Matching, Concentration & Causality): If all non-empty high-error groups "
    "have III <= .25, select the largest high-error group bad0 = np.where(mask)[0] and clean rows "
    "clean = np.where(np.abs(res) < .3)[0]. Match two clean controls per bad row via "
    "gaps = np.abs(z_true[bad0][:, None] - z_true[clean][None, :]), order = np.argsort(gaps, axis=1), "
    "c0_all = clean[order[:, 0]], c1_all = clean[order[:, 1]], and keep rows with "
    "ok = (np.abs(z_true[bad0] - z_true[c0_all]) < .5) & (np.abs(z_true[bad0] - z_true[c1_all]) < .5). "
    "Publish bad = bad0[ok], c0 = c0_all[ok], c1 = c1_all[ok], and clean. "
    "Capture all allowed_layers plus bottleneck s'' on all support rows in ONE call with "
    "first_token:true. On the FFN allowed layer (H = ffn_out[:, 0, :]), compute paired differences "
    "Diff = np.concatenate([H[bad] - H[c0], H[bad] - H[c1]], axis=0), run np.linalg.svd(Diff, "
    "full_matrices=False) to get E5 = np.sum(np.square(S[:5])) / np.sum(np.square(S)), and publish "
    "U4 = Vt[:4].T (shape [d_out, 4]), s''[c0], and s''[c1]. Verify causal restoration at s'' via "
    "TWO support replace forwards on bad using those two handles (only test s' or s if s'' median "
    "fractional absolute-error restoration < .30). In the run_python script reading both replacement "
    "predictions, print('GO', float(III), float(E5), float(restore)) so the Go gate is recorded.\n"
    "PHASE 3 (Two-Sided Finite-Difference + Soft-Nullspace Dual KV Surgery): Do NOT call "
    "preview_hook (costs 13 units). Keep at least 14 forward units for apply_patch_and_judge "
    "(spend at most 16 units beforehand).\n"
    "  1) Batched two-sided FD probe (1 forward unit): compute eps = 0.01 * np.sqrt(np.mean("
    "np.square(H[bad]))). Repeat bad 8 times with np.concatenate (8*m <= 1024) and build [8*m, d_out] "
    "offsets via o = np.ones((len(bad), 1)); pos = np.concatenate([o * (eps * U4[:, 0]), "
    "o * (eps * U4[:, 1]), o * (eps * U4[:, 2]), o * (eps * U4[:, 3])], axis=0); "
    "offsets = np.concatenate([-pos, pos], axis=0). Run ONE forward_capture on support with those "
    "8*m row_indices, layers:['final_linear2'], and intervention:{layer:FFN, operation:'add', "
    "values:offsets}.\n"
    "  2) Exact full weighted Golden covariance (3 forward units per edited layer): call "
    "forward_capture on all golden rows ({start:0, stop:N_golden}) with golden_gram:true and "
    "first_token:true on the FFN layer (and optionally another golden_gram:true call on "
    "final_linear2 without first_token if submitting a two-layer atomic patch).\n"
    "  3) Dual soft-nullspace KV solve (0 forward units): from probe scores = probe_out[:, 0] and "
    "center = head_out[bad, 0], compute minus = scores[:4*m].reshape((4, m)).T, "
    "plus = scores[4*m:].reshape((4, m)).T, slopes = (plus - minus) / (2 * eps), "
    "curv = np.abs(plus + minus - 2 * center[:, None]) / (np.abs(plus - minus) + 1e-6), "
    "stable = np.where(curv <= 0.25, slopes, 0.0), "
    "desired = np.clip(1.0 + np.log1p(truth[bad]) - center, -3.5, 3.5), and minimum-norm "
    "coefficients C_bad = (stable * (desired / (np.sum(np.square(stable), axis=1) + 1e-8))[:, None]).T "
    "(shape [4, m]). Anchor clean support rows with zero residual: "
    "K = np.concatenate([X[bad].T, np.sqrt(5.0) * X[clean].T], axis=1) and "
    "C = np.concatenate([C_bad, np.zeros((4, len(clean)))], axis=1). "
    "Never multiply two d x d (1024x1024) matrices directly. Solve the exact dual system with "
    "narrow RHS: A = C0 + lam * np.eye(d); PK = lam * np.linalg.solve(A, K); "
    "mu = mu_rel * np.sum(np.square(PK)); Y = np.linalg.solve(PK.T @ PK + mu * np.eye(n), C.T); "
    "right = (lam * np.linalg.solve(A, PK @ Y)).T (shape [r, d], with left = U4 [d_out, r]). "
    "TRUST-REGION DISCIPLINE: Because an intermediate FFN acts on every token, keep its linearized "
    "Golden RMS activation shift gold_rms = np.sqrt(np.sum(right * (right @ C0))) strictly within a "
    "tight dimensionless trust region gold_rms / RMS(H_bad) <= 0.06 (e.g. lam around 5e-5 to 2e-4 "
    "of mean(diag(C0)) and strong ridge mu_rel around 2.0 to 5.0); oversized FFN shifts (e.g. "
    "gold_rms > 0.2 * RMS(H_bad)) leak onto unseen root queries and violate root-query non-regression "
    "at the judge. "
    "When final_linear2 is also in allowed_layers, capture its full golden_gram:true covariance "
    "C0_head (3 forward units; total 11 <= 16 before judging) and submit an atomic two-layer patch "
    "via patches:[{layer:FFN, left:L1, right:R1}, {layer:'final_linear2', left:L2, right:R2}]: "
    "subtract the FFN layer's linearized score shift np.sum(stable * (right_ffn @ X_ffn[bad].T).T, "
    "axis=1) from desired before solving final_linear2 (left = np.ones((1, 1)), anchored clean rows "
    "with zero residual, lam around 1e-2 to 3e-2 of mean(diag(C0_head)), mu_rel around 2.0 to 3.0), "
    "keeping gold_rms_head <= 0.025 log-score units so both subqueries and root queries improve "
    "together without regressing Golden or root P-error. "
    "Publish factors and call apply_patch_and_judge."
)


def _digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _allowed_layers(approval, fit, checkpoint_sha256, adapter, *, allow_head_layer=False):
    report = _read(approval / "report.json")
    approved = _read(approval / "fit.json")
    checks = report.get("checks", {})
    if (report.get("status") != "passed" or not checks or not all(flag is True for flag in checks.values())
            or approved.get("manifest_sha256") != fit.manifest_sha256
            or approved.get("checkpoint_sha256") != checkpoint_sha256):
        raise ValueError("the Day 2 approval must use the same signed data and checkpoint")
    diagnoses = approved["diagnostics"]
    positive = diagnoses.get("positive_with_complete_controls", diagnoses.get("positive", {}))
    if positive.get("decision") != "GO" or diagnoses.get("negative", {}).get("decision") != "REJECT":
        raise ValueError("the Day 2 receipt does not authorize a static intervention")
    metadata = approved["patch"]
    layer = metadata["layer"]
    name = metadata.get("file", "wsp-head-patch.pt")
    targets = adapter.get_surgical_targets()
    if (layer not in targets or name not in ("wsp-head-patch.pt", "wsp-local-patch.pt")
            or approved["artifacts"]["wsp"] != _digest(approval / name)):
        raise ValueError("the approved intervention differs from its bound artifact")
    allowed = [layer]
    if allow_head_layer and "final_linear2" in targets and "final_linear2" not in allowed:
        allowed.append("final_linear2")
    return tuple(allowed)


def _route(runtime, database, timeout_ms):
    runtime = runtime.resolve(strict=True)
    preflight = _read(runtime / "native-preflight.json")
    config = SimpleNamespace(db=database, db_host=preflight["pg_host"], db_port=preflight["pg_port"],
                             db_user=preflight["pg_user"], db_user_pwd=None, timeout_ms=timeout_ms)
    return NativeJudgeRoute.from_runtime(config, runtime)


def _signed_inputs(args, *, verify_live=False):
    fit = load_fit_data(args.day1, checkpoint=args.checkpoint, operator_controls=True)
    cohorts = build_blind_cohorts(fit, mode="balanced") if getattr(args, "balanced", False) else build_blind_cohorts(fit)
    routes = {name: _route(args.sports_runtime, name, args.timeout_ms) for name in ("baseball", "hockey")}
    routes["imdb"] = _route(args.imdb_runtime, "imdb", args.timeout_ms)
    return fit, cohorts, native_auditor(args.day1, routes, verify_live=verify_live)


def _sandbox(adapter, fit, cohort, judge, allow, arm, *, two_rounds=False):
    budget = {"max_units": 45, "max_judge_attempts": 2} if two_rounds else {}
    return SurgerySandbox(adapter, support=cohort.examples, golden=fit.golden_examples,
                          support_truth=cohort.truth, golden_occurrences=fit.golden_occurrences,
                          support_metadata=cohort.metadata, support_structures=cohort.structures,
                          judge=judge, allowed_layers=allow, write_authorized=arm == "positive", **budget)


def _inventory(sandbox, cohort, *, balanced=False):
    result = {"support_rows": len(cohort.examples), "target_count": cohort.target_count,
            "fully_matched_targets": cohort.matched_target_count, "shared_clean_controls": cohort.shared_clean_count,
            "selection_sha256": cohort.selection_sha256, "inventory": sandbox.describe()}
    if balanced:
        result.update(group_counts=dict(cohort.group_counts), group_matched_counts=dict(cohort.group_matched_counts))
    return result


def prepare_day5(args):
    """Check both blinded support views and save their local inventories."""
    fit, cohorts, auditor = _signed_inputs(args)
    checkpoint_sha256 = _digest(args.checkpoint)
    adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
    allow_head = bool(getattr(args, "allow_head_layer", False))
    min_rel = float(getattr(args, "min_relative_improvement", 0.0))
    allow = _allowed_layers(args.approval, fit, checkpoint_sha256, adapter, allow_head_layer=allow_head)
    judge = JudgeSession(
        args.day1, args.checkpoint, adapter, auditor=auditor,
        batch_size=args.batch_size, min_relative_improvement=min_rel,
    )
    report = {"status": "prepared", "scope": "day5_local_preflight", "manifest_sha256": fit.manifest_sha256,
              "checkpoint_sha256": checkpoint_sha256, "live_native_verified": False, "sessions": {}}
    for arm, cohort in cohorts.items():
        sandbox = _sandbox(adapter, fit, cohort, judge, allow, arm, two_rounds=getattr(args, "two_rounds", False))
        report["sessions"][arm] = _inventory(sandbox, cohort, balanced=getattr(args, "balanced", False))
    report["official_checkpoint_unchanged"] = _digest(args.checkpoint) == checkpoint_sha256
    if not report["official_checkpoint_unchanged"]:
        raise ValueError("the official checkpoint changed during preflight")

    args.output.mkdir(mode=0o700, parents=True)
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def _model_digest(adapter):
    checksum = sha256()
    for name, tensor in sorted(adapter.model.state_dict().items()):
        checksum.update(name.encode() + b"\0")
        checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def _reuse_scored_positive(source, report, entry, mission, directory, trace, patch, golden_rows):
    """Carry forward a completed positive arm when only the refusal response needs a new trial."""
    source = Path(source).resolve(strict=True)
    old = _read(source)
    if (old.get("status") != "failed" or old.get("scope") != "day5_deepseek"
            or old.get("official_checkpoint_unchanged") is not True
            or any(old.get(k) != report[k] for k in ("model", "manifest_sha256", "checkpoint_sha256",
                                                      "protocol", "live_native_verified"))
            or old["sessions"]["negative"]["assessment"]["status"] != "failed"):
        raise ValueError("prior run must differ only in its incomplete refusal arm")
    arm = old["sessions"]["positive"]
    if (arm["controller_status"] != "committed" or not arm["clean_weights_restored"]
            or arm["assessment"]["status"] != "passed" or arm["selection"].get("judge_attempts") != 2
            or arm["mission_sha256"] != sha256(mission.encode()).hexdigest()
            or any(arm.get(k) != v for k, v in entry.items())):
        raise ValueError("prior positive arm does not match this protocol and signed cohort")
    root = source.parent
    def local(name):
        path = root / name
        if path.is_symlink() or path.resolve(strict=True).parent.parent != root or not path.is_file():
            raise ValueError("invalid prior arm path")
        return path
    original_trace, original_patch = local(arm["trace"]), local(arm["patch"])
    if _digest(original_trace) != arm["trace_sha256"] or _digest(original_patch) != arm["selection"]["patch_sha256"]:
        raise ValueError("prior arm digest mismatch")
    events = [json.loads(line) for line in original_trace.read_bytes().splitlines()]
    result = {k: v for k, v in events[-1].items() if k != "event"}
    # No prior positive arm may have reached a refusal-lookup state.
    if any(e.get("arguments") and e["arguments"].get("structure_ids") for e in events):
        raise ValueError("prior positive arm reached a changed refusal branch")
    if result["judge_attempts"] != 2 or result["selected_attempt"] != arm["selection"]["selected_attempt"]:
        raise ValueError("prior arm selection differs from its completed trace")
    for src, dest in ((original_trace, trace), (original_patch, patch)):
        shutil.copyfile(src, dest)
    for event in events:
        receipt = event.get("result", {})
        if receipt.get("status") == "incumbent":
            name = f"attempt-{receipt['attempt']}.zip"
            shutil.copyfile(local(str((original_trace.parent / name).relative_to(root))), directory / name)
    evaluated = assess_session("positive", result, trace, patch, expected_golden_rows=golden_rows)
    if evaluated != arm["assessment"]:
        raise ValueError("prior arm failed independent evidence verification")
    entry.update({k: arm[k] for k in ("selection", "controller_status", "clean_weights_restored", "trace_sha256")})
    entry.update(assessment=evaluated, trace=str(trace.relative_to(directory.parent)),
                 patch=str(patch.relative_to(directory.parent)), source_report=str(source),
                 source_report_sha256=_digest(source), additional_judge_calls=0)


def run_day5(args, client):
    fit, cohorts, auditor = _signed_inputs(args, verify_live=True)
    checkpoint_sha256 = _digest(args.checkpoint)
    order = list(cohorts)
    SystemRandom().shuffle(order)
    args.output.mkdir(mode=0o700, parents=True)
    report = {"status": "failed", "scope": "day5_deepseek", "model": client.model,
              "manifest_sha256": fit.manifest_sha256, "checkpoint_sha256": checkpoint_sha256,
              "live_native_verified": True, "sessions": {}}
    two_rounds = getattr(args, "two_rounds", False)
    if two_rounds or getattr(args, "balanced", False):
        report["protocol"] = {"balanced": args.balanced, "two_rounds": two_rounds,
                              "method_programs": getattr(args, "method_programs", False),
                              "max_calls": args.max_calls, "min_relative_improvement": args.min_relative_improvement,
                              "routes": {name: _digest(path / "replay-engine.json")
                                         for name, path in (("sports", args.sports_runtime), ("imdb", args.imdb_runtime))}}
    for ordinal, arm in enumerate(order, 1):
        cohort = cohorts[arm]
        adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
        allow_head = bool(getattr(args, "allow_head_layer", False))
        min_rel = float(getattr(args, "min_relative_improvement", 0.0))
        allow = _allowed_layers(args.approval, fit, checkpoint_sha256, adapter, allow_head_layer=allow_head)
        judge = JudgeSession(
            args.day1, args.checkpoint, adapter, auditor=auditor,
            batch_size=args.batch_size, min_relative_improvement=min_rel,
        )
        sandbox = _sandbox(adapter, fit, cohort, judge, allow, arm, two_rounds=two_rounds)
        entry = report["sessions"][arm] = _inventory(sandbox, cohort, balanced=getattr(args, "balanced", False))
        directory = args.output / f"session-{ordinal}"
        directory.mkdir(mode=0o700)
        trace, patch = directory / "trace.jsonl", directory / "candidate-patch.pt"
        before = _model_digest(adapter)
        mission = _BLIND_MISSION_V2 if (allow_head or min_rel > 0.0) else _BLIND_MISSION
        method_options = {}
        if getattr(args, "balanced", False):
            from wsp_card.runs.gate2_balanced_mission import BALANCED_MISSION_V2
            mission = BALANCED_MISSION_V2
        if getattr(args, "method_programs", False):
            from wsp_card.runs.gate2_balanced_mission import BALANCED_MISSION_V3, expand_balanced_program
            mission = BALANCED_MISSION_V3
            method_options["program_resolver"] = expand_balanced_program
        if two_rounds:
            mission += ("\nSubmit up to two complete static candidates relative to the original weights. "
                        "After the first judge receipt use its aggregate metrics to adjust the second candidate, "
                        "in a subsequent assistant turn. Keep 28 forward units for both judgments. "
                        "Compare independent subquery Q-error P99 and root P-error P99 jointly; "
                        "preserve the Golden safety checks. Stop after the second comparison.")
        if two_rounds:
            entry["mission_sha256"] = sha256(mission.encode()).hexdigest()
        if arm == "positive" and getattr(args, "reuse_positive", None):
            _reuse_scored_positive(args.reuse_positive, report, entry, mission, directory, trace, patch,
                                  len(fit.golden_examples))
            continue
        try:
            result = run_deepseek(sandbox, client, trace_path=trace, mission=mission,
                                  max_calls=args.max_calls, patch_path=patch, **method_options)
        finally:
            restored = sandbox.rollback()
        entry["clean_weights_restored"] = restored is True and _model_digest(adapter) == before
        entry["controller_status"] = result["status"]
        if two_rounds:
            entry["selection"] = {key: result[key] for key in (
                "selected_attempt", "judge_attempts", "judge_rounds", "stop_reason", "score", "patch_sha256", "budget"
            ) if key in result}
        if "provider_retries" in result:
            entry["provider_retries"] = result["provider_retries"]
        entry["assessment"] = assess_session(
            arm, result, trace, patch, expected_conflicts=cohort.expected_conflicts,
            expected_indices=signed_collision_indices(cohort) if arm == "negative" else None,
            expected_golden_rows=len(fit.golden_examples),
        )
        entry["trace"] = str(trace.relative_to(args.output))
        entry["trace_sha256"] = _digest(trace)
        if patch.is_file():
            entry["patch"] = str(patch.relative_to(args.output))
        if result["status"] == "provider_error":
            report["status"] = "provider_error"
            for key in ("http_status", "provider_error_code", "provider_error_phase"):
                if key in result:
                    entry[key] = result[key]
            break
    report["official_checkpoint_unchanged"] = _digest(args.checkpoint) == checkpoint_sha256
    if len(report["sessions"]) == len(cohorts) and report["official_checkpoint_unchanged"] and all(
            entry["assessment"]["status"] == "passed" and entry["clean_weights_restored"]
            for entry in report["sessions"].values()):
        report["status"] = "passed"
    with (args.output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-day5", action="store_true", help="verify the Day 5 local inputs")
    mode.add_argument("--run-deepseek", action="store_true", help="run the Day 5 blind DeepSeek sessions")
    mode.add_argument("--check-deepseek", action="store_true", help="verify DeepSeek tool calling with synthetic data")
    mode.add_argument("--save-deepseek-key", action="store_true", help="prompt for a key in the terminal")
    cli.add_argument("--deepseek-key-file", type=Path, help="owner-only file containing the DeepSeek API key")
    cli.add_argument("--day1", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--sports-runtime", type=Path)
    cli.add_argument("--imdb-runtime", type=Path)
    cli.add_argument("--approval", type=Path, help="Day 2 approval directory for the surgery layer")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--batch-size", type=int, default=96)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--timeout-ms", type=int, default=120_000)
    cli.add_argument("--max-calls", type=int)
    cli.add_argument("--balanced", action="store_true", help="use balanced blinded support cohorts")
    cli.add_argument("--two-rounds", action="store_true", help="allow two aggregate judge calls within 45 forward units")
    cli.add_argument("--method-programs", action="store_true", help="allow named, auditable numerical scripts for balanced two-round trials")
    cli.add_argument("--reuse-positive", type=Path, help="verify and carry a passed two-round positive arm when retrying its failed refusal control")
    cli.add_argument("--min-relative-improvement", type=float, default=0.0,
                     help="minimum relative P99 improvement required on validation subqueries")
    cli.add_argument("--allow-head-layer", action="store_true",
                     help="also authorize final_linear2 alongside the approved FFN layer for two-layer surgery")
    args = cli.parse_args()
    if args.method_programs and not (args.balanced and args.two_rounds):
        cli.error("--method-programs requires --balanced and --two-rounds")
    if args.reuse_positive and not (args.method_programs and args.run_deepseek):
        cli.error("--reuse-positive requires a live balanced numerical-programs trial")
    call_limit = 40 if args.two_rounds else 30
    if args.max_calls is None:
        args.max_calls = call_limit
    if args.save_deepseek_key:
        if not sys.stdin.isatty():
            cli.error("run key setup in an interactive terminal")
        path = args.deepseek_key_file or DEFAULT_KEY_FILE
        try:
            save_key(path, getpass("New DeepSeek API key: ").strip())
        except FileExistsError:
            cli.error("the key file already exists; choose a new path")
        except ValueError as error:
            cli.error(str(error))
        print(json.dumps({"status": "saved", "key_file": str(path.resolve())}))
        return
    if args.prepare_day5 or args.run_deepseek:
        required = ("day1", "checkpoint", "sports_runtime", "imdb_runtime", "approval", "output")
        missing = ["--" + name.replace("_", "-") for name in required if getattr(args, name) is None]
        if missing:
            cli.error("the following trial arguments are required: " + ", ".join(missing))
        if min(args.batch_size, args.threads, args.timeout_ms) < 1 or not 20 <= args.max_calls <= call_limit:
            cli.error(f"batch, thread and timeout values must be positive and tool limit must be from 20 to {call_limit}")
    if not args.prepare_day5:
        try:
            client = DeepSeekClient.from_settings(args.deepseek_key_file)
        except ValueError as error:
            cli.error(str(error))
    if args.check_deepseek:
        try:
            result = check_deepseek(client)
        except DeepSeekError as error:
            result = {"status": "unverified", "reason": str(error)}
            if error.http_status is not None:
                result["http_status"] = error.http_status
            if error.code is not None:
                result["provider_error_code"] = error.code
            if error.phase is not None:
                result["provider_error_phase"] = error.phase
        finally:
            client.close()
        print(json.dumps(result), flush=True)
        if result["status"] != "verified":
            raise SystemExit(1)
        return
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    os.umask(0o077)
    try:
        result = prepare_day5(args) if args.prepare_day5 else run_day5(args, client)
    except ValueError as error:
        cli.error(str(error))
    finally:
        if args.run_deepseek:
            client.close()
    print(json.dumps({"status": result["status"], "report": str(args.output / "report.json")}))
    if result["status"] not in {"prepared", "passed"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
