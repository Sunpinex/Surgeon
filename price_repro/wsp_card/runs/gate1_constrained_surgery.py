"""Fit a static FFN edit with constraints on predicted native PRICE scores."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cardest_doctor.framework.pg_audit import _atomic_json
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.honest_boundary import _layer_directions
from wsp_card.core.nullspace_ops import finite_difference_residual
from wsp_card.core.prediction_constraints import solve_fast_prediction_constraints, solve_prediction_constraints
from wsp_card.runs.gate1_data import load_fit_data
from wsp_card.runs.gate1_local_surgery import (
    _LAYER, _batches, _clean, _golden_projection, _metrics, _pairs, _preview, _rank, _save,
    _severe_underestimate, _tail_checks,
)


_HEAD = "final_linear2"
_FOLD_PREFIX = "wsp-day2-constrained-v1\0"
_HELD_FOLD = 3
_RIDGES = (0.003, 0.01, 0.03, 0.1)
_SCALES = (1.0, 0.5, 0.25, 0.125)
_CLEAN_RATIO = 1.005


def _fold(row):
    signature = _FOLD_PREFIX + row.record.join_subgraph_sig
    return int(sha256(signature.encode()).hexdigest()[:16], 16) % 5


def _capture(adapter, rows, batch_size):
    keys, activations, native_scores = [], [], []
    for part in _batches(rows, batch_size):
        _, captures = adapter.forward_with_hooks([row.example for row in part], (_LAYER, _HEAD))
        layer = captures[_LAYER]
        if layer["input"].ndim != 3 or not layer["valid_mask"][:, 0].all():
            raise ValueError("the nominated FFN must expose a valid virtual-token input")
        keys.append(layer["input"][:, 0])
        activations.append(layer["output"][:, 0])
        native_scores.append(captures[_HEAD]["output"][:, 0])
    scores = torch.cat(native_scores).double()
    baseline = scores.new_tensor([1.0 + math.log1p(row.baseline) for row in rows])
    if not torch.allclose(scores, baseline, atol=3e-4, rtol=0):
        raise ValueError("native support scores differ from the signed checkpoint evidence")
    return torch.cat(keys), torch.cat(activations), scores


def _native_tail(adapter, rows, batch_size):
    def tail(probes, source_indices):
        scores = []
        offset = 0
        for indices in _batches(source_indices.tolist(), batch_size):
            replacement = probes[offset:offset + len(indices)]

            def replace(values):
                values[:, 0] = replacement.to(values)
                return values

            _, captures = adapter.forward_with_hooks([rows[i].example for i in indices], (_HEAD,), {_LAYER: replace})
            scores.append(captures[_HEAD]["output"][:, 0])
            offset += len(indices)
        return torch.cat(scores)

    return tail


def _log_q_interval(score, true_log, upper_bound, ratio):
    """Return native-score limits for a row's baseline Q-error times ratio."""
    log_card = torch.expm1(score - 1.0).clamp_min(1.0).log()
    error_cap = (log_card - true_log).abs() + math.log(ratio)
    lower_log = true_log - error_cap
    upper_log = true_log + error_cap
    zeros = torch.zeros_like(score)
    lower = torch.where(lower_log > 0.0, 1.0 + torch.logaddexp(zeros, lower_log), 1.0)
    upper = torch.minimum(upper_bound, 1.0 + torch.logaddexp(zeros, upper_log))
    return lower, upper


def _guard_intervals(rows, score, negatives):
    truth_log = score.new_tensor([row.record.true_log_card for row in rows])
    whole_score = score.new_tensor([1.0 + math.log1p(row.upper_bound) for row in rows])
    if ((score < 1.0 - 1e-8) | (score > whole_score + 1e-8)).any():
        raise ValueError("an unedited native prediction is outside its certified numeric interval")
    low, high = _log_q_interval(score, truth_log, whole_score, 1.0)
    mild_low, mild_high = _log_q_interval(score, truth_log, whole_score, _CLEAN_RATIO)
    normal = torch.tensor([_clean(row) for row in rows], dtype=torch.bool, device=score.device)
    collision = torch.tensor([row.statement_id in negatives for row in rows], dtype=torch.bool, device=score.device)
    low, high = torch.where(normal, mild_low, low), torch.where(normal, mild_high, high)
    low, high = torch.where(collision, score, low), torch.where(collision, score, high)
    if ((low - score > 1e-8) | (score - high > 1e-8)).any():
        raise ValueError("the unedited native prediction must satisfy the engineering guard")
    zeros = torch.zeros_like(score)
    return torch.minimum(low - score, zeros), torch.maximum(high - score, zeros)


def _linearize(adapter, rows, keys, activations, scores, basis, projection, batch_size):
    # The rank-by-input coefficients C encode Delta = basis @ C @ P.
    # The local native-score change is g(row) @ C @ (P @ key(row)).
    probes = finite_difference_residual(activations, basis, torch.zeros_like(scores),
                                         _native_tail(adapter, rows, batch_size))
    projected = keys.double() @ projection
    slopes = probes.slopes.masked_fill(~probes.valid_directions, 0.0)
    features = (slopes[:, :, None] * projected[:, None, :]).flatten(1)
    return features, projected, probes


def _conservative_curvature_guards(projected, valid_directions, step):
    rows, directions = torch.where(~valid_directions)
    width = projected.shape[1]
    guards = projected.new_zeros((len(rows), valid_directions.shape[1], width))
    guards[torch.arange(len(rows), device=rows.device), directions] = projected[rows]
    bound = projected.new_full((len(rows),), 0.25 * step)
    return guards.reshape(len(rows), valid_directions.shape[1] * width), bound


def _select_support(fit, positives, negatives):
    paired = _pairs(fit, positives & fit.keys())
    clean = [sid for sid, row in fit.items() if _clean(row) and sid not in negatives]
    severe = [sid for sid, row in fit.items() if _severe_underestimate(row) and sid not in negatives]
    edit_ids = list(dict.fromkeys(pair.bad_uid for pair in paired))
    def clean_priority(sid):
        row = fit[sid]
        return -abs(math.log(max(1.0, row.baseline)) - row.record.true_log_card), sid

    clean_by_structure = defaultdict(list)
    for sid in clean:
        clean_by_structure[fit[sid].record.join_subgraph_sig].append(sid)
    representation = [min(group, key=clean_priority) for group in clean_by_structure.values()]
    clean_tail = sorted(clean, key=clean_priority)[:160]
    guard_ids = list(dict.fromkeys([*_rank(negatives & fit.keys(), "wsp-constrained-negative"),
                                   *_rank(severe, "wsp-constrained-severe"),
                                   *representation, *clean_tail, *_rank(clean, "wsp-constrained-clean")[:256]]))
    return paired, edit_ids, guard_ids


def _trial_summary(result):
    return {name: getattr(result, name) for name in ("feasible", "converged", "iterations",
                                                     "guard_max_violation", "fallback_scale", "active_guards",
                                                     "repaired_zero_faces",
                                                     "objective", "unconstrained_objective", "zero_objective")}


def _unedited_cards(adapter, rows, batch_size):
    cards = np.concatenate([adapter.predict_cardinalities([row.example for row in part])
                            for part in _batches(rows, batch_size)])
    pinned_logs = np.log1p([row.baseline for row in rows])
    if (cards < 0.0).any() or not np.allclose(np.log1p(cards), pinned_logs, atol=3e-4, rtol=0.0):
        raise ValueError("native forward does not match the signed unedited evidence")
    return cards


def _protected_fold_cases(rows, cards, select, quantile):
    groups = defaultdict(list)
    truth = np.maximum(1.0, [row.truth for row in rows])
    for index, row in enumerate(rows):
        if select(row):
            groups[_fold(row)].append(index)
    contents = {}
    for fold, members in sorted(groups.items()):
        q = np.maximum(1.0, cards[members]) / truth[members]
        contents[fold] = (members, truth[members], float(np.percentile(np.maximum(q, 1.0 / q), quantile)))
    return contents


def _protected_fold_tail_checks(cards, fold_cases, quantile, limit):
    protected = {}
    for fold, (members, truth, baseline) in fold_cases.items():
        ratio = np.maximum(1.0, cards[members]) / truth
        value = float(np.percentile(np.maximum(ratio, 1.0 / ratio), quantile))
        protected[str(fold)] = {"n": len(members), f"unedited_p{quantile}": baseline,
                                f"candidate_p{quantile}": value, "passed": value <= limit * baseline}
    return protected


@torch.no_grad()
def run(day1, checkpoint, output, *, device="cpu", batch_size=96, solver="fast"):
    data = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    rows = {sid: row for sid, row in data.support.items() if row.table_count > 1}
    positives = set(data.controls.positive)
    negatives = {sid for pair in data.controls.negative for sid in (pair.left_id, pair.right_id)}
    fit = {sid: row for sid, row in rows.items() if _fold(row) != _HELD_FOLD}
    held = {sid: row for sid, row in rows.items() if _fold(row) == _HELD_FOLD}
    fit_positive, held_positive = positives & fit.keys(), positives & held.keys()
    report = {"schema": 1, "scope": "support-only native prediction constraint screen", "layer": _LAYER,
              "manifest_sha256": data.manifest_sha256, "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "device": str(adapter.device), "solver": solver, "status": "rejected",
              "split": {"group": "join_subgraph_sig", "hash_prefix": _FOLD_PREFIX[:-1],
                        "separator": "NUL", "fold_rule": "first 16 SHA-256 hex digits modulo 5",
                        "heldout_fold": _HELD_FOLD,
                        "fit_rows": len(fit), "held_rows": len(held), "fit_positive": len(fit_positive),
                        "held_positive": len(held_positive),
                        "fit_clean": sum(map(_clean, fit.values())), "held_clean": sum(map(_clean, held.values())),
                        "fit_severe_underestimate": sum(map(_severe_underestimate, fit.values())),
                        "held_severe_underestimate": sum(map(_severe_underestimate, held.values()))}}
    if not fit_positive or not held_positive:
        return {**report, "reason": "missing_split_positive_controls"}
    pairs, edit_ids, guard_ids = _select_support(fit, positives, negatives)
    if len(edit_ids) < 2 or not guard_ids:
        return {**report, "reason": "insufficient_fit_controls"}
    probe_ids = list(dict.fromkeys([*edit_ids, *guard_ids]))
    capture_ids = list(dict.fromkeys([*probe_ids, *(pair.clean_uid for pair in pairs)]))
    captured = [fit[sid] for sid in capture_ids]
    keys, activations, scores = _capture(adapter, captured, batch_size)
    evidence, modes = _layer_directions(dict(zip(capture_ids, activations, strict=True)), pairs)
    report["fit_pair_svd"] = evidence
    if modes is None or evidence["E5"] < 0.45:
        return {**report, "reason": "fit_directions_not_concentrated"}
    basis = torch.as_tensor(modes[:, :4], device=adapter.device, dtype=torch.float64)
    left = basis.cpu()
    projection, lam, tokens = _golden_projection(adapter, data, batch_size)
    count = len(probe_ids)
    probes = captured[:count]
    features, projected, fd = _linearize(adapter, probes, keys[:count], activations[:count],
                                         scores[:count], basis, projection, batch_size)
    position = {sid: i for i, sid in enumerate(probe_ids)}
    edit = [position[sid] for sid in edit_ids if fd.valid_samples[position[sid]]]
    guard = [position[sid] for sid in guard_ids]
    report["patch_fit"] = {"rank_limit": basis.shape[1], "lambda": lam, "golden_valid_token_occurrences": tokens,
                           "guard_queries": len(guard), "edit_queries": len(edit),
                           "curvature_usable_directions": int(fd.valid_directions.sum()), "probed_queries": count,
                           "per_clean_query_q_ratio": _CLEAN_RATIO}
    if len(edit) < 2:
        return {**report, "reason": "insufficient_valid_finite_difference_targets"}
    guard_rows = [probes[i] for i in guard]
    lower, upper = _guard_intervals(guard_rows, scores[guard], negatives)
    extra, bound = _conservative_curvature_guards(projected, fd.valid_directions, fd.step_size)
    guard_matrix = torch.cat((features[guard], extra))
    lower, upper = torch.cat((lower, -bound)), torch.cat((upper, bound))
    report["patch_fit"]["extra_curvature_guards"] = len(bound)

    direct = scores.new_tensor([1.0 + math.log1p(probes[i].truth) for i in edit]) - scores[edit]
    # A small positive objective on fit-side severe underestimates compensates
    # for approximation error while their hard interval still forbids worsening.
    improve = [i for i in guard if _severe_underestimate(probes[i]) and probes[i].statement_id not in negatives
               and fd.valid_samples[i]]
    gain = scores.new_tensor([1.0 + math.log1p(probes[i].truth) for i in improve]) - scores[improve]
    weight = math.sqrt(0.1)
    objective = torch.cat((features[edit], weight * features[improve]))
    desired = torch.cat((direct, weight * gain.clamp(0.0, 0.3)))
    units = float(features[edit].square().sum(dim=1).mean().sqrt())
    if not math.isfinite(units) or units <= 0:
        return {**report, "reason": "zero_projected_sensitivity"}
    if solver == "fast":
        slopes = fd.slopes.masked_fill(~fd.valid_directions, 0.0)
        uncertain_rows, uncertain_dirs = torch.where(~fd.valid_directions)
        objective_dirs = torch.cat((slopes[edit], weight * slopes[improve]))
        guard_dirs = torch.cat((slopes[guard], torch.nn.functional.one_hot(uncertain_dirs, basis.shape[1]).double()))
        objective_keys = projected[edit + improve] / units
        guard_keys = projected[guard + uncertain_rows.tolist()] / units
    else:
        objective, guard_matrix = objective / units, guard_matrix / units
    calibration = list(fit.values())
    calibration_cards = _unedited_cards(adapter, calibration, batch_size)
    baseline = _metrics(calibration, calibration_cards, positives, negatives)
    if baseline["numeric_violations"]:
        return {**report, "reason": "unedited_fit_numeric_bound_violation"}
    clean_fold_cases = _protected_fold_cases(calibration, calibration_cards, _clean, 99)
    severe_fold_cases = _protected_fold_cases(calibration, calibration_cards, _severe_underestimate, 95)
    trials, eligible = [], []
    for ridge in _RIDGES:
        if solver == "fast":
            result = solve_fast_prediction_constraints(objective_keys, objective_dirs, desired,
                                                       guard_keys, guard_dirs, lower, upper, ridge=ridge)
        else:
            result = solve_prediction_constraints(objective, desired, guard_matrix, lower, upper, ridge=ridge)
        evidence = _trial_summary(result)
        useful = result.feasible and result.objective < result.zero_objective and result.fallback_scale > 0
        if not useful:
            trials.append({"ridge": ridge, "solver": evidence, "checks": {"nonzero_guarded_improvement": False}})
            continue
        coordinates = (result.coefficients.reshape(basis.shape[1], keys.shape[1]) @ projection / units).cpu()
        for scale in _SCALES:
            right = coordinates * scale
            cards = _preview(adapter, calibration, left, right, batch_size)
            metrics = _metrics(calibration, cards, positives, negatives)
            checks = _tail_checks(metrics, baseline)
            clean_folds = (_protected_fold_tail_checks(cards, clean_fold_cases, 99, 1.01)
                           if checks["numeric_bounds"] else {})
            severe_folds = (_protected_fold_tail_checks(cards, severe_fold_cases, 95, 1.0)
                            if checks["numeric_bounds"] else {})
            checks["per_structure_fold_clean_p99_within_one_percent"] = bool(clean_folds) and all(
                value["passed"] for value in clean_folds.values()
            )
            checks["per_structure_fold_severe_underestimate_p95_does_not_increase"] = bool(severe_folds) and all(
                value["passed"] for value in severe_folds.values()
            )
            settings = {"ridge": ridge, "scale": scale, "solver": evidence,
                        "delta_frobenius_norm": float(torch.linalg.vector_norm(right))}
            trials.append({**settings, "candidate": metrics, "checks": checks,
                           "clean_folds": clean_folds, "severe_underestimate_folds": severe_folds})
            if all(checks.values()):
                eligible.append((metrics["positive"]["p99"], settings, right))
    report["calibration"] = {"baseline": baseline, "trials": trials}
    report["preview_rollback_verified"] = True
    if not eligible:
        return {**report, "reason": "no_fit_qualified_solution"}

    best_fit_p99 = min(trial[0] for trial in eligible)
    # Preserve half the best observed log-P99 gain, then prefer the smallest edit.
    fit_p99 = baseline["positive"]["p99"]
    retained_gain_target = math.sqrt(best_fit_p99 * fit_p99)
    _, settings, right = min((trial for trial in eligible if trial[0] <= retained_gain_target),
                             key=lambda trial: (trial[1]["delta_frobenius_norm"], trial[0]))
    report["calibration"]["selection"] = {"rule": "smallest edit with at least half the best fit log-P99 gain",
                                         "best_fit_p99": best_fit_p99, "p99_limit": retained_gain_target}
    report["patch_fit"].update(settings)
    all_rows = list(rows.values())
    all_cards = _preview(adapter, all_rows, left, right, batch_size)
    native_baseline = _unedited_cards(adapter, all_rows, batch_size)
    selected = np.asarray([row.statement_id in held for row in all_rows])
    held_rows = [row for row, use in zip(all_rows, selected, strict=True) if use]
    held_baseline = _metrics(held_rows, native_baseline[selected], positives, negatives)
    if held_baseline["numeric_violations"]:
        return {**report, "reason": "unedited_heldout_numeric_bound_violation"}
    held_metrics = _metrics(held_rows, all_cards[selected], positives, negatives)
    report["heldout"] = {"baseline": held_baseline, "candidate": held_metrics}
    report["full_support"] = _metrics(all_rows, all_cards, positives, negatives)
    checks = _tail_checks(held_metrics, held_baseline)
    checks["full_support_numeric_bounds"] = report["full_support"]["numeric_violations"] == 0
    report["heldout_checks"] = checks
    if not all(checks.values()):
        return {**report, "reason": "heldout_transfer_or_numeric_gate_failed"}
    report["candidate"] = _save(output / "candidate.pt", left, right)
    return {**report, "status": "candidate_saved"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--solver", choices=("fast", "iterative"), default="fast")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch and thread counts must be positive")
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    started = perf_counter()
    report = run(args.day1, args.checkpoint, args.output, device=args.device,
                 batch_size=args.batch_size, solver=args.solver)
    report["wall_seconds"] = perf_counter() - started
    _atomic_json(args.output / "report.json", report)
    print(json.dumps({"status": report["status"], "reason": report.get("reason"),
                      "checks": report.get("heldout_checks"), "receipt": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
