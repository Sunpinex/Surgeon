"""Screen one static PRICE FFN weight edit on held-apart support structures."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from cardest_doctor.framework.pg_audit import _atomic_json
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.honest_boundary import CleanPair, _layer_directions
from wsp_card.core.nullspace_ops import (
    ablation_delta, finite_difference_residual, kv_delta, soft_nullspace, uncentered_covariance,
)
from wsp_card.runs.gate1_data import load_fit_data


_LAYER = "filter_encoder.blocks.5.feed_forward.net.2"
_FOLD_PREFIX = "wsp-day2-screen-v1\0"
_SCALES = (1.0, 0.3, 0.1, 0.03, 0.01)
_ANCHOR_WEIGHTS = (0.1, 1.0, 10.0, 100.0, 1_000.0)
_SHADOW_MARGIN = 1.01


def _hash(value):
    return sha256(value.encode()).hexdigest()


def _fold(row):
    return int(_hash(_FOLD_PREFIX + row.record.join_subgraph_sig)[:16], 16) % 5


def _batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def _clean(row):
    return abs(math.log(max(1, row.baseline)) - row.record.true_log_card) < 0.3


def _severe_underestimate(row):
    return math.log(max(1, row.baseline)) - row.record.true_log_card < -2.0


def _rank(ids, purpose):
    return sorted(ids, key=lambda sid: (_hash(purpose + "\0" + sid), sid))


def _pairs(rows, positive):
    clean = [sid for sid, row in rows.items() if _clean(row)]
    pairs = []
    for sid in _rank(positive, "wsp-day2-edit-v1"):
        truth = rows[sid].record.true_log_card
        controls = [(abs(truth - rows[other].record.true_log_card), other) for other in clean]
        nearest = sorted((gap, other) for gap, other in controls if gap < 0.5)[:2]
        if len(nearest) == 2:
            pairs.extend(CleanPair(sid, other) for _, other in nearest)
    return pairs


@torch.no_grad()
def _capture(adapter, rows, batch_size):
    inputs, activations, predictions = [], [], []
    for part in _batches(rows, batch_size):
        logs, layers = adapter.forward_with_hooks([row.example for row in part], (_LAYER,))
        capture = layers[_LAYER]
        if capture["input"].ndim != 3 or not capture["valid_mask"][:, 0].all():
            raise ValueError("expected a valid virtual token and its native FFN input")
        inputs.append(capture["input"][:, 0])
        activations.append(capture["output"][:, 0])
        predictions.append(logs)
    expected = np.log(np.maximum(1., [row.baseline for row in rows]))
    if not np.allclose(np.concatenate(predictions), expected, atol=3e-4, rtol=0):
        raise ValueError("live FFN support predictions differ from signed Day 1 estimates")
    return torch.cat(inputs), torch.cat(activations)


@torch.no_grad()
def _golden_projection(adapter, data, batch_size):
    scatter, total = None, 0
    examples = list(zip(data.golden_examples, data.golden_occurrences, strict=True))
    for part in _batches(examples, batch_size):
        _, layers = adapter.forward_with_hooks([example for example, _ in part], (_LAYER,))
        layer = layers[_LAYER]
        keys = layer["input"]
        valid = layer["valid_mask"]
        occurrences = torch.as_tensor([count for _, count in part], dtype=torch.int64, device=keys.device)
        weights = occurrences[:, None].expand_as(valid)[valid]
        weighted = keys[valid].double() * weights.double().sqrt()[:, None]
        batch_scatter = uncentered_covariance(weighted.T) * len(weighted)
        scatter = batch_scatter if scatter is None else scatter.add_(batch_scatter)
        total += int(weights.sum())
    if total == 0 or scatter is None:
        raise ValueError("Golden contains no valid FFN token keys")
    covariance = scatter.div_(total)
    spectrum = torch.linalg.eigvalsh(covariance)
    mass = spectrum[spectrum > spectrum[-1] * len(spectrum) * torch.finfo(spectrum.dtype).eps]
    if not len(mass):
        raise ValueError("Golden FFN keys have no nonzero uncentered covariance")
    lam = float(torch.quantile(mass, 0.25))
    return soft_nullspace(covariance, lam), lam, total


def _prediction_tail(adapter, edit_rows):
    def tail(probes, source_indices):
        examples = [edit_rows[index].example for index in source_indices.tolist()]

        def replace(values):
            values[:, 0] = probes.to(values)
            return values

        scores, _ = adapter.forward_with_hooks(examples, (), {_LAYER: replace})
        return scores

    return tail


def _metrics(rows, cards, positive, negative):
    truth = np.asarray([row.truth for row in rows], dtype=np.float64)
    bounds = np.asarray([row.upper_bound for row in rows], dtype=np.float64)
    cards = np.asarray(cards, dtype=np.float64)
    invalid = ~np.isfinite(cards) | (cards < 0) | (cards > bounds)
    violations = int(np.count_nonzero(invalid))
    groups = {
        "all": np.ones(len(rows), dtype=bool),
        "positive": np.asarray([row.statement_id in positive for row in rows]),
        "non_positive": np.asarray([row.statement_id not in positive for row in rows]),
        "clean": np.asarray([_clean(row) for row in rows]),
        "negative": np.asarray([row.statement_id in negative for row in rows]),
        "severe_underestimate": np.asarray([_severe_underestimate(row) for row in rows]),
    }
    summary = {"n": len(rows), "numeric_violations": violations}
    for label, selected in groups.items():
        if not selected.any():
            continue
        result = {"n": int(selected.sum())}
        if not (invalid & selected).any():
            ratio = np.maximum(1., cards[selected]) / np.maximum(1., truth[selected])
            q = np.maximum(ratio, 1. / ratio)
            result.update(p50=float(np.percentile(q, 50)), p90=float(np.percentile(q, 90)),
                          p95=float(np.percentile(q, 95)),
                          p99=float(np.percentile(q, 99)), max=float(q.max()))
            if label == "clean":
                original = np.asarray([row.baseline for row in rows], dtype=np.float64)[selected]
                base_error = np.abs(np.log(np.maximum(1., original)) - np.log(np.maximum(1., truth[selected])))
                result["abs_log_error_increase_over_0_3"] = int(np.count_nonzero(np.log(q) - base_error > 0.3))
        summary[label] = result
    return summary


@torch.no_grad()
def _preview(adapter, rows, left, right, batch_size):
    initial = adapter.get_surgical_targets()[_LAYER].weight.detach().clone()
    try:
        adapter.apply_delta(_LAYER, left.double() @ right.double())
        cards = np.concatenate([adapter.predict_cardinalities([row.example for row in part])
                                for part in _batches(rows, batch_size)])
    finally:
        adapter.rollback()
    if not torch.equal(adapter.get_surgical_targets()[_LAYER].weight, initial):
        raise RuntimeError("the FFN preview failed to restore its clean weight")
    return cards


def _tail_checks(current, baseline):
    if current["numeric_violations"]:
        return {"numeric_bounds": False}
    checks = {"numeric_bounds": True,
              "positive_p99_improves": current["positive"]["p99"] < baseline["positive"]["p99"]}
    for group in ("all", "non_positive", "negative"):
        if group in baseline:
            checks[f"{group}_p99_within_one_percent"] = current[group]["p99"] <= _SHADOW_MARGIN * baseline[group]["p99"]
    if "clean" in baseline:
        checks["clean_p99_within_one_percent"] = current["clean"]["p99"] <= _SHADOW_MARGIN * baseline["clean"]["p99"]
    if "severe_underestimate" in baseline:
        checks["severe_underestimate_p95_does_not_increase"] = (
            current["severe_underestimate"]["p95"] <= baseline["severe_underestimate"]["p95"]
        )
    return checks


def _save(path, left, right):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w+b", delete=False) as output:
            temporary = Path(output.name)
            torch.save({"layer": _LAYER, "left": left.cpu(), "right": right.cpu()}, output)
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size >= 500_000:
            raise ValueError("low-rank factor payload exceeded 500 KB")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest(),
            "rank": left.shape[1], "static_inference": True}


@torch.no_grad()
def run(day1, checkpoint, output, *, device="cpu", batch_size=96, max_edits=32):
    data = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    if _LAYER not in adapter.get_surgical_targets():
        raise ValueError("the pinned model does not expose the nominated FFN layer")
    rows = {sid: row for sid, row in data.support.items() if row.table_count > 1}
    positive = set(data.controls.positive)
    negative = {sid for pair in data.controls.negative for sid in (pair.left_id, pair.right_id)}
    fit = {sid: row for sid, row in rows.items() if _fold(row)}
    held = {sid: row for sid, row in rows.items() if not _fold(row)}
    report = {"schema": 1, "scope": "engineering support-only screen", "layer": _LAYER,
              "manifest_sha256": data.manifest_sha256, "device": str(adapter.device),
              "split": {"group": "join_subgraph_sig", "heldout": "SHA-256 prefix modulo 5 is zero",
                        "hash_prefix": _FOLD_PREFIX[:-1], "hash_prefix_separator": "NUL",
                        "hash_hex_digits": 16, "fit_rows": len(fit), "held_rows": len(held),
                        "fit_positive": len(positive & fit.keys()), "held_positive": len(positive & held.keys()),
                        "fit_clean": sum(map(_clean, fit.values())), "held_clean": sum(map(_clean, held.values()))},
              "engineering_tolerances": {"protected_p99_relative_limit": _SHADOW_MARGIN,
                                         "severe_underestimate_p95_relative_limit": 1.0},
              "status": "rejected"}
    if not (positive & fit.keys() and positive & held.keys()):
        return {**report, "reason": "missing_split_positive_controls"}
    pairs = _pairs(fit, positive & fit.keys())
    paired_pos = list(dict.fromkeys(pair.bad_uid for pair in pairs))
    report["paired_fit_positives"] = len(paired_pos)
    if len(paired_pos) < 2:
        return {**report, "reason": "insufficient_independent_fit_controls"}

    edit_ids = paired_pos[:max_edits]
    shadow = list(dict.fromkeys([pair.clean_uid for pair in pairs if pair.bad_uid in edit_ids]
                                + _rank(negative & fit.keys(), "wsp-day2-negative-v1")[:32]
                                + _rank((sid for sid, row in fit.items() if _clean(row)), "wsp-day2-clean-v1")[:96]
                                + _rank((sid for sid, row in fit.items() if _severe_underestimate(row)),
                                        "wsp-day2-underestimate-v1")[:64]))
    capture_ids = list(dict.fromkeys([*edit_ids, *shadow, *(pair.bad_uid for pair in pairs),
                                     *(pair.clean_uid for pair in pairs)]))
    inputs, activations = _capture(adapter, [fit[sid] for sid in capture_ids], batch_size)
    positions = {sid: i for i, sid in enumerate(capture_ids)}
    evidence, modes = _layer_directions(dict(zip(capture_ids, activations, strict=True)), pairs)
    report["fit_pair_svd"] = evidence
    if modes is None or evidence["E5"] < 0.45:
        return {**report, "reason": "fit_directions_not_concentrated"}
    basis = torch.as_tensor(modes[:, :4], dtype=torch.float64, device=adapter.device)
    edit_rows = [fit[sid] for sid in edit_ids]
    desired = torch.as_tensor([row.record.true_log_card - math.log(max(1, row.baseline)) for row in edit_rows],
                              dtype=torch.float64, device=adapter.device)
    fd = finite_difference_residual(activations[[positions[sid] for sid in edit_ids]], basis, desired,
                                    _prediction_tail(adapter, edit_rows))
    valid = fd.valid_samples
    report["finite_difference"] = {"queries": len(edit_ids), "valid_queries": int(valid.sum()),
                                    "curvature_retained_directions": int(fd.valid_directions.sum()),
                                    "directions_per_query": basis.shape[1], "step": fd.step_size}
    if int(valid.sum()) < 2:
        return {**report, "reason": "insufficient_finite_difference_directions"}

    keys = inputs[[positions[sid] for sid in edit_ids]][valid].double().T
    protected = inputs[[positions[sid] for sid in shadow]].double().T
    residuals = torch.cat((fd.residual[:, valid], keys.new_zeros((basis.shape[0], protected.shape[1]))), dim=1)
    projection, lam, tokens = _golden_projection(adapter, data, batch_size)
    report["patch_fit"] = {"lambda": lam, "golden_valid_token_occurrences": tokens, "anchor_keys": len(shadow),
                           "rank_limit": basis.shape[1], "training_scale_grid": _SCALES,
                           "training_anchor_weight_grid": _ANCHOR_WEIGHTS}

    calibration_ids = list(dict.fromkeys([*_rank(positive & fit.keys(), "wsp-day2-calibration-v1"), *shadow]))
    calibration = [fit[sid] for sid in calibration_ids]
    baseline = _metrics(calibration, [row.baseline for row in calibration], positive, negative)
    designs = []
    for weight in _ANCHOR_WEIGHTS:
        training_keys = torch.cat((keys, protected * math.sqrt(weight)), dim=1)
        projected = projection @ training_keys
        ridge = max(1e-10, float(projected.square().sum() / training_keys.shape[1]) * 0.01)
        coordinates = basis.mT @ kv_delta(training_keys, residuals, projection, ridge)
        designs.append(({"method": "kv", "anchor_weight": weight, "mu": ridge}, coordinates))
    weight = adapter.get_surgical_targets()[_LAYER].weight
    designs.append(({"method": "ablation"}, basis.mT @ ablation_delta(weight, basis, projection, 1.0)))

    trials, eligible = [], []
    for design, coordinates in designs:
        for scale in _SCALES:
            right = coordinates * scale
            candidate = _preview(adapter, calibration, basis, right, batch_size)
            metrics = _metrics(calibration, candidate, positive, negative)
            checks = _tail_checks(metrics, baseline)
            settings = {**design, "scale": scale}
            trials.append({**settings, "candidate": metrics, "checks": checks})
            if all(checks.values()):
                eligible.append((metrics["positive"]["p99"], settings, right))
    report["calibration"] = {"baseline": baseline, "trials": trials}
    report["preview_rollback_verified"] = True
    if not eligible:
        held_rows = list(held.values())
        report["heldout"] = {"baseline": _metrics(held_rows, [row.baseline for row in held_rows], positive, negative),
                             "candidate": None}
        return {**report, "reason": "no_fit_qualified_scale"}

    _, settings, right = min(eligible, key=lambda trial: trial[0])
    all_rows = list(rows.values())
    cards = _preview(adapter, all_rows, basis, right, batch_size)
    selected = np.asarray([row.statement_id in held for row in all_rows])
    held_rows = [row for row, usable in zip(all_rows, selected, strict=True) if usable]
    held_baseline = _metrics(held_rows, [row.baseline for row in held_rows], positive, negative)
    held_metrics = _metrics(held_rows, cards[selected], positive, negative)
    report["heldout"] = {"baseline": held_baseline, "candidate": held_metrics}
    report["full_support"] = _metrics(all_rows, cards, positive, negative)
    report["patch_fit"].update(settings)
    checks = _tail_checks(held_metrics, held_baseline)
    checks["full_support_numeric_bounds"] = report["full_support"]["numeric_violations"] == 0
    report["heldout_checks"] = checks
    if not all(checks.values()):
        return {**report, "reason": "heldout_transfer_or_numeric_gate_failed"}
    report["candidate"] = _save(output / "candidate.pt", basis, right)
    return {**report, "status": "candidate_saved"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-edits", type=int, default=32)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1 or not 2 <= args.max_edits <= 32:
        parser.error("expected positive batch and thread counts and 2–32 probes")
    os.umask(0o077)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    started = perf_counter()
    report = run(args.day1, args.checkpoint, args.output, device=args.device,
                 batch_size=args.batch_size, max_edits=args.max_edits)
    report["wall_seconds"] = perf_counter() - started
    _atomic_json(args.output / "report.json", report)
    print(json.dumps({"status": report["status"], "reason": report.get("reason"),
                      "checks": report.get("heldout_checks"), "receipt": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
