"""Paired development comparison: fit both support views before opening the aggregate judge."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from wsp_card.adapters import PRICEAdapter
from wsp_card.agent.analysis import run_script
from wsp_card.agent.judge_session import JudgeSession, native_auditor
from wsp_card.runs.dev_fdkv_surgery import (
    DEFAULT_FFN_LAYER as FFN,
    DEFAULT_HEAD_LAYER as HEAD,
    _file_sha256,
    capture_layer_state,
    golden_uncentered_covariance,
    load_lowrank_patch,
)
from wsp_card.runs.gate1_data import load_fit_data
from wsp_card.runs.gate2_3_run_doctor import _model_digest, _route
from wsp_card.runs.gate2_assessment import signed_collision_indices
from wsp_card.runs.gate2_balanced_mission import BALANCED_MISSION
from wsp_card.runs.gate2_cohorts import GROUP_IDS, build_blind_cohorts


@dataclass(frozen=True)
class LayerFit:
    lambda_ratio: float
    ridge_ratio: float
    rms_cap: float


FFN_FIT = LayerFit(.0001, 3., .06)
HEAD_FIT = LayerFit(.02, 2.5, .025)
DUAL_SOLVE = """lam = lambda_ratio * np.mean(np.diag(covariance))
PK = np.soft_project(covariance, keys, lam)
mu = ridge_ratio * np.sum(np.square(PK))
Y = np.linalg.solve(PK.T @ PK + mu * np.eye(keys.shape[1]), values.T)
R = np.soft_project(covariance, PK @ Y, lam).T
rms = np.sqrt(np.maximum(0, np.sum(R * (R @ covariance))))
publish('right', R * np.minimum(1., limit / np.maximum(1e-12, rms)))
publish('rms_before_cap', rms)
"""


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _fit_right(cov, x, bad, clean, desired, config, scale):
    keys = np.concatenate((x[bad].T, np.sqrt(5.) * x[clean].T), axis=1)
    values = np.concatenate((desired, np.zeros((desired.shape[0], len(clean)))), axis=1)
    limit = config.rms_cap * scale
    _, result = run_script(DUAL_SOLVE, {
        "covariance": cov, "keys": keys, "values": values, "limit": np.asarray(limit),
        "lambda_ratio": np.asarray(config.lambda_ratio), "ridge_ratio": np.asarray(config.ridge_ratio),
    })
    right = result["right"]
    rms = float(np.sqrt(max(0., (right * (right @ cov)).sum())))
    if not 0 < rms <= limit * (1. + 1e-8):
        raise ValueError("dual projection produced an invalid Golden RMS shift")
    return right, {**asdict(config), "lambda": config.lambda_ratio * float(cov.diagonal().mean()),
                   "golden_rms_before_cap": float(result["rms_before_cap"]),
                   "golden_rms": rms, "rms_limit": limit}


def _shifted_predictions(adapter, cohort, site, bad, shift, batch_size):
    examples = [cohort.examples[i] for i in bad]
    def shared_shift(values):
        return values + torch.as_tensor(shift, device=values.device, dtype=values.dtype)
    return np.concatenate([adapter.forward_with_hooks(examples[i:i + batch_size], (), {site: shared_shift})[0]
                           for i in range(0, len(examples), batch_size)])


def _support_groups(adapter, cohort, state, batch_size):
    true_z = np.log(np.maximum(1., cohort.truth))
    pred = state["_log_pred"]
    if not np.allclose(pred, np.log(np.maximum(1., cohort.baseline)), atol=3e-4, rtol=0):
        raise ValueError("live support predictions disagree with signed estimates")
    residual = pred - true_z
    j = cohort.metadata["num_joins"]
    clean = np.flatnonzero(np.abs(residual) < .3)
    signed_iii = signed_collision_indices(cohort)
    accepted, evidence = [], {}
    for group in GROUP_IDS:
        positive = group.startswith("over_est")
        deep = group.endswith("join4plus")
        rows = np.flatnonzero((residual > 2 if positive else residual < -2) & (j >= 4 if deep else j <= 3))
        info = evidence[group] = {"count": len(rows), "decision": "REJECT"}
        if not len(rows):
            info["reason"] = "EMPTY_CLUSTER"
            continue
        info["collision_index_III"] = signed_iii[group]
        if signed_iii[group] > .25:
            info["reason"] = "INPUT_FEATURE_BLINDSPOT"
            continue
        gaps = np.abs(true_z[rows, None] - true_z[None, clean])
        order = np.argsort(gaps, axis=1, kind="stable")[:, :2]
        matched = np.all(np.take_along_axis(gaps, order, axis=1) < .5, axis=1)
        bad = rows[matched]
        c0, c1 = clean[order[matched]].T
        info.update(matched=len(bad), coverage=len(bad) / len(rows))
        if info["coverage"] < .80:
            info["reason"] = "NO_CLEAN_CONTROLS"
            continue
        h = state[FFN]["output"].double().numpy()
        diff = np.concatenate((h[bad] - h[c0], h[bad] - h[c1]))
        s = np.linalg.svd(diff, compute_uv=False)
        energy = np.square(s)
        power = np.sum(np.square(diff), axis=1).mean()
        info["E5"] = float(energy[:5].sum() / energy.sum()) if power else 0.
        info["directional_coherence"] = float(np.square(diff.mean(axis=0)).sum() / power) if power else 0.
        if info["E5"] < .45 or info["directional_coherence"] < .15:
            info["reason"] = "NO_CONCENTRATED_DIRECTION"
            continue
        for site in ("s''", HEAD):
            out = state[site]["output"].double().numpy()
            shift = (.5 * (out[c0] + out[c1]) - out[bad]).mean(axis=0)
            patched = _shifted_predictions(adapter, cohort, site, bad, shift, batch_size)
            restoration = float(np.median(1. - np.abs(patched - true_z[bad]) / np.abs(residual[bad])))
            info.setdefault("shared_shift_restore", {})[site] = restoration
            if restoration >= .30:
                info.update(decision="GO", reason="CAUSAL_DIRECTION_CONFIRMED", site=site)
                accepted.append((bad, c0, c1))
                break
        else:
            info["reason"] = "DIFFUSE_CAUSAL_EFFECT"
    if not accepted:
        raise ValueError("no support groups pass the signed-error diagnosis")
    rows, c0, c1 = (np.concatenate(parts) for parts in zip(*accepted, strict=True))
    return rows, c0, c1, clean, evidence


def _probe(adapter, cohort, bad, u4, eps, batch_size):
    # Direction-major order agrees with the blind tool's single batched add intervention.
    offsets = np.repeat(np.concatenate((-u4.T, u4.T)) * eps, len(bad), axis=0)
    ids = np.tile(bad, 2 * u4.shape[1])
    values = []
    for start in range(0, len(ids), batch_size):
        def add_to_token(output, offset=offsets[start:start + batch_size]):
            output[:, 0] += torch.as_tensor(offset, device=output.device, dtype=output.dtype)
            return output
        _, cap = adapter.forward_with_hooks(
            [cohort.examples[i] for i in ids[start:start + batch_size]], (HEAD,), {FFN: add_to_token},
        )
        values.append(cap[HEAD]["output"][:, 0].double().cpu().numpy())
    minus, plus = np.split(np.concatenate(values).reshape(2 * u4.shape[1], len(bad)), 2)
    return minus.T, plus.T


def _fit_patch(adapter, cohort, grams, path, batch_size):
    state = capture_layer_state(adapter, cohort.examples, (FFN, HEAD, "s''"), batch_size=batch_size)
    bad, c0, c1, clean, groups = _support_groups(adapter, cohort, state, batch_size)
    h = state[FFN]["output"].double().numpy()
    x = state[FFN]["input"].double().numpy()
    diff = np.concatenate((h[bad] - h[c0], h[bad] - h[c1]))
    _, _, vt = np.linalg.svd(diff, full_matrices=False)
    u4 = vt[:4].T
    scale = float(np.sqrt(np.square(h[bad]).mean()))
    eps = .01 * scale
    minus, plus = _probe(adapter, cohort, bad, u4, eps, batch_size)
    center = state[HEAD]["output"][bad, 0].double().numpy()
    curv = np.abs(plus + minus - 2 * center[:, None]) / (np.abs(plus - minus) + 1e-6)
    slopes = np.where(curv <= .25, (plus - minus) / (2 * eps), 0.)
    desire = np.clip(1. + np.log1p(np.array(cohort.truth)[bad]) - center, -3.5, 3.5)
    coeff = (slopes * (desire / (np.square(slopes).sum(axis=1) + 1e-8))[:, None]).T
    right, ffn_info = _fit_right(grams[FFN], x, bad, clean, coeff, FFN_FIT, scale)
    remain = desire - np.sum(slopes * (right @ x[bad].T).T, axis=1)
    head_right, head_info = _fit_right(grams[HEAD], state[HEAD]["input"].double().numpy(), bad,
                                      clean, remain[None, :], HEAD_FIT, 1.)
    layers = {}
    for layer, left, rhs in ((FFN, u4, right), (HEAD, np.ones((1, 1)), head_right)):
        layers[layer] = {"left": torch.tensor(left).contiguous(), "right": torch.tensor(rhs).contiguous(),
                         "rank": left.shape[1]}
    with path.open("xb") as stream:
        torch.save({"schema": 2, "layers": layers}, stream)
    if not 0 < path.stat().st_size < 500_000:
        raise ValueError("paired development candidate exceeds the static patch budget")
    return {"groups": groups, "accepted_rows": len(bad), "clean_anchors": len(clean),
            "stable_direction_count": int((curv <= .25).sum()), "probe_directions": int(curv.size),
            "patch": {"file": path.name, "bytes": path.stat().st_size, "sha256": _file_sha256(path)},
            "layers": {FFN: ffn_info, HEAD: head_info}}


def _run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    initial = _file_sha256(args.checkpoint)
    adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
    weights = _model_digest(adapter)
    fit = load_fit_data(args.day1, checkpoint=args.checkpoint, operator_controls=True)
    scores, arms = {}, {}
    gram_counts, grams = {}, {}
    for layer in (FFN, HEAD):
        cov, count = golden_uncentered_covariance(adapter, fit.golden_examples, fit.golden_occurrences,
                                                  layer, batch_size=args.batch_size)
        grams[layer] = cov.cpu().numpy()
        gram_counts[layer] = count
    for mode in ("default", "balanced"):
        cohorts = build_blind_cohorts(fit, mode=mode)
        cohort = cohorts["positive"]
        arms[mode] = _fit_patch(adapter, cohort, grams, output / f"{mode}.pt", args.batch_size)
        arms[mode]["cohorts"] = {
            name: {"size": len(c.examples), "selection_sha256": c.selection_sha256,
                   "target_count": c.target_count, "fully_matched": c.matched_target_count,
                   "group_target_count": dict(c.group_counts), "group_matched_count": dict(c.group_matched_counts),
                   "collision_index_III": signed_collision_indices(c)}
            for name, c in cohorts.items()
        }
    report = {
        "scope": "development_paired_support_comparison", "manifest_sha256": fit.manifest_sha256,
        "checkpoint_sha256": initial, "frozen_test_accessed": False, "provider_called": False,
        "fit_method": "identical fixed first-candidate group diagnosis and two-layer FD-KV",
        "mission_sha256": sha256(BALANCED_MISSION.encode()).hexdigest(),
        "dual_solve": DUAL_SOLVE, "golden_covariance_rows": len(fit.golden_examples),
        "golden_weighted_occurrences": gram_counts, "fit": arms,
    }
    _write(output / "fixed-candidates.json", report)
    if args.fit_only:
        return
    del fit, grams
    routes = {db: _route(args.sports_runtime, db, args.timeout_ms) for db in ("hockey", "baseball")}
    routes["imdb"] = _route(args.imdb_runtime, "imdb", args.timeout_ms)
    auditor = native_auditor(args.day1, routes, verify_live=True)
    judge = JudgeSession(args.day1, args.checkpoint, adapter, auditor=auditor, batch_size=args.batch_size,
                         min_relative_improvement=.02)
    for mode in arms:
        patch = arms[mode]["patch"]
        artifact = output / patch["file"]
        if _file_sha256(artifact) != patch["sha256"]:
            raise ValueError("candidate differs from the fixed support-derived patch")
        try:
            for layer, delta in load_lowrank_patch(artifact).items():
                adapter.apply_delta(layer, delta)
            result = judge.evaluate(patch["bytes"])
        finally:
            adapter.rollback()
        if _model_digest(adapter) != weights:
            raise ValueError("clean checkpoint restoration failed")
        score = result.get("score")
        if not score:
            raise ValueError("development PostgreSQL verification did not produce both paired P99 measures")
        scores[mode] = {"judge_status": result["status"], "checks": result["checks"], **score,
                        "zero_golden_and_all_gates": result["status"] == "verified"
                        and score["golden_regressions"] == 0 and score["golden_count"] == 700}
        _write(output / f"{mode}-judge.json", scores[mode])
    if _file_sha256(args.checkpoint) != initial:
        raise ValueError("official checkpoint changed during the development comparison")
    for metric in ("subquery_q_p99", "root_p_p99", "root_q_p99"):
        if scores["default"]["baseline_" + metric] != scores["balanced"]["baseline_" + metric]:
            raise ValueError("the two development arms have different baselines")
    ratios = {k: scores["balanced"][k] / scores["default"][k] for k in ("subquery_q_p99", "root_p_p99", "root_q_p99")}
    report.update(status="measured", judge=scores, balanced_to_default=ratios, official_checkpoint_unchanged=True,
                  clean_weights_restored=True, both_primary_p99_lower=all(ratios[k] < 1. for k in ("subquery_q_p99", "root_p_p99")))
    _write(output / "report.json", report)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("day1", "checkpoint", "output", "sports-runtime", "imdb-runtime"):
        cli.add_argument("--" + name, type=Path, required=name not in ("sports-runtime", "imdb-runtime"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--batch-size", type=int, default=96)
    cli.add_argument("--timeout-ms", type=int, default=10000)
    cli.add_argument("--fit-only", action="store_true")
    args = cli.parse_args(argv)
    if not args.fit_only and (args.sports_runtime is None or args.imdb_runtime is None):
        cli.error("the paired judge requires both signed development PostgreSQL runtimes")
    _run(args)


if __name__ == "__main__":
    main()
