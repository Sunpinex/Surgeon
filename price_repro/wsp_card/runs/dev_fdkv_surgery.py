"""Zero-backprop finite-difference KV surgery and development-only verification.

Implements:
1. Two-sided finite-difference residual recovery with curvature filtering (rho <= 0.25)
   and uncentered Golden soft-nullspace KV injection on intermediate FFN layers.
2. Analytic residual soft-nullspace KV injection on the final fusion linear layer.
3. Sequential two-layer static surgery (intermediate FFN FD-KV -> recompute activations
   and residuals -> final fusion layer KV), saved as a compact (< 500 KB) low-rank
   static patch with zero extra inference latency.
4. Strictly leak-free 5-fold join-structure-isolated cross-validation on support,
   upgraded honest-boundary diagnostics, and live PG 13.1 EXPLAIN judging strictly on
   development roles (val_judge + golden; never accesses frozen_test).
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
import math
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from cardest_doctor.framework.pg_audit import _atomic_json
from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.adapters.price_adapter import PRICEAdapter, aligned_price_features
from wsp_card.agent.judge_session import native_judge_clients
from wsp_card.core.honest_boundary import CleanPair, _SupportEvidence, _diagnose, diagnose_cluster, diagnose_clusters
from wsp_card.core.nullspace_ops import (
    finite_difference_residual,
    kv_delta,
    soft_nullspace,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import (
    SupportRow,
    _evidence,
    _manifest,
    _role_db,
    _roots,
    _stats,
    load_fit_data,
)
from wsp_card.runs.gate2_3_run_doctor import _route
from wsp_card.runs.gate3_judge import load_final_judge_data


DEFAULT_FFN_LAYER = "filter_encoder.blocks.5.feed_forward.net.2"
DEFAULT_HEAD_LAYER = "final_linear2"
_MAX_PATCH_BYTES = 500_000
_FOLD_SALT = "wsp-dev-5fold-v1\0"


@dataclass(frozen=True)
class FFNKVConfig:
    layer: str = DEFAULT_FFN_LAYER
    token_mode: str = "first"
    lam: float = 1e-5
    anchor_weight: float = 5.0
    mu_rel: float = 1.0
    rank: int = 8
    residual_clamp: float = 3.5
    error_threshold: float = 2.0
    clean_threshold: float = 0.3
    truth_gap: float = 0.5
    clean_anchor_stride: int = 3


@dataclass(frozen=True)
class HeadKVConfig:
    layer: str = DEFAULT_HEAD_LAYER
    weight_mode: str = "high_error_weighted"
    lam: float = 1.0
    mu_rel: float = 5.0
    collision_anchor_weight: float = 25.0


def _batches(items, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _q_quantiles(cards: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    ratio = np.maximum(1.0, cards) / np.maximum(1.0, truth)
    q = np.maximum(ratio, 1.0 / ratio)
    return {
        "n": int(len(q)),
        "p50": float(np.percentile(q, 50)),
        "p90": float(np.percentile(q, 90)),
        "p95": float(np.percentile(q, 95)),
        "p99": float(np.percentile(q, 99)),
        "max": float(np.max(q)),
    }


def join_structure_fold(join_subgraph_sig: str, num_folds: int = 5) -> int:
    digest = sha256((_FOLD_SALT + join_subgraph_sig).encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % num_folds


@torch.no_grad()
def golden_uncentered_covariance(
    adapter: BaseCardAdapter,
    golden_examples,
    golden_occurrences,
    layer: str,
    *,
    token_mode: str = "first",
    batch_size: int = 128,
) -> tuple[Tensor, int]:
    """Compute weighted uncentered Golden input covariance C0 = K0 K0^T / N at layer."""
    if token_mode not in ("first", "all"):
        raise ValueError("token_mode must be 'first' or 'all'")
    scatter = None
    total = 0
    for start in range(0, len(golden_examples), batch_size):
        batch = golden_examples[start:start + batch_size]
        occ = golden_occurrences[start:start + batch_size]
        _, captures = adapter.forward_with_hooks(batch, (layer,))
        cap = captures[layer]
        inputs, mask = cap["input"], cap["valid_mask"]
        weights = torch.as_tensor(occ, dtype=torch.float64, device=inputs.device)
        if inputs.ndim == 3:
            if token_mode == "first":
                if not mask[:, 0].all():
                    raise ValueError("virtual token 0 must be valid for first-token covariance")
                vals = inputs[:, 0].double() * weights.sqrt().unsqueeze(1)
                count = int(weights.sum().item())
            else:
                expanded = weights[:, None].expand_as(mask)[mask]
                vals = inputs[mask].double() * expanded.sqrt().unsqueeze(1)
                count = int(expanded.sum().item())
        elif inputs.ndim == 2:
            valid = mask.bool() if mask.ndim == 1 else mask[:, 0].bool()
            w_valid = weights[valid]
            vals = inputs[valid].double() * w_valid.sqrt().unsqueeze(1)
            count = int(w_valid.sum().item())
        else:
            raise ValueError("layer input activation must be 2D or 3D")
        gram = vals.T @ vals
        scatter = gram if scatter is None else scatter.add_(gram)
        total += count
    if scatter is None or total <= 0:
        raise ValueError("Golden covariance requires at least one valid occurrence")
    return scatter / total, total


@torch.no_grad()
def capture_layer_state(
    adapter: BaseCardAdapter,
    examples,
    layers: tuple[str, ...],
    *,
    head_layer: str = DEFAULT_HEAD_LAYER,
    batch_size: int = 128,
) -> dict[str, dict[str, Tensor]]:
    """Capture token-0 (or 2D) inputs and outputs via BaseCardAdapter.forward_with_hooks."""
    unique_layers = tuple(dict.fromkeys((*layers, head_layer)))
    inputs_acc: dict[str, list[Tensor]] = {name: [] for name in unique_layers}
    outputs_acc: dict[str, list[Tensor]] = {name: [] for name in unique_layers}
    log_preds: list[np.ndarray] = []
    for batch in _batches(examples, batch_size):
        preds, captures = adapter.forward_with_hooks(batch, unique_layers)
        log_preds.append(preds)
        for name in unique_layers:
            cap = captures[name]
            inp, out = cap["input"], cap["output"]
            if out.ndim == 3:
                out = out[:, 0]
            if inp is not None and inp.ndim == 3:
                inp = inp[:, 0]
            if inp is not None:
                inputs_acc[name].append(inp.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format))
            outputs_acc[name].append(out.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format))
    result = {
        name: {
            "input": torch.cat(inputs_acc[name]) if inputs_acc[name] else None,
            "output": torch.cat(outputs_acc[name]),
        }
        for name in unique_layers
    }
    result["_log_pred"] = np.concatenate(log_preds)
    return result


@torch.no_grad()
def _native_tail_callable(
    adapter: BaseCardAdapter,
    examples,
    layer: str,
    head_layer: str,
    batch_size: int,
):
    """Adapter-agnostic tail forward callable for finite_difference_residual."""
    def tail(probes: Tensor, source_indices: Tensor) -> Tensor:
        scores = []
        offset = 0
        index_list = source_indices.tolist()
        for indices in _batches(index_list, batch_size):
            replacement = probes[offset:offset + len(indices)]

            def replace_hook(values: Tensor, rep=replacement):
                if values.ndim == 3:
                    patched = values.clone()
                    patched[:, 0] = rep.to(values)
                    return patched
                return rep.to(values)

            _, captures = adapter.forward_with_hooks(
                [examples[i] for i in indices],
                (head_layer,),
                {layer: replace_hook},
            )
            scores.append(captures[head_layer]["output"][:, 0].detach().double())
            offset += len(indices)
        return torch.cat(scores)

    return tail


class _InsufficientFit(ValueError):
    """The registered support eligibility conditions leave too little fitting evidence."""


@torch.no_grad()
def fit_ffn_finite_difference_kv(
    adapter: BaseCardAdapter,
    rows: list[SupportRow],
    collision_ids: set[str],
    golden_cov: Tensor,
    config: FFNKVConfig,
    *,
    fit_mask: np.ndarray | None = None,
    head_layer: str = DEFAULT_HEAD_LAYER,
    batch_size: int = 128,
    precomputed_state: dict | None = None,
    matched_controls: dict | None = None,
) -> tuple[Tensor, dict]:
    """Fit intermediate FFN delta using two-sided finite difference + soft-nullspace KV."""
    n = len(rows)
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    examples = [row.example for row in rows]
    state = precomputed_state or capture_layer_state(
        adapter, examples, (config.layer,), head_layer=head_layer, batch_size=batch_size
    )
    device = golden_cov.device
    keys_all = state[config.layer]["input"].to(device=device, dtype=torch.float64)
    outputs_all = state[config.layer]["output"].to(device=device, dtype=torch.float64)
    native_pred = state[head_layer]["output"][:, 0].to(device=device, dtype=torch.float64)
    native_truth = torch.tensor(
        [1.0 + math.log1p(row.truth) for row in rows], dtype=torch.float64, device=device
    )
    desired_all = native_truth - native_pred

    log_pred = state["_log_pred"]
    true_logs = np.array([row.record.true_log_card for row in rows], dtype=np.float64)
    residuals = log_pred - true_logs
    is_collision = np.array([row.statement_id in collision_ids for row in rows], dtype=bool)
    high_err_idx = np.where(mask & (~is_collision) & (np.abs(residuals) > config.error_threshold))[0]
    clean_idx = np.where(mask & (~is_collision) & (np.abs(residuals) < config.clean_threshold))[0]
    neg_idx = np.where(mask & is_collision)[0]
    if len(high_err_idx) == 0 or len(clean_idx) < 2:
        raise _InsufficientFit("support split lacks enough high-error or clean rows for FD-KV surgery")

    clean_truths = true_logs[clean_idx]
    diffs = []
    clean_by_id = {rows[i].record.uid: i for i in clean_idx}
    for idx in high_err_idx:
        if matched_controls is not None:
            for uid in matched_controls.get(rows[idx].record.uid, ()):
                if uid not in clean_by_id:
                    raise ValueError("registered clean control is outside the fitting partition")
                diffs.append(outputs_all[idx] - outputs_all[clean_by_id[uid]])
            continue
        t = true_logs[idx]
        cands = clean_idx[np.abs(clean_truths - t) < config.truth_gap]
        if len(cands) >= 2:
            nearest = np.argsort(np.abs(true_logs[cands] - t))[:2]
            for j in cands[nearest]:
                diffs.append(outputs_all[idx] - outputs_all[j])
    if len(diffs) < config.rank:
        raise _InsufficientFit("insufficient paired contrast differences to build orthonormal SVD basis")
    basis, _, _ = torch.linalg.svd(torch.stack(diffs).T, full_matrices=False)
    rank = min(config.rank, basis.shape[1])
    directions = basis[:, :rank]

    edit_examples = [examples[i] for i in high_err_idx]
    clamped_desired = desired_all[high_err_idx].clamp(-config.residual_clamp, config.residual_clamp)
    fd_result = finite_difference_residual(
        outputs_all[high_err_idx],
        directions,
        clamped_desired,
        _native_tail_callable(adapter, edit_examples, config.layer, head_layer, batch_size),
    )
    valid = fd_result.valid_samples.cpu().numpy()
    valid_indices = high_err_idx[valid]
    if len(valid_indices) == 0:
        raise _InsufficientFit("no samples survived two-sided finite-difference curvature filtering")

    k_edit = keys_all[valid_indices].T
    r_edit = fd_result.residual[:, valid].to(device=device, dtype=torch.float64)
    if config.anchor_weight > 0:
        anchor_indices = np.concatenate([neg_idx, clean_idx[::max(1, config.clean_anchor_stride)]])
        k_anchor = keys_all[anchor_indices].T * math.sqrt(config.anchor_weight)
        r_anchor = torch.zeros((r_edit.shape[0], k_anchor.shape[1]), dtype=torch.float64, device=device)
        k_total = torch.cat([k_edit, k_anchor], dim=1)
        r_total = torch.cat([r_edit, r_anchor], dim=1)
    else:
        k_total, r_total = k_edit, r_edit

    projection = soft_nullspace(golden_cov, config.lam)
    projected_trace = max(1e-12, float((projection @ k_total).square().sum().item()))
    mu = projected_trace * config.mu_rel
    delta = kv_delta(k_total, r_total, projection, mu)
    meta = {
        "layer": config.layer,
        "config": asdict(config),
        "high_error_candidates": int(len(high_err_idx)),
        "valid_fd_samples": int(len(valid_indices)),
        "fd_step_size": float(fd_result.step_size),
        "projected_gram_trace": projected_trace,
        "mu": mu,
    }
    return delta, meta


@torch.no_grad()
def fit_head_kv(
    adapter: BaseCardAdapter,
    rows: list[SupportRow],
    collision_ids: set[str],
    golden_cov: Tensor,
    config: HeadKVConfig,
    *,
    fit_mask: np.ndarray | None = None,
    batch_size: int = 128,
    precomputed_state: dict | None = None,
) -> tuple[Tensor, dict]:
    """Fit final fusion layer delta using exact analytic residuals + soft-nullspace KV."""
    n = len(rows)
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    examples = [row.example for row in rows]
    state = precomputed_state or capture_layer_state(
        adapter, examples, (config.layer,), head_layer=config.layer, batch_size=batch_size
    )
    device = golden_cov.device
    keys_all = state[config.layer]["input"].to(device=device, dtype=torch.float64)
    native_pred = state[config.layer]["output"][:, 0].to(device=device, dtype=torch.float64)
    native_truth = torch.tensor(
        [1.0 + math.log1p(row.truth) for row in rows], dtype=torch.float64, device=device
    )
    desired_all = native_truth - native_pred

    is_collision = np.array([row.statement_id in collision_ids for row in rows], dtype=bool)
    nocol_idx = np.where(mask & (~is_collision))[0]
    neg_idx = np.where(mask & is_collision)[0]
    if len(nocol_idx) == 0:
        raise _InsufficientFit("support split lacks non-collision rows for head KV surgery")

    abs_err = desired_all[nocol_idx].abs()
    if config.weight_mode == "uniform":
        weights = torch.ones_like(abs_err)
    elif config.weight_mode == "high_error_weighted":
        weights = torch.where(abs_err > 1.5, abs_err.square(), torch.full_like(abs_err, 0.2))
    elif config.weight_mode == "underestimate_boosted":
        weights = torch.where(
            desired_all[nocol_idx] > 2.0,
            4.0 * abs_err.square(),
            torch.where(desired_all[nocol_idx] < -2.0, 1.5 * abs_err.square(), torch.full_like(abs_err, 0.2)),
        )
    else:
        raise ValueError(f"unsupported weight_mode: {config.weight_mode}")

    sqrt_w = weights.sqrt()
    k_edit = keys_all[nocol_idx].T * sqrt_w.unsqueeze(0)
    r_edit = (desired_all[nocol_idx] * sqrt_w).unsqueeze(0)
    if config.collision_anchor_weight > 0 and len(neg_idx) > 0:
        k_anchor = keys_all[neg_idx].T * math.sqrt(config.collision_anchor_weight)
        r_anchor = torch.zeros((1, k_anchor.shape[1]), dtype=torch.float64, device=device)
        k_total = torch.cat([k_edit, k_anchor], dim=1)
        r_total = torch.cat([r_edit, r_anchor], dim=1)
    else:
        k_total, r_total = k_edit, r_edit

    projection = soft_nullspace(golden_cov, config.lam)
    projected_trace = max(1e-12, float((projection @ k_total).square().sum().item()))
    mu = projected_trace * config.mu_rel
    delta = kv_delta(k_total, r_total, projection, mu)
    meta = {
        "layer": config.layer,
        "config": asdict(config),
        "edit_rows": int(len(nocol_idx)),
        "collision_anchors": int(len(neg_idx)),
        "projected_gram_trace": projected_trace,
        "mu": mu,
    }
    return delta, meta


@torch.no_grad()
def fit_sequential_ffn_then_head(
    adapter: BaseCardAdapter,
    rows: list[SupportRow],
    collision_ids: set[str],
    golden_examples,
    golden_occurrences,
    ffn_config: FFNKVConfig,
    head_config: HeadKVConfig,
    *,
    fit_mask: np.ndarray | None = None,
    golden_cov_ffn: Tensor | None = None,
    precomputed_ffn_state: dict | None = None,
    batch_size: int = 128,
) -> tuple[dict[str, Tensor], dict]:
    """Stage 1: FFN FD-KV -> merge -> recompute residual & Golden cov -> Stage 2: Head KV."""
    results = _sequential_heads(
        adapter, rows, collision_ids, golden_examples, golden_occurrences, ffn_config, {"head": head_config},
        fit_mask=fit_mask, golden_cov_ffn=golden_cov_ffn, precomputed_ffn_state=precomputed_ffn_state,
        batch_size=batch_size,
    )
    return results["head"]


@torch.no_grad()
def _sequential_heads(adapter, rows, collision_ids, golden_examples, golden_occurrences, ffn_config,
                      head_configs, *, fit_mask=None, golden_cov_ffn=None, precomputed_ffn_state=None,
                      matched_controls=None, batch_size=96):
    head_layers = {cfg.layer for cfg in head_configs.values()}
    if len(head_layers) != 1:
        raise ValueError("sequential heads must target the same final layer")
    head_layer, = head_layers
    if golden_cov_ffn is None:
        golden_cov_ffn, _ = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, ffn_config.layer,
            token_mode=ffn_config.token_mode, batch_size=batch_size,
        )
    delta_ffn, meta_ffn = fit_ffn_finite_difference_kv(
        adapter, rows, collision_ids, golden_cov_ffn, ffn_config,
        fit_mask=fit_mask, head_layer=head_layer, batch_size=batch_size,
        precomputed_state=precomputed_ffn_state, matched_controls=matched_controls,
    )
    results = {}
    try:
        adapter.apply_delta(ffn_config.layer, delta_ffn)
        updated_cov, _ = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, head_layer, batch_size=batch_size,
        )
        updated_head = capture_layer_state(adapter, [r.example for r in rows], (head_layer,),
                                           head_layer=head_layer, batch_size=batch_size)
        for name, cfg in head_configs.items():
            delta, meta = fit_head_kv(adapter, rows, collision_ids, updated_cov, cfg,
                                      precomputed_state=updated_head, fit_mask=fit_mask, batch_size=batch_size)
            results[name] = ({ffn_config.layer: delta_ffn, head_layer: delta},
                             {"stage1_ffn": meta_ffn, "stage2_head": meta})
    finally:
        adapter.rollback()
    return results


def factorize_lowrank_patch(deltas: dict[str, Tensor], *, max_rank: int = 16) -> tuple[dict, bytes]:
    """Factorize layer deltas into a compact float32 low-rank payload (< 500 KB)."""
    layers = {}
    for layer_name, delta in deltas.items():
        u, singular, vh = torch.linalg.svd(delta.detach().cpu().double(), full_matrices=False)
        tol = float(singular[0]) * 1e-6 if len(singular) and float(singular[0]) > 0 else 0.0
        rank = max(1, min(max_rank, int(torch.count_nonzero(singular > tol).item())))
        left = (u[:, :rank] * singular[:rank]).float().contiguous()
        right = vh[:rank, :].float().contiguous()
        layers[layer_name] = {"left": left, "right": right, "rank": rank}
    payload = {"schema": 2, "layers": layers}
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw = buf.getvalue()
    if not 0 < len(raw) < _MAX_PATCH_BYTES:
        raise ValueError(f"serialized patch bytes ({len(raw)}) exceed static limit {_MAX_PATCH_BYTES}")
    return payload, raw


def save_lowrank_patch(path: Path, deltas: dict[str, Tensor], *, max_rank: int = 16,
                       immutable: bool = False) -> dict:
    payload, raw = factorize_lowrank_patch(deltas, max_rank=max_rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable:
        with NamedTemporaryFile(dir=path.parent) as stage:
            stage.write(raw)
            stage.flush()
            os.fsync(stage.fileno())
            try:
                os.link(stage.name, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != raw:
                    raise ValueError("existing candidate differs from the refitted patch")
    else:
        path.write_bytes(raw)
    return {
        "file": path.name,
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "ranks": {name: spec["rank"] for name, spec in payload["layers"].items()},
    }


def load_lowrank_patch(path: Path) -> dict[str, Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != 2 or not isinstance(payload.get("layers"), dict):
        raise ValueError("unsupported multi-layer low-rank patch schema")
    return {
        layer: spec["left"].double() @ spec["right"].double()
        for layer, spec in payload["layers"].items()
    }


@torch.no_grad()
def run_dev_honest_diagnostics(
    adapter: BaseCardAdapter,
    rows: list[SupportRow],
    *,
    extra_clusters: dict[str, list[str]] | None = None,
    paired_evidence=None,
    min_control_coverage: float = 0.80,
    min_directional_coherence: float = 0.15,
    head_layer: str = DEFAULT_HEAD_LAYER,
    batch_size: int = 128,
) -> dict[str, dict]:
    """Run upgraded honest-boundary diagnostics using only public BaseCardAdapter hooks.

    Gate 2 checks both E5 >= 0.45 and directional_coherence >= min_directional_coherence
    across wide surgical targets (including the final fusion layer input).
    Gate 3 uses cluster-wide shared mean-shift interventions across both Transformer
    bottlenecks and the final fusion head so mixed-sign non-coherent clusters are rejected.
    """
    records = [row.record for row in rows]
    uids = [rec.uid for rec in records]
    uid_to_idx = {uid: i for i, uid in enumerate(uids)}
    examples = [row.example for row in rows]
    layouts = {row.record.uid: row.layout for row in rows}
    wide_layers = tuple(name for name in adapter.get_surgical_targets() if name != head_layer)
    bottlenecks = tuple(adapter.get_patchable_bottlenecks())

    state = capture_layer_state(
        adapter, examples, (*wide_layers, *bottlenecks), head_layer=head_layer, batch_size=batch_size
    )
    by_uid = dict(zip(uids, state["_log_pred"], strict=True))
    activations = {
        layer: dict(zip(uids, state[layer]["output"], strict=True))
        for layer in wide_layers
    }
    head_inputs = state[head_layer]["input"].double()
    activations[head_layer] = dict(zip(uids, head_inputs, strict=True))
    head_weight = adapter.get_surgical_targets()[head_layer].weight.detach().cpu().double()
    shared_layers = tuple(dict.fromkeys((*bottlenecks, head_layer)))

    def restore_shared_shift(layer_name: str, pairs: tuple[CleanPair, ...]) -> list[float]:
        bad_idx = [uid_to_idx[pair.bad_uid] for pair in pairs]
        cln_idx = [uid_to_idx[pair.clean_uid] for pair in pairs]
        if layer_name == head_layer:
            # Subtracting mean(k_bad - k_clean) from head input shifts final linear output by -mean_diff @ W^T.
            mean_diff = (head_inputs[bad_idx] - head_inputs[cln_idx]).mean(dim=0, keepdim=True)
            shift = (mean_diff @ head_weight.T).squeeze(0)
        else:
            layer_out = state[layer_name]["output"].double()
            shift = (layer_out[bad_idx] - layer_out[cln_idx]).mean(dim=0, keepdim=True)
        preds = []
        for part in _batches(pairs, batch_size):
            bad_examples = [examples[uid_to_idx[pair.bad_uid]] for pair in part]
            out, _ = adapter.forward_with_hooks(
                bad_examples, (), {layer_name: lambda values, s=shift: values - s.to(values)}
            )
            preds.extend(out.tolist())
        return preds

    reports = {}
    if paired_evidence is not None:
        for name, members in (extra_clusters or {}).items():
            diagnostic = _diagnose(name, members, paired_evidence, activations, (), None,
                                   min_control_coverage=min_control_coverage,
                                   min_directional_coherence=min_directional_coherence,
                                   shared_shift_layers=shared_layers, restore_shared_shift=restore_shared_shift)
            reports[name] = diagnostic.as_report()
        return reports
    for diag in diagnose_clusters(
        records, by_uid, activations,
        alignment_layout_by_uid=layouts,
        min_control_coverage=min_control_coverage,
        min_directional_coherence=min_directional_coherence,
        shared_shift_layers=shared_layers, restore_shared_shift=restore_shared_shift,
    ):
        reports[diag.cluster_id] = diag.as_report()

    for name, member_uids in (extra_clusters or {}).items():
        if not member_uids:
            continue
        diag = diagnose_cluster(
            name, member_uids, records, by_uid, activations,
            alignment_layout_by_uid=layouts,
            min_control_coverage=min_control_coverage,
            min_directional_coherence=min_directional_coherence,
            shared_shift_layers=shared_layers, restore_shared_shift=restore_shared_shift,
        )
        reports[name] = diag.as_report()
    return reports


@torch.no_grad()
def evaluate_support_5fold_cv(
    adapter: BaseCardAdapter,
    rows: list[SupportRow],
    positive_ids: set[str],
    collision_ids: set[str],
    golden_examples,
    golden_occurrences,
    spec: tuple[str, FFNKVConfig | None, HeadKVConfig | None],
    *,
    batch_size: int = 128,
) -> dict:
    """Evaluate one surgery specification on strict 5-fold join-structure-isolated holdouts."""
    kind, ffn_cfg, head_cfg = spec
    folds = np.array([join_structure_fold(row.record.join_subgraph_sig) for row in rows])
    truth = np.array([row.truth for row in rows], dtype=np.float64)
    base = np.array([row.baseline for row in rows], dtype=np.float64)
    res = np.log(np.maximum(1.0, base)) - np.log(np.maximum(1.0, truth))
    is_pos = np.array([row.statement_id in positive_ids for row in rows], dtype=bool)
    is_neg = np.array([row.statement_id in collision_ids for row in rows], dtype=bool)
    is_under = (res < -2.0) & (~is_neg)
    is_clean = (np.abs(res) < 0.3) & (~is_neg)
    examples = [row.example for row in rows]

    ffn_layer = ffn_cfg.layer if ffn_cfg is not None else DEFAULT_FFN_LAYER
    head_layer = head_cfg.layer if head_cfg is not None else DEFAULT_HEAD_LAYER
    base_state = capture_layer_state(adapter, examples, (ffn_layer,), head_layer=head_layer, batch_size=batch_size)
    gold_cov_ffn = None
    gold_cov_head = None
    if ffn_cfg is not None:
        gold_cov_ffn, _ = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, ffn_cfg.layer,
            token_mode=ffn_cfg.token_mode, batch_size=batch_size,
        )
    if kind == "head" and head_cfg is not None:
        gold_cov_head, _ = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, head_cfg.layer,
            token_mode="first", batch_size=batch_size,
        )

    fold_reports, skipped_folds = [], []
    for f in range(5):
        fit_mask = folds != f
        held_mask = folds == f
        if not held_mask.any() or not fit_mask.any():
            skipped_folds.append({"fold": f, "held_rows": int(held_mask.sum()), "reason": "empty_partition"})
            continue
        try:
            if kind == "ffn":
                delta, _ = fit_ffn_finite_difference_kv(
                    adapter, rows, collision_ids, gold_cov_ffn, ffn_cfg,
                    fit_mask=fit_mask, head_layer=head_layer, batch_size=batch_size, precomputed_state=base_state,
                )
                deltas = {ffn_cfg.layer: delta}
            elif kind == "head":
                delta, _ = fit_head_kv(
                    adapter, rows, collision_ids, gold_cov_head, head_cfg,
                    fit_mask=fit_mask, batch_size=batch_size, precomputed_state=base_state,
                )
                deltas = {head_cfg.layer: delta}
            elif kind == "sequential":
                deltas, _ = fit_sequential_ffn_then_head(
                    adapter, rows, collision_ids, golden_examples, golden_occurrences,
                    ffn_cfg, head_cfg, fit_mask=fit_mask,
                    golden_cov_ffn=gold_cov_ffn, precomputed_ffn_state=base_state, batch_size=batch_size,
                )
            else:
                raise ValueError(f"unknown surgery kind: {kind}")

        except _InsufficientFit as exc:
            skipped_folds.append({"fold": f, "held_rows": int(held_mask.sum()), "reason": str(exc)})
            continue

        held_indices = np.where(held_mask)[0]
        held_examples = [examples[i] for i in held_indices]
        try:
            for layer_name, d in deltas.items():
                adapter.apply_delta(layer_name, d)
            preds = np.concatenate([adapter.predict_cardinalities(b) for b in _batches(held_examples, batch_size)])
        finally:
            adapter.rollback()

        h_truth = truth[held_indices]
        h_base = base[held_indices]
        h_pos = is_pos[held_indices]
        h_und = is_under[held_indices]
        h_cln = is_clean[held_indices]
        base_all_p99 = _q_quantiles(h_base, h_truth)["p99"]
        cand_all_p99 = _q_quantiles(preds, h_truth)["p99"]
        base_pos_p99 = _q_quantiles(h_base[h_pos], h_truth[h_pos])["p99"] if h_pos.any() else None
        cand_pos_p99 = _q_quantiles(preds[h_pos], h_truth[h_pos])["p99"] if h_pos.any() else None
        base_und_p99 = _q_quantiles(h_base[h_und], h_truth[h_und])["p99"] if h_und.any() else None
        cand_und_p99 = _q_quantiles(preds[h_und], h_truth[h_und])["p99"] if h_und.any() else None
        cand_cln_p99 = _q_quantiles(preds[h_cln], h_truth[h_cln])["p99"] if h_cln.any() else None
        fold_reports.append({
            "fold": f,
            "held_rows": int(len(held_indices)),
            "all_p99_baseline": base_all_p99,
            "all_p99_candidate": cand_all_p99,
            "all_p99_ratio": cand_all_p99 / base_all_p99,
            "pos_p99_baseline": base_pos_p99,
            "pos_p99_candidate": cand_pos_p99,
            "und_p99_baseline": base_und_p99,
            "und_p99_candidate": cand_und_p99,
            "clean_p99_candidate": cand_cln_p99,
        })

    all_ratios = [row["all_p99_ratio"] for row in fold_reports]
    pos_wins = sum(
        1 for row in fold_reports
        if row["pos_p99_baseline"] is not None and row["pos_p99_candidate"] < row["pos_p99_baseline"]
    )
    und_wins = sum(
        1 for row in fold_reports
        if row["und_p99_baseline"] is not None and row["und_p99_candidate"] < row["und_p99_baseline"]
    )
    return {
        "folds": fold_reports,
        "evaluated_folds": len(fold_reports),
        "skipped_folds": skipped_folds,
        "all_p99_wins": sum(1 for r in all_ratios if r < 1.0),
        "pos_p99_wins": pos_wins,
        "und_p99_wins": und_wins,
        "all_p99_geom_ratio": float(np.exp(np.mean(np.log(all_ratios)))) if all_ratios else None,
        "max_clean_p99": max((r["clean_p99_candidate"] for r in fold_reports if r["clean_p99_candidate"] is not None), default=None),
    }


class _SameDatabaseSupport(_SupportEvidence):
    """Support-wide collision checks; clean pairs must share the complete PRICE structure."""

    def __init__(self, rows, scores):
        super().__init__([r.record for r in rows], scores, {r.record.uid: r.layout for r in rows})
        check_collision = super().collides
        self.collisions = {uid for uid in self.records if check_collision(uid)}
        self.clean_by_structure = defaultdict(list)
        for row in self.clean:
            if row.uid not in self.collisions:
                self.clean_by_structure[self.structure[row.uid]].append((row.true_log_card, row.uid))

    def collides(self, uid):
        return uid in self.collisions

    def controls(self, uid):
        truth = self.records[uid].true_log_card
        ordered = self.clean_by_structure[self.structure[uid]]
        # Only the two closest neighbours on each side can enter the nearest pair.
        cut = bisect_left(ordered, (truth, ""))
        close = [x for x in ordered[max(0, cut-2):cut+2] if abs(x[0]-truth) < 0.5]
        return [self.records[sid] for _, sid in sorted(close, key=lambda x: (abs(x[0]-truth), x[1]))[:2]]


def _balanced_support(rows, evidence):
    bins = {f"{sign}_{depth}": defaultdict(list) for sign in ("over", "under")
            for depth in ("join3orless", "join4plus")}
    counts = {name: {"high_error": 0, "colliding": 0, "matched_noncollision": 0} for name in bins}
    pairs = {}
    by_uid = {r.record.uid: r for r in rows}
    for uid, err in evidence.error.items():
        if abs(err) <= 2.0:
            continue
        row = by_uid[uid]
        group = ("over" if err > 0 else "under") + ("_join3orless" if row.record.num_joins <= 3 else "_join4plus")
        count = counts[group]
        count["high_error"] += 1
        if evidence.collides(uid):
            count["colliding"] += 1
            continue
        matches = evidence.controls(uid)
        if len(matches) == 2:
            pairs[uid] = tuple(r.uid for r in matches)
            bins[group][evidence.structure[uid]].append(uid)
            count["matched_noncollision"] += 1
    per_group = min(128, *(v["matched_noncollision"] for v in counts.values()))
    groups = {}
    for name, structures in bins.items():
        # Round-robin across join/filter/layout strata; hash ordering is independent of residual magnitude.
        strata = []
        for structure in sorted(structures):
            def order(uid):
                return sha256(("same-db-direction-v1\0" + uid).encode()).digest(), uid
            strata.append(sorted(structures[structure], key=order))
        ordered = []
        for level in range(max((len(s) for s in strata), default=0)):
            ordered.extend(s[level] for s in strata if level < len(s))
            if len(ordered) >= per_group:
                break
        groups[name] = ordered[:per_group]
        counts[name]["selected"] = len(groups[name])
    chosen = {u for group in groups.values() for u in group}
    selected_pairs = {uid: pairs[uid] for uid in chosen}
    controls = {c for pair in selected_pairs.values() for c in pair}
    return [by_uid[u] for u in sorted(chosen | controls)], selected_pairs, groups, counts


@torch.no_grad()
def fit_same_db_development(adapter, support_rows, golden_examples, golden_occurrences, *, output, batch_size=96):
    """Fit fixed two-layer development candidates using only support and unlabelled Golden inputs."""
    source = support_rows.values() if isinstance(support_rows, Mapping) else support_rows
    rows = sorted((r for r in source if r.table_count >= 2), key=lambda r: r.statement_id)
    golden_examples, occurrences = tuple(golden_examples), tuple(golden_occurrences)
    if (not rows or len({r.database for r in rows}) != 1 or len({r.statement_id for r in rows}) != len(rows)
            or len({r.record.uid for r in rows}) != len(rows) or type(batch_size) is not int or batch_size < 1
            or not golden_examples or len(golden_examples) != len(occurrences)
            or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in occurrences)):
        raise ValueError("expected unique same-database support, all weighted Golden rows and a positive batch size")
    ffn = FFNKVConfig(layer=DEFAULT_FFN_LAYER)
    heads = {"sequential_ffn_then_head_weighted": HeadKVConfig(layer=DEFAULT_HEAD_LAYER),
             "sequential_ffn_then_head_underboost": HeadKVConfig(layer=DEFAULT_HEAD_LAYER,
                  weight_mode="underestimate_boosted", lam=10.0, mu_rel=10.0)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(adapter, PRICEAdapter) and adapter._clean_weights:
        raise ValueError("development fitting requires the original unedited adapter")
    targets = adapter.get_surgical_targets()
    originals = {name: targets[name].weight.detach().clone() for name in (ffn.layer, DEFAULT_HEAD_LAYER)}
    cov, golden_count = golden_uncentered_covariance(adapter, golden_examples, occurrences, ffn.layer,
                                                     batch_size=batch_size)
    state = capture_layer_state(adapter, [r.example for r in rows], (ffn.layer,), head_layer=DEFAULT_HEAD_LAYER,
                                batch_size=batch_size)
    scores = {r.record.uid: float(v) for r, v in zip(rows, state["_log_pred"], strict=True)}
    evidence = _SameDatabaseSupport(rows, scores)
    balanced, pairs, members, profile = _balanced_support(rows, evidence)
    collision_ids = {r.statement_id for r in rows if evidence.collides(r.record.uid)}
    diagnoses = {}
    if balanced:
        diagnoses = run_dev_honest_diagnostics(adapter, balanced, extra_clusters=members, paired_evidence=evidence,
                                              head_layer=DEFAULT_HEAD_LAYER, batch_size=batch_size)
    blockers = []
    for group, count in profile.items():
        if not count["selected"]:
            blockers.append(f"{group}: no balanced paired targets")
        if count["high_error"] and count["colliding"] / count["high_error"] > 0.25:
            blockers.append(f"{group}: support collision fraction exceeds 0.25")
        if group in diagnoses and diagnoses[group]["decision"] != "GO":
            blockers.append(f"{group}: {diagnoses[group]['reason_code']}")
    fit_report = {"patches": {}, "skipped": {},
                  "diagnostics": {"support_rows": len(rows), "golden_unique_examples": len(golden_examples),
                    "golden_occurrences": golden_count, "collision_rows": len(collision_ids),
                    "support_groups": profile, "balanced_clean_rows": len(balanced)-len(pairs),
                    "matched_target_rows": len(pairs), "balanced_control_pairs": 2*len(pairs),
                    "group_diagnoses": diagnoses, "balanced_blockers": blockers,
                    "criteria": {"abs_error_gt": 2.0, "clean_abs_error_lt": 0.3, "clean_truth_log_gap_lt": 0.5,
                                 "collision_rule": "same join/filter/layout; mean aligned L1 <0.03 and log truth gap >2",
                                 "balance": "equal counts in four sign/depth groups, at most 128 per group, round robin across structures",
                                 "clean_pair": "two distinct correct controls in the same join/filter/layout",
                                 "original_controls": "full support without direction screening; collision endpoints are anchors",
                                 "directional_coherence_min": 0.15, "E5_min": 0.45, "shared_shift_restoration_min": 0.30},
                    "interpretation": "Support diagnostics only; development candidates need held-out native judging."}}
    try:
        for prefix, cohort in (("", rows), ("balanced_", balanced)):
            if prefix and blockers:
                fit_report["skipped"].update({prefix+name: list(blockers) for name in heads})
                continue
            try:
                fitted = _sequential_heads(adapter, cohort, collision_ids, golden_examples, occurrences,
                            ffn, heads, matched_controls=pairs if prefix else None, golden_cov_ffn=cov,
                            precomputed_ffn_state=None if prefix else state, batch_size=batch_size)
            except _InsufficientFit as exc:
                fit_report["skipped"].update({prefix+name: [str(exc)] for name in heads})
                continue
            for name, (deltas, meta) in fitted.items():
                arm = prefix + name
                receipt = save_lowrank_patch(output / f"{arm}.pt", deltas, immutable=True)
                receipt.update(fit_meta=meta, support_mode="matched_balanced" if prefix else "full_support_development_control")
                fit_report["patches"][arm] = receipt
    finally:
        adapter.rollback()
        if any(not torch.equal(weight, targets[name].weight) for name, weight in originals.items()):
            raise RuntimeError("development surgery failed to restore original weights")
    fit_report["clean_weights_restored"] = True
    return fit_report


def _exact_input_conflicts(rows, native_pg, bins):
    """Partition by exact unpadded float32 tensors and the observed PG fusion channel.

    A tuple of shapes and immutable bytes is the dictionary key. Python verifies
    the entire tuple on hash collisions; no digest is accepted as input identity.
    Keep all original observations of a consistent class at their original weight.
    """
    from price.data import collate

    classes, memberships, ambiguous = {}, [], set()
    for row, pg in zip(rows, native_pg, strict=True):
        tokens = collate((row.example,), bins)[:4]
        key = tuple((tuple(t.shape[1:]), t.contiguous().numpy().tobytes()) for t in tokens) + (pg.tobytes(),)
        group = classes.get(key)
        if group is None:
            group = (len(classes), row.truth)
            classes[key] = group
        group_id, first_truth = group
        memberships.append(group_id)
        if row.truth != first_truth:
            ambiguous.add(group_id)
    return np.array([x not in ambiguous for x in memberships], dtype=bool), len(classes), len(ambiguous)


def _exact_residual_counts(truth, errors, mask):
    result = {}
    for label, selected in (("all", mask), ("zero_truth", mask & (truth == 0)), ("positive_truth", mask & (truth > 0))):
        e = errors[selected]
        result[label] = {"total": int(len(e)), "over_log_gt_2": int((e > 2).sum()),
                         "under_log_lt_minus_2": int((e < -2).sum()), "clean_abs_log_lt_0_3": int((np.abs(e) < 0.3).sum())}
    return result


@torch.no_grad()
def fit_isolated_exact_input_control(adapter, support_rows, golden_examples, golden_occurrences, *,
                                     output, batch_size=96):
    """Offline ablation on a private native PRICE clone; no gated method or deployment state is updated."""
    from copy import deepcopy
    from price.model import PRICE

    if type(adapter) is not PRICEAdapter or type(adapter.model) is not PRICE or adapter._clean_weights:
        raise ValueError("isolated control requires an unedited native PRICE adapter")
    if (any(m.training for m in adapter.model.modules())
            or any(p.dtype != torch.float32 for p in adapter.model.parameters())
            or torch.is_autocast_enabled(adapter.device.type)):
        raise ValueError("isolated control requires native eval-mode float32 inference")
    source = support_rows.values() if isinstance(support_rows, Mapping) else support_rows
    rows = sorted((r for r in source if r.table_count >= 2), key=lambda r: r.statement_id)
    golden, occurrences = tuple(golden_examples), tuple(golden_occurrences)
    if (not rows or not golden or len(occurrences) != len(golden) or type(batch_size) is not int or batch_size < 1
            or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in occurrences)
            or len({r.database for r in rows}) != 1 or len({r.statement_id for r in rows}) != len(rows)
            or any(isinstance(r.truth, bool) or not isinstance(r.truth, (int, np.integer)) or r.truth < 0
                   or not math.isclose(r.record.true_log_card, math.log(max(1, r.truth)), abs_tol=1e-12, rel_tol=0)
                   for r in rows)):
        raise ValueError("invalid support evidence, Golden weights or batch size for isolated control")
    clone = PRICEAdapter(deepcopy(adapter.model))
    if any(a.data_ptr() == b.data_ptr() for a,b in zip(adapter.model.parameters(), clone.model.parameters(), strict=True)):
        raise RuntimeError("model clone shares weight storage with its source")
    ffn = FFNKVConfig(layer=DEFAULT_FFN_LAYER)
    prefix = "isolated_exact_input_sequential_ffn_then_head_"
    heads = {prefix+"weighted": HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="high_error_weighted"),
             prefix+"underboost": HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="underestimate_boosted",
                                                lam=10.0, mu_rel=10.0)}
    # Read the bytes actually consumed by the model -- including its +1 shift,
    # device kernel and float32 rounding -- in the same batch as the baseline.
    pg_pieces = []

    def observe_pg(_module, inputs):
        fused, = inputs
        if fused.dtype != torch.float32 or fused.ndim != 2 or fused.shape[1] != 3:
            raise ValueError("PRICE fusion input differs from its registered float32 layout")
        pg_pieces.append(fused[:, 1].detach().to("cpu", copy=True).contiguous().numpy())

    hook = clone.model.final_linear1.register_forward_pre_hook(observe_pg)
    try:
        state = capture_layer_state(clone, [r.example for r in rows], (ffn.layer,),
                                    head_layer=DEFAULT_HEAD_LAYER, batch_size=batch_size)
    finally:
        hook.remove()
    keep, nclasses, conflicts = _exact_input_conflicts(rows, np.concatenate(pg_pieces), clone.model.config.bins)
    truths = np.asarray([r.truth for r in rows])
    errors = state["_log_pred"] - np.array([r.record.true_log_card for r in rows])
    reports = {"scope": "isolated offline exact-input ablation; zero production merges",
               "deployment_eligible": False, "production_merges": 0, "patches": {}, "skipped": {},
               "diagnostics": {"identity": "ordered four unpadded float32 token matrices with exact shapes and bytes, "
                    "followed by the actual float32 PG channel entering final_linear1; token lengths determine the full valid mask",
                    "truth_policy": "retain zero and positive exact truths; remove every member of every conflicting class",
                    "thresholds": {"high_abs_log_gt": 2.0, "clean_abs_log_lt": .3},
                    "exact_input_classes": nclasses, "conflicting_classes": conflicts,
                    "cohorts": {"source": _exact_residual_counts(truths, errors, np.ones_like(keep)),
                                "excluded": _exact_residual_counts(truths, errors, ~keep),
                                "fit": _exact_residual_counts(truths, errors, keep)},
                    "golden_unique_examples": len(golden), "golden_occurrences": int(sum(occurrences))}}
    eligible = [r for r, kept in zip(rows,keep,strict=True) if kept]
    try:
        if not eligible:
            raise _InsufficientFit("every support row belongs to a conflicting exact input class")
        # Excluded rows never enter the basis, residuals, keys, head or anchors.
        # Reuse cached baseline captures; both heads share the FD stage and all Golden covariances.
        indexes = torch.from_numpy(np.flatnonzero(keep))
        state["_log_pred"] = state["_log_pred"][keep]
        for name in (ffn.layer, DEFAULT_HEAD_LAYER):
            state[name] = {k: (t.index_select(0, indexes) if t is not None else None)
                           for k,t in state[name].items()}
        fitted = _sequential_heads(clone, eligible, set(), golden, occurrences, ffn, heads,
                                   precomputed_ffn_state=state, batch_size=batch_size)
        for arm, (deltas, meta) in fitted.items():
            receipt = save_lowrank_patch(Path(output) / (arm+".pt"), deltas, immutable=True)
            receipt.update(fit_meta=meta, support_mode="isolated_exact_input_offline_control",
                           deployment_eligible=False)
            reports["patches"][arm] = receipt
    except _InsufficientFit as exc:
        reports["skipped"] = {arm:[str(exc)] for arm in heads}
    finally:
        clone.rollback()
        if any(not torch.equal(a,b) for a,b in zip(adapter.model.parameters(),clone.model.parameters(),strict=True)):
            raise RuntimeError("isolated clone did not restore the unchanged source weights")
    reports["clean_weights_restored"] = True
    return reports


def _load_val_judge_diagnostic_rows(day1: Path, checkpoint: Path) -> list[SupportRow]:
    formal, manifest, _, _ = _manifest(day1, checkpoint, None)
    stats = _stats(day1, manifest, ("baseball",))
    with _role_db(formal, manifest, "val_judge") as db:
        evidence = _evidence(db, stats, "val_judge")
        roots = _roots(db, evidence, manifest, "val_judge")
    logical_ids = sorted({sid for root in roots for sid in root.logical if evidence[sid].width >= 2})
    rows = []
    for sid in logical_ids:
        row = evidence[sid]
        example = row.example(stats["baseball"])
        layout, vec = aligned_price_features(row.query, example, bins=stats["baseball"].bins, artifact_compat=True)
        record = make_subquery_record(
            sid, 0, row.query, true_cardinality=row.truth,
            aligned_feat_vec=vec, model_input=example, database="baseball",
        )
        rows.append(SupportRow(
            sid, "baseball", record, example, layout, row.truth, row.baseline, row.raw_price, row.upper, row.width,
        ))
    return rows


def run_dev_verification(args) -> dict:
    started = perf_counter()
    day1 = Path(args.day1)
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_sha_before = _file_sha256(checkpoint)
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=args.device)
    fit = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    sup_rows = [row for row in fit.support.values() if row.table_count >= 2]
    pos_ids = set(fit.controls.positive)
    neg_ids = {sid for pair in fit.controls.negative for sid in (pair.left_id, pair.right_id)}

    # 1. Upgraded honest-boundary diagnostics on BOTH Hockey support and Baseball A val_judge
    sup_extra = {
        "signed_positive": [fit.support[sid].record.uid for sid in fit.controls.positive],
        "signed_negative": sorted(fit.support[sid].record.uid for sid in neg_ids),
    }
    sup_over_uids = [
        row.record.uid for row in sup_rows
        if row.statement_id not in neg_ids and (math.log(max(1.0, row.baseline)) - row.record.true_log_card) > 2.0
    ]
    sup_under_uids = [
        row.record.uid for row in sup_rows
        if row.statement_id not in neg_ids and (math.log(max(1.0, row.baseline)) - row.record.true_log_card) < -2.0
    ]
    sup_extra["adversarial_mixed_sign"] = sup_over_uids[:40] + sup_under_uids[:40]
    hockey_diag = run_dev_honest_diagnostics(adapter, sup_rows, extra_clusters=sup_extra, batch_size=args.batch_size)

    vj_rows = _load_val_judge_diagnostic_rows(day1, checkpoint)
    vj_pos_like = [
        row.record.uid for row in vj_rows
        if row.record.num_joins >= 4 and (math.log(max(1.0, row.baseline)) - row.record.true_log_card) > 2.5
    ]
    vj_over = [row.record.uid for row in vj_rows if (math.log(max(1.0, row.baseline)) - row.record.true_log_card) > 2.0]
    vj_under = [row.record.uid for row in vj_rows if (math.log(max(1.0, row.baseline)) - row.record.true_log_card) < -2.0]
    baseball_diag = run_dev_honest_diagnostics(
        adapter, vj_rows,
        extra_clusters={
            "dev_positive_like_join4plus": vj_pos_like,
            "adversarial_mixed_sign": vj_over[:40] + vj_under[:40],
        },
        batch_size=args.batch_size,
    )

    # 2. Candidate surgery specs verified on 5-fold join-structure CV (Support-only!)
    ffn_cfg = FFNKVConfig(layer=DEFAULT_FFN_LAYER, token_mode="first", lam=1e-5, anchor_weight=5.0, mu_rel=1.0, rank=8)
    head_safe_cfg = HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="uniform", lam=1.0, mu_rel=5.0)
    head_strong_cfg = HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="uniform", lam=1.0, mu_rel=1.0)
    seq_high_cfg = HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="high_error_weighted", lam=1.0, mu_rel=5.0)
    seq_under_cfg = HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="underestimate_boosted", lam=10.0, mu_rel=10.0)

    specs = {
        "ffn_fdkv_single": ("ffn", ffn_cfg, None),
        "head_kv_uniform_safe": ("head", None, head_safe_cfg),
        "head_kv_uniform_strong": ("head", None, head_strong_cfg),
        "sequential_ffn_then_head_weighted": ("sequential", ffn_cfg, seq_high_cfg),
        "sequential_ffn_then_head_underboost": ("sequential", ffn_cfg, seq_under_cfg),
    }

    cv_results = {}
    for name, spec in specs.items():
        cv_results[name] = evaluate_support_5fold_cv(
            adapter, sup_rows, pos_ids, neg_ids,
            fit.golden_examples, fit.golden_occurrences, spec, batch_size=args.batch_size,
        )
        print(
            f"[support CV] {name:38s} | wins=({cv_results[name]['all_p99_wins']}/{cv_results[name]['evaluated_folds']}, "
            f"pos={cv_results[name]['pos_p99_wins']}, und={cv_results[name]['und_p99_wins']}) "
            f"| geom_ratio={cv_results[name]['all_p99_geom_ratio']}",
            flush=True,
        )

    # 3. Fit full-support static patches and save compact low-rank files
    sup_examples = [row.example for row in sup_rows]
    base_state = capture_layer_state(
        adapter, sup_examples, (DEFAULT_FFN_LAYER,), head_layer=DEFAULT_HEAD_LAYER, batch_size=args.batch_size
    )
    gold_cov_ffn, _ = golden_uncentered_covariance(
        adapter, fit.golden_examples, fit.golden_occurrences, DEFAULT_FFN_LAYER,
        token_mode="first", batch_size=args.batch_size,
    )
    gold_cov_head, _ = golden_uncentered_covariance(
        adapter, fit.golden_examples, fit.golden_occurrences, DEFAULT_HEAD_LAYER,
        token_mode="first", batch_size=args.batch_size,
    )

    fitted_patches = {}
    patch_receipts = {}
    for name, (kind, f_cfg, h_cfg) in specs.items():
        if kind == "ffn":
            d_ffn, meta = fit_ffn_finite_difference_kv(
                adapter, sup_rows, neg_ids, gold_cov_ffn, f_cfg,
                batch_size=args.batch_size, precomputed_state=base_state,
            )
            deltas = {f_cfg.layer: d_ffn}
        elif kind == "head":
            d_head, meta = fit_head_kv(
                adapter, sup_rows, neg_ids, gold_cov_head, h_cfg,
                batch_size=args.batch_size, precomputed_state=base_state,
            )
            deltas = {h_cfg.layer: d_head}
        else:
            deltas, meta = fit_sequential_ffn_then_head(
                adapter, sup_rows, neg_ids, fit.golden_examples, fit.golden_occurrences,
                f_cfg, h_cfg, golden_cov_ffn=gold_cov_ffn, precomputed_ffn_state=base_state,
                batch_size=args.batch_size,
            )
        patch_path = output / f"{name}.pt"
        receipt = save_lowrank_patch(patch_path, deltas)
        receipt["fit_meta"] = meta
        fitted_patches[name] = patch_path
        patch_receipts[name] = receipt

    # 4. Live PG 13.1 EXPLAIN Judge strictly on val_judge + golden (NEVER frozen_test)
    judge_reports = {}
    if not args.skip_live_judge:
        routes = {db: _route(Path(args.sports_runtime), db, args.timeout_ms) for db in ("baseball", "hockey")}
        routes["imdb"] = _route(Path(args.imdb_runtime), "imdb", args.timeout_ms)
        open_client = native_judge_clients(day1, routes, verify_live=True)
        judge = load_final_judge_data(day1, checkpoint=checkpoint, open_client=open_client, frozen=False)
        assert judge.role == "val_judge"

        judge_reports["price_baseline"] = judge.evaluate(None, batch_size=args.batch_size, patch_bytes=0)
        if args.day5_patch:
            d5_path = Path(args.day5_patch)
            d5_blob = torch.load(d5_path, map_location="cpu", weights_only=True)
            try:
                adapter.apply_delta(d5_blob["layer"], d5_blob["left"].double() @ d5_blob["right"].double())
                judge_reports["day5_original"] = judge.evaluate(
                    adapter.predict_cardinalities, batch_size=args.batch_size, patch_bytes=d5_path.stat().st_size,
                )
            finally:
                adapter.rollback()

        for name, patch_path in fitted_patches.items():
            # Verify round-trip reload from saved compact low-rank static artifact!
            reloaded_deltas = load_lowrank_patch(patch_path)
            try:
                for layer_name, delta in reloaded_deltas.items():
                    adapter.apply_delta(layer_name, delta)
                judge_reports[name] = judge.evaluate(
                    adapter.predict_cardinalities,
                    batch_size=args.batch_size,
                    patch_bytes=patch_path.stat().st_size,
                )
            finally:
                adapter.rollback()
            sq_p99 = judge_reports[name]["standalone_subquery"]["q_error"]["candidate"]["p99"]
            rt_pe99 = judge_reports[name]["root"]["p_error"]["candidate"]["p99"]
            gd = judge_reports[name]["golden"]
            print(
                f"[Live PG 13.1] {name:35s} | bytes={patch_path.stat().st_size:6d} "
                f"| val_sq_p99={sq_p99:6.2f} | val_rt_pe99={rt_pe99:.3f} "
                f"| golden_reg={gd['plan_regressions']}/700 r50={gd['safety']['p50_ratio']:.4f} "
                f"ok={gd['safety']['passed']}",
                flush=True,
            )

    checkpoint_sha_after = _file_sha256(checkpoint)
    if checkpoint_sha_after != checkpoint_sha_before:
        raise RuntimeError("official checkpoint changed during development verification")

    report = {
        "schema": 1,
        "scope": "development_only_val_judge_and_golden",
        "frozen_test_accessed": False,
        "manifest_sha256": fit.manifest_sha256,
        "checkpoint_sha256": checkpoint_sha_after,
        "official_checkpoint_unchanged": True,
        "elapsed_seconds": perf_counter() - started,
        "diagnostics": {
            "hockey_support": hockey_diag,
            "baseball_val_judge": baseball_diag,
        },
        "support_5fold_cv": cv_results,
        "patches": patch_receipts,
        "live_pg13_judge": judge_reports,
    }
    _atomic_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run development-only FD-KV surgery & live PG 13.1 verification.")
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sports-runtime", type=Path, default=None)
    parser.add_argument("--imdb-runtime", type=Path, default=None)
    parser.add_argument("--day5-patch", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--skip-live-judge", action="store_true")
    args = parser.parse_args(argv)
    run_dev_verification(args)


if __name__ == "__main__":
    main()
