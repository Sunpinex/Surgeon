"""Zero-backprop pre-fusion soft-nullspace multi-layer sequential surgery engine.

Pure deterministic linear-algebra surgery operating strictly through ``BaseCardAdapter``
forward hooks (``@torch.no_grad()``), with zero dependency on LLM agents, run scripts,
or PostgreSQL clients.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor

from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.core.honest_boundary import _SupportEvidence, evaluate_linear_editability
from wsp_card.core.nullspace_ops import (
    finite_difference_residual,
    kv_delta,
    soft_nullspace,
)


DEFAULT_HEAD_LAYER = "final_linear2"
MAX_PATCH_BYTES = 500_000


class InsufficientFitError(ValueError):
    """Raised when eligible support rows do not provide enough surgery evidence."""


@dataclass(frozen=True)
class PreFusionStageConfig:
    """Configuration for one pre-fusion high-dimensional zero-backprop surgery stage."""

    layer: str = "output"
    rank: int = 8
    lam_rel: float = 1e-3
    mu_rel: float = 0.30
    anchor_weight: float = 5.0
    error_threshold: float = 2.0
    clean_threshold: float = 0.3
    residual_clamp: float = 3.5
    use_soft_nullspace: bool = True
    depth_matched_c0: bool = True
    max_per_sign: int = 1200
    seed: int = 42
    # Stage-1 plan-critical tail weighting & bottom-up subgraph/width filtering
    width_weight_power: float = 0.0
    tail_weight_beta: float = 0.0
    tail_weight_power: float = 1.0
    tail_weight_tau: float = 1.5
    min_width: int | None = None
    max_width: int | None = None
    match_anchor_width: bool = False
    sign_filter: str | None = None
    subgraph_filter: tuple[str, ...] | None = None
    # Universal Stage-1 near-tie jitter suppression: deadzone + low-error normal protection in C0
    deadzone_threshold: float = 0.0
    low_error_c0_weight: float = 1.0


def default_price_plan_critical_stages() -> tuple[PreFusionStageConfig, ...]:
    """Bottom-up plan-critical weighted cascade: w=2,3 edges first -> full-width output."""
    return (
        PreFusionStageConfig(
            layer="linear",
            rank=16,
            lam_rel=1e-4,
            mu_rel=0.10,
            anchor_weight=5.0,
            error_threshold=1.5,
            clean_threshold=0.3,
            residual_clamp=6.5,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
            width_weight_power=2.0,
            tail_weight_beta=1.0,
            tail_weight_power=1.5,
            tail_weight_tau=1.5,
            min_width=2,
            max_width=3,
            match_anchor_width=True,
        ),
        PreFusionStageConfig(
            layer="output",
            rank=1,
            lam_rel=1e-4,
            mu_rel=0.08,
            anchor_weight=5.0,
            error_threshold=1.5,
            clean_threshold=0.3,
            residual_clamp=6.5,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
            width_weight_power=1.5,
            tail_weight_beta=1.0,
            tail_weight_power=1.0,
            tail_weight_tau=1.5,
        ),
    )


def default_price_stages() -> tuple[PreFusionStageConfig, ...]:
    """Locked two-stage pre-fusion recipe verified on same-db-xtable-r1 holdout."""
    return (
        PreFusionStageConfig(
            layer="linear",
            rank=16,
            lam_rel=1e-4,
            mu_rel=0.15,
            anchor_weight=5.0,
            error_threshold=1.5,
            clean_threshold=0.3,
            residual_clamp=3.5,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
        ),
        PreFusionStageConfig(
            layer="output",
            rank=1,
            lam_rel=1e-4,
            mu_rel=0.10,
            anchor_weight=5.0,
            error_threshold=1.5,
            clean_threshold=0.3,
            residual_clamp=3.5,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
        ),
    )


def default_alece_stages(*, plan_critical: bool = True) -> tuple[PreFusionStageConfig, ...]:
    """Three-stage zero-backprop pre-fusion + linear readout recipe for ALECE."""
    extra = (
        {"width_weight_power": 0.5, "tail_weight_beta": 1.0, "tail_weight_tau": 1.2}
        if plan_critical
        else {}
    )
    return (
        PreFusionStageConfig(
            layer="regressor.0",
            rank=16,
            lam_rel=1e-6,
            mu_rel=0.08,
            anchor_weight=8.0,
            error_threshold=0.5,
            clean_threshold=0.3,
            residual_clamp=6.0,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
            **extra,
        ),
        PreFusionStageConfig(
            layer="regressor.2",
            rank=16,
            lam_rel=1e-6,
            mu_rel=0.06,
            anchor_weight=8.0,
            error_threshold=0.5,
            clean_threshold=0.3,
            residual_clamp=6.0,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
            **extra,
        ),
        PreFusionStageConfig(
            layer="regressor.4",
            rank=1,
            lam_rel=1e-6,
            mu_rel=0.05,
            anchor_weight=8.0,
            error_threshold=0.5,
            clean_threshold=0.3,
            residual_clamp=6.0,
            use_soft_nullspace=True,
            depth_matched_c0=True,
            max_per_sign=2000,
            seed=42,
            **extra,
        ),
    )


def default_stages_for_adapter(
    adapter: BaseCardAdapter,
    *,
    plan_critical: bool = False,
) -> tuple[PreFusionStageConfig, ...]:
    """Resolve model-agnostic default surgery stages strictly via ``BaseCardAdapter``."""
    return tuple(
        PreFusionStageConfig(**spec)
        for spec in adapter.default_surgery_stage_specs(plan_critical=plan_critical)
    )


def default_mscn_stages() -> tuple[PreFusionStageConfig, ...]:
    """Verified two-stage pre-fusion recipe for MSCN (hidden_layer -> output, 0/500 Golden)."""
    return (
        PreFusionStageConfig(
            layer="hidden_layer",
            rank=16,
            lam_rel=1e-4,
            mu_rel=0.010,
            anchor_weight=2.0,
            error_threshold=0.5,
            deadzone_threshold=0.5,
            clean_threshold=0.5,
            low_error_c0_weight=0.0,
            residual_clamp=6.0,
            width_weight_power=0.3,
            tail_weight_beta=1.0,
            use_soft_nullspace=True,
            depth_matched_c0=False,
            max_per_sign=3000,
            seed=42,
        ),
        PreFusionStageConfig(
            layer="output",
            rank=1,
            lam_rel=1e-4,
            mu_rel=0.010,
            anchor_weight=2.0,
            error_threshold=0.5,
            deadzone_threshold=0.5,
            clean_threshold=0.5,
            low_error_c0_weight=0.0,
            residual_clamp=6.0,
            width_weight_power=0.3,
            tail_weight_beta=1.0,
            use_soft_nullspace=True,
            depth_matched_c0=False,
            max_per_sign=3000,
            seed=42,
        ),
    )


def _batches(items: Sequence, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def _row_truth(row) -> float:
    truth = getattr(row, "truth", None)
    if truth is not None:
        return float(truth)
    record = getattr(row, "record", None)
    if record is not None:
        return float(math.exp(float(record.true_log_card)))
    raise ValueError("support row must expose either 'truth' or 'record.true_log_card'")


def _row_width(row) -> int:
    table_count = getattr(row, "table_count", None)
    if table_count is not None:
        return max(1, int(table_count))
    record = getattr(row, "record", None)
    if record is not None:
        return max(1, int(record.num_joins) + 1)
    return 2


def _row_subgraph_sig(row) -> str:
    record = getattr(row, "record", None)
    return "" if record is None else str(record.join_subgraph_sig)


def _row_filter_cols_sig(row) -> str:
    record = getattr(row, "record", None)
    return "" if record is None else str(record.filter_cols_sig)


def compute_plan_critical_weights(
    widths: np.ndarray,
    residuals: np.ndarray,
    config: PreFusionStageConfig,
) -> np.ndarray:
    """Compute normalized plan-critical width & tail-magnitude weights omega_i."""
    if config.width_weight_power < 0 or config.tail_weight_beta < 0 or config.tail_weight_power < 0:
        raise ValueError("plan-critical weighting hyperparameters must be nonnegative")
    if config.width_weight_power == 0.0 and config.tail_weight_beta == 0.0:
        return np.ones(len(widths), dtype=np.float64)
    w_clamped = np.maximum(2.0, np.asarray(widths, dtype=np.float64))
    w_term = np.power(2.0 / w_clamped, config.width_weight_power)
    excess = np.maximum(0.0, np.abs(np.asarray(residuals, dtype=np.float64)) - config.tail_weight_tau)
    tail_term = np.power(1.0 + config.tail_weight_beta * excess, config.tail_weight_power)
    raw = w_term * tail_term
    mean_val = float(np.mean(raw)) if len(raw) else 1.0
    return raw / max(1e-12, mean_val)


@torch.no_grad()
def golden_uncentered_covariance(
    adapter: BaseCardAdapter,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    layer: str,
    *,
    token_mode: str = "first",
    batch_size: int = 128,
) -> tuple[Tensor, int]:
    """Compute weighted uncentered Golden input covariance C0 = K0 K0^T / N at layer."""
    if token_mode not in ("first", "all"):
        raise ValueError("token_mode must be 'first' or 'all'")
    if len(golden_examples) != len(golden_occurrences):
        raise ValueError("golden_examples and golden_occurrences must have the same length")
    scatter = None
    total = 0
    for start in range(0, len(golden_examples), batch_size):
        batch = golden_examples[start:start + batch_size]
        occ = golden_occurrences[start:start + batch_size]
        _, captures = adapter.forward_with_hooks(batch, (layer,))
        cap = captures[layer]
        inputs, mask = cap["input"], cap["valid_mask"]
        if inputs is None:
            raise ValueError(f"layer {layer!r} does not expose input activations")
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
    examples: Sequence,
    layers: tuple[str, ...],
    *,
    head_layer: str | None = DEFAULT_HEAD_LAYER,
    batch_size: int = 128,
) -> dict[str, dict[str, Tensor | None]]:
    """Capture token-0 (or 2D) inputs and outputs via BaseCardAdapter.forward_with_hooks."""
    unique_layers = tuple(dict.fromkeys((*layers, head_layer) if head_layer is not None else layers))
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
                inputs_acc[name].append(
                    inp.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                )
            outputs_acc[name].append(
                out.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            )
    result: dict = {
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
    examples: Sequence,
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


@torch.no_grad()
def _soft_nullspace_from_eigh(evals: Tensor, evecs: Tensor, lam: float) -> Tensor:
    """Exact λ(C0 + λI)⁻¹ from a cached eigendecomposition of symmetric PSD C0."""
    lam_f = float(lam)
    shrink = lam_f / (evals.clamp_min(0.0) + lam_f)
    proj = (evecs * shrink.unsqueeze(0)) @ evecs.mT
    return (proj + proj.mT) * 0.5


@torch.no_grad()
def _fast_tail_callable(
    adapter: BaseCardAdapter,
    layer: str,
    sample_output: Tensor,
    *,
    target_layer: str | None,
    batch_size: int,
):
    """Return a batched exact suffix forward callable if the adapter supports it, else None."""
    probe = adapter.tail_forward_from_layer(layer, sample_output[:1], target_layer=target_layer)
    if probe is None:
        return None

    chunk_sz = max(256, int(batch_size) * 8)

    def tail(probes: Tensor, _source_indices: Tensor) -> Tensor:
        out_parts = []
        n_total = int(probes.shape[0])
        for start in range(0, n_total, chunk_sz):
            res = adapter.tail_forward_from_layer(
                layer, probes[start : start + chunk_sz], target_layer=target_layer
            )
            assert res is not None
            out_parts.append(res.detach().double())
        return torch.cat(out_parts)

    return tail


@torch.no_grad()
def fit_pre_fusion_stage(
    adapter: BaseCardAdapter,
    rows: Sequence,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    config: PreFusionStageConfig,
    *,
    head_layer: str | None = None,
    batch_size: int = 128,
    golden_extra_weights: float = 1.0,
    stage_cache: dict | None = None,
) -> tuple[Tensor, dict]:
    """Fit one pre-fusion high-dimensional linear delta with zero backpropagation.

    Uses two-sided finite-difference residual recovery with curvature filtering and
    depth-matched uncentered Golden soft-nullspace KV injection. Works identically on
    PRICE pre-fusion layers (``filter_encoder.output``, ``linear``, ``output``) and
    MSCN layers (``hidden_layer``, ``output``).
    """
    if not rows:
        raise InsufficientFitError("support split is empty")
    targets = adapter.get_surgical_targets()
    if config.layer not in targets:
        raise ValueError(f"surgical target {config.layer!r} is not exposed by adapter")
    if head_layer is None:
        head_layer = adapter.default_head_layer()

    examples = [row.example for row in rows]
    if stage_cache is not None and "state" in stage_cache:
        state = stage_cache["state"]
    else:
        state = capture_layer_state(adapter, examples, (config.layer,), head_layer=head_layer, batch_size=batch_size)
        if stage_cache is not None:
            stage_cache["state"] = state
    device = targets[config.layer].weight.device
    keys_all = state[config.layer]["input"].to(device=device, dtype=torch.float64)
    outputs_all = state[config.layer]["output"].to(device=device, dtype=torch.float64)
    log_pred = state["_log_pred"]
    truth_cards = np.asarray([_row_truth(row) for row in rows], dtype=np.float64)
    true_logs = np.log(np.maximum(1.0, truth_cards))
    residuals = log_pred - true_logs
    widths = np.asarray([_row_width(row) for row in rows], dtype=np.int64)

    eligible_bad_mask = np.ones(len(rows), dtype=bool)
    if config.min_width is not None:
        eligible_bad_mask &= widths >= config.min_width
    if config.max_width is not None:
        eligible_bad_mask &= widths <= config.max_width
    if config.subgraph_filter is not None:
        allowed_sigs = set(config.subgraph_filter)
        sig_mask = np.asarray([_row_subgraph_sig(row) in allowed_sigs for row in rows], dtype=bool)
        eligible_bad_mask &= sig_mask

    if config.sign_filter not in (None, "over", "under"):
        raise ValueError("sign_filter must be None, 'over', or 'under'")

    effective_err_th = max(float(config.error_threshold), float(config.deadzone_threshold))
    effective_clean_th = max(float(config.clean_threshold), float(config.deadzone_threshold))

    over_idx = (
        np.where(eligible_bad_mask & (residuals > effective_err_th))[0]
        if config.sign_filter in (None, "over")
        else np.empty(0, dtype=np.int64)
    )
    under_idx = (
        np.where(eligible_bad_mask & (residuals < -effective_err_th))[0]
        if config.sign_filter in (None, "under")
        else np.empty(0, dtype=np.int64)
    )
    all_clean_idx = np.where(np.abs(residuals) < effective_clean_th)[0]
    if config.match_anchor_width and (config.min_width is not None or config.max_width is not None):
        width_mask = np.ones(len(rows), dtype=bool)
        if config.min_width is not None:
            width_mask &= widths >= config.min_width
        if config.max_width is not None:
            width_mask &= widths <= config.max_width
        matched_clean = np.where(width_mask & (np.abs(residuals) < effective_clean_th))[0]
        clean_idx = matched_clean if len(matched_clean) > 0 else all_clean_idx
    else:
        clean_idx = all_clean_idx

    if len(over_idx) + len(under_idx) == 0:
        raise InsufficientFitError("support split has no high-error rows for pre-fusion surgery")

    rng = np.random.default_rng(config.seed)
    chosen_parts = []
    if len(over_idx):
        chosen_parts.append(rng.choice(over_idx, size=min(config.max_per_sign, len(over_idx)), replace=False))
    if len(under_idx):
        chosen_parts.append(rng.choice(under_idx, size=min(config.max_per_sign, len(under_idx)), replace=False))
    sel_bad = np.sort(np.concatenate(chosen_parts))

    sel_weights = compute_plan_critical_weights(widths[sel_bad], residuals[sel_bad], config)
    sel_sqrt_w = torch.as_tensor(np.sqrt(sel_weights), dtype=torch.float64, device=device)

    d_out = int(outputs_all.shape[1])
    if d_out == 1:
        directions = torch.ones((1, 1), dtype=torch.float64, device=device)
    else:
        anchor_mean = (
            outputs_all[clean_idx].mean(dim=0, keepdim=True)
            if len(clean_idx)
            else outputs_all.mean(dim=0, keepdim=True)
        )
        diff = (outputs_all[sel_bad] - anchor_mean) * sel_sqrt_w.unsqueeze(1)
        _, _, vh = torch.linalg.svd(diff, full_matrices=False)
        eff_rank = max(1, min(config.rank, int(vh.shape[0]), d_out))
        directions = vh[:eff_rank].T.contiguous()

    native_target = adapter.native_readout_target(truth_cards, head_layer)
    fd_key = (
        config.layer,
        effective_err_th,
        effective_clean_th,
        config.rank,
        config.residual_clamp,
        config.max_per_sign,
        config.seed,
        config.width_weight_power,
        config.tail_weight_beta,
        config.tail_weight_power,
        config.tail_weight_tau,
        config.min_width,
        config.max_width,
        config.sign_filter,
        config.subgraph_filter,
    )
    fd_cache = stage_cache.setdefault("fd_cache", {}) if stage_cache is not None else None
    if fd_cache is not None and fd_key in fd_cache:
        r_bad, valid_mask, fd_step = fd_cache[fd_key]
        r_bad = r_bad.to(device=device, dtype=torch.float64)
    else:
        if native_target is not None:
            native_pred = state[head_layer]["output"][:, 0].to(device=device, dtype=torch.float64)
            native_truth = torch.tensor(native_target, dtype=torch.float64, device=device)
            desired_bad = (native_truth[sel_bad] - native_pred[sel_bad]).clamp(
                -config.residual_clamp, config.residual_clamp
            )
            tail_fn = _fast_tail_callable(
                adapter, config.layer, outputs_all[sel_bad], target_layer=head_layer, batch_size=batch_size
            )
            if tail_fn is None:
                tail_fn = _native_tail_callable(
                    adapter, [examples[int(i)] for i in sel_bad], config.layer, head_layer, batch_size
                )
        else:
            desired_bad = torch.tensor(true_logs[sel_bad] - log_pred[sel_bad], dtype=torch.float64, device=device).clamp(
                -config.residual_clamp, config.residual_clamp
            )
            tail_fn = _fast_tail_callable(
                adapter, config.layer, outputs_all[sel_bad], target_layer=None, batch_size=batch_size
            )
            if tail_fn is None:
                def tail_fn(probes: Tensor, source_indices: Tensor) -> Tensor:
                    scores = []
                    offset = 0
                    bad_examples = [examples[int(i)] for i in sel_bad]
                    for indices in _batches(source_indices.tolist(), batch_size):
                        rep = probes[offset:offset + len(indices)]

                        def hook(values: Tensor, r=rep):
                            if values.ndim == 3:
                                patched = values.clone()
                                patched[:, 0] = r.to(values)
                                return patched
                            return r.to(values)

                        preds, _ = adapter.forward_with_hooks(
                            [bad_examples[i] for i in indices], (), {config.layer: hook}
                        )
                        scores.append(torch.as_tensor(preds, dtype=torch.float64, device=device))
                        offset += len(indices)
                    return torch.cat(scores)

        if config.layer == head_layer and native_target is not None:
            r_bad = desired_bad.unsqueeze(0)
            valid_mask = np.ones(len(sel_bad), dtype=bool)
            fd_step = 0.0
        else:
            fd_res = finite_difference_residual(outputs_all[sel_bad], directions, desired_bad, tail_fn)
            valid_mask = fd_res.valid_samples.cpu().numpy()
            if not valid_mask.any():
                raise InsufficientFitError("no pre-fusion samples survived curvature filtering")
            r_bad = fd_res.residual[:, valid_mask].to(device=device, dtype=torch.float64)
            fd_step = float(fd_res.step_size)
        if fd_cache is not None:
            fd_cache[fd_key] = (r_bad.detach().cpu(), valid_mask.copy(), fd_step)

    valid_bad = sel_bad[valid_mask]
    valid_weights = compute_plan_critical_weights(widths[valid_bad], residuals[valid_bad], config)
    valid_sqrt_w = torch.as_tensor(np.sqrt(valid_weights), dtype=torch.float64, device=device)
    k_edit = keys_all[valid_bad].T * valid_sqrt_w.unsqueeze(0)
    r_edit = r_bad * valid_sqrt_w.unsqueeze(0)
    if config.anchor_weight > 0 and len(clean_idx) > 0:
        k_anchor = keys_all[clean_idx].T * math.sqrt(config.anchor_weight)
        r_anchor = torch.zeros((d_out, len(clean_idx)), dtype=torch.float64, device=device)
        k_total = torch.cat([k_edit, k_anchor], dim=1)
        r_total = torch.cat([r_edit, r_anchor], dim=1)
    else:
        k_total, r_total = k_edit, r_edit

    d_in = int(keys_all.shape[1])
    if config.use_soft_nullspace:
        if stage_cache is not None and "c0_gold" in stage_cache:
            c0_gold, n_gold = stage_cache["c0_gold"]
            c0_gold = c0_gold.to(device=device, dtype=torch.float64)
        else:
            c0_gold, n_gold = golden_uncentered_covariance(
                adapter, golden_examples, golden_occurrences, config.layer, batch_size=batch_size
            )
            c0_gold = c0_gold.to(device=device, dtype=torch.float64)
            if stage_cache is not None:
                stage_cache["c0_gold"] = (c0_gold.detach().cpu(), int(n_gold))
        c0_key = (
            config.layer,
            bool(config.depth_matched_c0),
            float(config.low_error_c0_weight),
            effective_clean_th,
            float(golden_extra_weights),
        )
        eigh_cache = stage_cache.setdefault("eigh_cache", {}) if stage_cache is not None else None
        if eigh_cache is not None and c0_key in eigh_cache:
            evals, evecs, mean_diag = eigh_cache[c0_key]
            lam = max(1e-10, config.lam_rel * mean_diag)
            projection = _soft_nullspace_from_eigh(
                evals.to(device=device, dtype=torch.float64),
                evecs.to(device=device, dtype=torch.float64),
                lam,
            )
        else:
            if config.depth_matched_c0 and len(clean_idx) > 0 and config.low_error_c0_weight > 0:
                x_clean = keys_all[clean_idx]
                n_clean = float(len(clean_idx)) * float(config.low_error_c0_weight)
                w_gold = float(n_gold) * float(golden_extra_weights)
                c0 = (c0_gold * w_gold + float(config.low_error_c0_weight) * (x_clean.T @ x_clean)) / (w_gold + n_clean)
            else:
                c0 = c0_gold
            mean_diag = max(1e-12, float(torch.mean(torch.diag(c0)).item()))
            lam = max(1e-10, config.lam_rel * mean_diag)
            if eigh_cache is not None:
                c0_sym = 0.5 * (c0 + c0.mT)
                evals, evecs = torch.linalg.eigh(c0_sym)
                eigh_cache[c0_key] = (evals.detach().cpu(), evecs.detach().cpu(), mean_diag)
                projection = _soft_nullspace_from_eigh(evals, evecs, lam)
            else:
                projection = soft_nullspace(c0, lam)
    else:
        lam = 0.0
        projection = torch.eye(d_in, dtype=torch.float64, device=device)

    projected_trace = max(1e-12, float((projection @ k_total).square().sum().item()))
    mu = projected_trace * config.mu_rel
    delta = kv_delta(k_total, r_total, projection, mu)
    meta = {
        "layer": config.layer,
        "config": asdict(config),
        "selected_bad": int(len(sel_bad)),
        "valid_fd_samples": int(len(valid_bad)),
        "clean_anchors": int(len(clean_idx)),
        "width_counts_valid": {
            int(w): int(c) for w, c in zip(*np.unique(widths[valid_bad], return_counts=True), strict=True)
        },
        "weight_min_max": [float(np.min(valid_weights)), float(np.max(valid_weights))],
        "fd_step_size": fd_step,
        "lam": lam,
        "projected_gram_trace": projected_trace,
        "mu": mu,
        "delta_fro": float(torch.linalg.norm(delta).item()),
    }
    return delta, meta


@torch.no_grad()
def fit_pre_fusion_sequential(
    adapter: BaseCardAdapter,
    rows: Sequence,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    stage_configs: Sequence[PreFusionStageConfig],
    *,
    head_layer: str | None = None,
    batch_size: int = 128,
    golden_extra_weights: float = 1.0,
    stage0_cache: dict | None = None,
) -> tuple[dict[str, Tensor], list[dict]]:
    """Sequentially fit 1..N pre-fusion linear layers; always rolls back before returning."""
    if not stage_configs:
        raise ValueError("at least one PreFusionStageConfig is required")
    deltas: dict[str, Tensor] = {}
    metas: list[dict] = []
    try:
        for idx, cfg in enumerate(stage_configs):
            try:
                delta, meta = fit_pre_fusion_stage(
                    adapter,
                    rows,
                    golden_examples,
                    golden_occurrences,
                    cfg,
                    head_layer=head_layer,
                    batch_size=batch_size,
                    golden_extra_weights=golden_extra_weights,
                    stage_cache=stage0_cache if idx == 0 else None,
                )
            except InsufficientFitError as exc:
                if idx > 0 and "no high-error rows" in str(exc):
                    metas.append({
                        "layer": cfg.layer,
                        "config": asdict(cfg),
                        "skipped_reason": "resolved_by_previous_stage",
                    })
                    break
                raise
            delta_cpu = delta.detach().cpu()
            deltas[cfg.layer] = delta_cpu if cfg.layer not in deltas else (deltas[cfg.layer] + delta_cpu)
            metas.append(meta)
            adapter.apply_delta(cfg.layer, delta)
    finally:
        adapter.rollback()
    return deltas, metas


def factorize_lowrank_patch(deltas: dict[str, Tensor], *, max_rank: int = 16) -> tuple[dict, bytes]:
    """Factorize layer deltas into a compact float32 low-rank payload (< 500 KB)."""
    if not deltas:
        raise ValueError("at least one layer delta is required for low-rank serialization")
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
    if not 0 < len(raw) < MAX_PATCH_BYTES:
        raise ValueError(f"serialized patch bytes ({len(raw)}) exceed static limit {MAX_PATCH_BYTES}")
    return payload, raw


def reconstruct_lowrank_deltas(payload: dict) -> dict[str, Tensor]:
    """Reconstruct dense float64 delta matrices from a serialized low-rank payload dict."""
    if payload.get("schema") != 2 or not isinstance(payload.get("layers"), dict):
        raise ValueError("unsupported multi-layer low-rank patch schema")
    return {
        layer: spec["left"].double() @ spec["right"].double()
        for layer, spec in payload["layers"].items()
    }


def save_lowrank_patch(
    path: Path,
    deltas: dict[str, Tensor],
    *,
    max_rank: int = 16,
    immutable: bool = False,
) -> dict:
    """Serialize low-rank deltas to disk and return byte-size, rank, and SHA-256 receipt."""
    payload, raw = factorize_lowrank_patch(deltas, max_rank=max_rank)
    path = Path(path)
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
    """Load a schema-2 compact low-rank static patch into dense float64 layer deltas."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    return reconstruct_lowrank_deltas(payload)


@torch.no_grad()
def summarize_subgraph_pathology(
    adapter: BaseCardAdapter,
    rows: Sequence,
    *,
    candidate_layers: Sequence[str] | None = None,
    head_layer: str | None = None,
    error_threshold: float = 1.5,
    batch_size: int = 128,
    min_width: int = 2,
) -> list[dict]:
    """Summarize support residuals, active-dimension collisions, and linear editability by (width, subgraph)."""
    if not rows:
        return []
    targets = adapter.get_surgical_targets()
    resolved_head = head_layer if head_layer is not None else adapter.default_head_layer()
    if candidate_layers is None:
        layers = tuple(name for name in adapter.default_diagnostic_layers() if name in targets)
        if not layers:
            layers = tuple(targets.keys())
    else:
        layers = tuple(dict.fromkeys(candidate_layers))

    examples = [row.example for row in rows]
    state = capture_layer_state(adapter, examples, layers, head_layer=resolved_head, batch_size=batch_size)
    log_preds = state["_log_pred"]
    records = [row.record for row in rows]
    uids = [rec.uid for rec in records]
    pred_by_uid = {uid: float(val) for uid, val in zip(uids, log_preds, strict=True)}
    layouts_raw = [getattr(row, "layout", None) for row in rows]
    layouts = (
        dict(zip(uids, layouts_raw, strict=True))
        if all(isinstance(layout, str) and layout for layout in layouts_raw)
        else None
    )
    evidence = _SupportEvidence(records, pred_by_uid, layouts)
    clean_uids = [rec.uid for rec in evidence.clean]
    layer_inputs = {
        layer: dict(zip(uids, state[layer]["input"], strict=True))
        for layer in layers
        if state[layer]["input"] is not None
    }

    grouped: dict[tuple[int, str, str], list[int]] = {}
    for idx, row in enumerate(rows):
        width = _row_width(row)
        if width < min_width:
            continue
        key = (width, _row_subgraph_sig(row), _row_filter_cols_sig(row))
        grouped.setdefault(key, []).append(idx)

    summaries: list[dict] = []
    for (width, sub_sig, flt_sig), indices in grouped.items():
        group_uids = [uids[i] for i in indices]
        errs = np.asarray([evidence.error[u] for u in group_uids], dtype=np.float64)
        q_vals = np.exp(np.abs(errs))
        high_uids = [u for u in group_uids if abs(evidence.error[u]) > error_threshold]
        over_n = int(np.sum(errs > error_threshold))
        under_n = int(np.sum(errs < -error_threshold))
        if over_n == 0 and under_n == 0:
            sign_dom = "clean"
        elif over_n > 0 and under_n == 0:
            sign_dom = "over"
        elif under_n > 0 and over_n == 0:
            sign_dom = "under"
        else:
            sign_dom = "mixed"

        colliding = sum(1 for u in high_uids if evidence.active_collides(u)) if high_uids else 0
        iii_active = float(colliding / len(high_uids)) if high_uids else 0.0

        editability = {}
        if high_uids and clean_uids and layer_inputs:
            editability = evaluate_linear_editability(layer_inputs, evidence.error, high_uids, clean_uids)

        summaries.append({
            "width": int(width),
            "join_subgraph_sig": sub_sig,
            "filter_cols_sig": flt_sig,
            "n": int(len(indices)),
            "high_error_count": int(len(high_uids)),
            "over_count": over_n,
            "under_count": under_n,
            "sign_dominant": sign_dom,
            "mean_log_err": float(np.mean(errs)),
            "std_log_err": float(np.std(errs)),
            "q_p50": float(np.percentile(q_vals, 50)),
            "q_p95": float(np.percentile(q_vals, 95)),
            "q_p99": float(np.percentile(q_vals, 99)),
            "q_max": float(np.max(q_vals)),
            "active_collision_iii": iii_active,
            "linear_editability": editability,
        })

    summaries.sort(key=lambda item: (-item["q_p95"], item["width"], item["join_subgraph_sig"]))
    return summaries


@dataclass(frozen=True)
class RouteAndUnfoldConfig:
    """Three/four-stage zero-backprop Pre-Fusion Routing + Post-Fusion Nullspace Unfolding.

    Breaks non-monotonic folding ceilings in fusion MLPs (e.g., PRICE's 3-dim -> 1024-dim
    final_linear1 -> ReLU -> final_linear2):
      1. Stage 1 (upstream pre-fusion layer, e.g. ``linear``): weighted two-sided FD routing
         directly toward ``output`` scalar space (monotonic ELU->output, zero folding peak).
      2. Stage 2 (pre-fusion readout, e.g. ``output``): exact analytic residual routing into
         the Golden-orthogonal region of the post-fusion ReLU layer.
      3. Stage 3 (post-fusion readout, e.g. ``final_linear2``): exact analytic closed-form KV
         unfolding strictly inside the 1024-D Golden soft nullspace, with optional Golden RMS cap.
      4. Stage 4 (optional polish on ``output``): fine-tunes remaining multi-width residuals
         through the now-unfolded monotonic fusion head.
    """

    upstream_layer: str = "linear"
    routing_layer: str = "output"
    unfold_layer: str = DEFAULT_HEAD_LAYER
    upstream_rank: int = 16
    alpha_route: float = -3.5
    lam_pre: float = 1e-5
    mu_pre: float = 0.20
    lam_unfold: float = 1e-5
    mu_unfold: float = 0.05
    anchor_weight_pre: float = 5.0
    anchor_weight_unfold: float = 10.0
    error_threshold: float = 1.2
    clean_threshold: float = 0.3
    residual_clamp: float = 6.5
    unfold_residual_clamp: float = 7.5
    width_weight_power: float = 0.5
    tail_weight_beta: float = 0.5
    tail_weight_power: float = 1.0
    tail_weight_tau: float = 1.2
    max_per_sign: int = 2000
    seed: int = 42
    min_width: int | None = None
    max_width: int | None = None
    subgraph_filter: tuple[str, ...] | None = None
    sign_filter: str | None = None
    unfold_golden_rms_cap: float | None = None
    enable_polish: bool = True
    polish_mu_rel: float = 0.10
    polish_error_threshold: float = 0.8
    polish_anchor_weight: float = 8.0


@torch.no_grad()
def fit_route_and_unfold(
    adapter: BaseCardAdapter,
    rows: Sequence,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    config: RouteAndUnfoldConfig = RouteAndUnfoldConfig(),
    *,
    batch_size: int = 128,
    golden_extra_weights: float = 1.0,
    route_cache: dict | None = None,
) -> tuple[dict[str, Tensor], dict]:
    """Zero-backprop Pre-Fusion Routing + Post-Fusion Nullspace Unfolding (+ optional polish).

    Always rolls back ``adapter`` before returning compact layer deltas and audit metadata.
    """
    if not rows:
        raise InsufficientFitError("support split is empty")
    targets = adapter.get_surgical_targets()
    for needed in (config.upstream_layer, config.routing_layer, config.unfold_layer):
        if needed not in targets:
            raise ValueError(f"surgical target {needed!r} is not exposed by adapter")

    device = targets[config.upstream_layer].weight.device
    examples = [row.example for row in rows]
    truth_cards = np.asarray([_row_truth(row) for row in rows], dtype=np.float64)
    true_logs = np.log(np.maximum(1.0, truth_cards))
    widths = np.asarray([_row_width(row) for row in rows], dtype=np.int64)

    deltas: dict[str, Tensor] = {}
    stage_metas: dict[str, dict] = {}
    w_cfg = PreFusionStageConfig(
        width_weight_power=config.width_weight_power,
        tail_weight_beta=config.tail_weight_beta,
        tail_weight_power=config.tail_weight_power,
        tail_weight_tau=config.tail_weight_tau,
    )

    try:
        # ---- Baseline capture ----
        if route_cache is not None and "state1" in route_cache:
            state1 = route_cache["state1"]
        else:
            state1 = capture_layer_state(
                adapter,
                examples,
                (config.upstream_layer, config.routing_layer),
                head_layer=config.unfold_layer,
                batch_size=batch_size,
            )
            if route_cache is not None:
                route_cache["state1"] = state1
        base_log_pred = state1["_log_pred"]
        res1 = base_log_pred - true_logs

        eligible_mask = np.ones(len(rows), dtype=bool)
        if config.min_width is not None:
            eligible_mask &= widths >= config.min_width
        if config.max_width is not None:
            eligible_mask &= widths <= config.max_width
        if config.subgraph_filter is not None:
            allowed_sigs = set(config.subgraph_filter)
            eligible_mask &= np.asarray([_row_subgraph_sig(r) in allowed_sigs for r in rows], dtype=bool)
        if config.sign_filter not in (None, "over", "under"):
            raise ValueError("sign_filter must be None, 'over', or 'under'")

        over_idx = (
            np.where(eligible_mask & (res1 > config.error_threshold))[0]
            if config.sign_filter in (None, "over")
            else np.empty(0, dtype=np.int64)
        )
        under_idx = (
            np.where(eligible_mask & (res1 < -config.error_threshold))[0]
            if config.sign_filter in (None, "under")
            else np.empty(0, dtype=np.int64)
        )
        cln_idx = np.where(np.abs(res1) < config.clean_threshold)[0]
        if len(over_idx) + len(under_idx) == 0:
            raise InsufficientFitError("support split has no high-error rows for route-and-unfold surgery")

        rng = np.random.default_rng(config.seed)
        parts = []
        if len(over_idx):
            parts.append(rng.choice(over_idx, size=min(config.max_per_sign, len(over_idx)), replace=False))
        if len(under_idx):
            parts.append(rng.choice(under_idx, size=min(config.max_per_sign, len(under_idx)), replace=False))
        sel_bad = np.sort(np.concatenate(parts))

        sw1 = torch.as_tensor(
            np.sqrt(compute_plan_critical_weights(widths[sel_bad], res1[sel_bad], w_cfg)),
            dtype=torch.float64,
            device=device,
        )
        k_up = state1[config.upstream_layer]["input"].to(device=device, dtype=torch.float64)
        h_up = state1[config.upstream_layer]["output"].to(device=device, dtype=torch.float64)
        base_route_out = state1[config.routing_layer]["output"][:, 0].to(device=device, dtype=torch.float64)
        d_up_out = int(h_up.shape[1])

        # ---- Stage 1: Upstream pre-fusion routing -> routing_layer scalar ----
        fd1_key = (
            config.upstream_layer,
            config.routing_layer,
            config.upstream_rank,
            config.error_threshold,
            config.clean_threshold,
            config.residual_clamp,
            config.max_per_sign,
            config.seed,
            config.width_weight_power,
            config.tail_weight_beta,
            config.tail_weight_power,
            config.tail_weight_tau,
        )
        fd1_cache = route_cache.setdefault("fd1_unit_cache", {}) if route_cache is not None else None
        if fd1_cache is not None and fd1_key in fd1_cache:
            r_up_unit, vm1 = fd1_cache[fd1_key]
            r_up_bad = (r_up_unit.to(device=device, dtype=torch.float64)) * float(config.alpha_route)
        else:
            anchor_mean = (
                h_up[cln_idx].mean(dim=0, keepdim=True) if len(cln_idx) else h_up.mean(dim=0, keepdim=True)
            )
            diff1 = (h_up[sel_bad] - anchor_mean) * sw1.unsqueeze(1)
            _, _, vh = torch.linalg.svd(diff1, full_matrices=False)
            eff_rank = max(1, min(config.upstream_rank, int(vh.shape[0]), d_up_out))
            dirs = vh[:eff_rank].T.contiguous()

            desired_unit = torch.tensor(
                np.clip(true_logs[sel_bad] - base_log_pred[sel_bad], -config.residual_clamp, config.residual_clamp),
                dtype=torch.float64,
                device=device,
            )
            bad_examples = [examples[int(i)] for i in sel_bad]

            def tail_to_routing(probes: Tensor, source_indices: Tensor) -> Tensor:
                scores = []
                offset = 0
                for indices in _batches(source_indices.tolist(), batch_size):
                    rep = probes[offset:offset + len(indices)]

                    def hook(values: Tensor, r=rep):
                        if values.ndim == 3:
                            patched = values.clone()
                            patched[:, 0] = r.to(values)
                            return patched
                        return r.to(values)

                    _, caps = adapter.forward_with_hooks(
                        [bad_examples[i] for i in indices],
                        (config.routing_layer,),
                        {config.upstream_layer: hook},
                    )
                    out_t = caps[config.routing_layer]["output"]
                    scores.append((out_t[:, 0, 0] if out_t.ndim == 3 else out_t[:, 0]).detach().double())
                    offset += len(indices)
                return torch.cat(scores)

            fd1 = finite_difference_residual(h_up[sel_bad], dirs, desired_unit, tail_to_routing)
            vm1 = fd1.valid_samples.cpu().numpy()
            if not vm1.any():
                raise InsufficientFitError("no upstream routing samples survived curvature filtering")
            r_up_unit = fd1.residual[:, vm1].to(device=device, dtype=torch.float64)
            if fd1_cache is not None:
                fd1_cache[fd1_key] = (r_up_unit.detach().cpu(), vm1.copy())
            r_up_bad = r_up_unit * float(config.alpha_route)
        vbad1 = sel_bad[vm1]
        vsw1 = torch.as_tensor(
            np.sqrt(compute_plan_critical_weights(widths[vbad1], res1[vbad1], w_cfg)),
            dtype=torch.float64,
            device=device,
        )
        k_edit1 = k_up[vbad1].T * vsw1.unsqueeze(0)
        r_edit1 = r_up_bad * vsw1.unsqueeze(0)
        if config.anchor_weight_pre > 0 and len(cln_idx) > 0:
            k_tot1 = torch.cat([k_edit1, k_up[cln_idx].T * math.sqrt(config.anchor_weight_pre)], dim=1)
            r_tot1 = torch.cat([r_edit1, torch.zeros((d_up_out, len(cln_idx)), dtype=torch.float64, device=device)], dim=1)
        else:
            k_tot1, r_tot1 = k_edit1, r_edit1

        if route_cache is not None and "c0_1g" in route_cache:
            c0_1g, n0_1 = route_cache["c0_1g"]
            c0_1g = c0_1g.to(device=device, dtype=torch.float64)
        else:
            c0_1g, n0_1 = golden_uncentered_covariance(
                adapter, golden_examples, golden_occurrences, config.upstream_layer, batch_size=batch_size
            )
            c0_1g = c0_1g.to(device=device, dtype=torch.float64)
            if route_cache is not None:
                route_cache["c0_1g"] = (c0_1g.detach().cpu(), int(n0_1))
        if len(cln_idx) > 0:
            w_g1 = float(n0_1) * float(golden_extra_weights)
            c0_1 = (c0_1g * w_g1 + k_up[cln_idx].T @ k_up[cln_idx]) / (w_g1 + float(len(cln_idx)))
        else:
            c0_1 = c0_1g
        lam1 = max(1e-10, config.lam_pre * max(1e-12, float(torch.mean(torch.diag(c0_1)).item())))
        p1 = soft_nullspace(c0_1, lam1)
        mu1 = max(1e-12, float((p1 @ k_tot1).square().sum().item())) * config.mu_pre
        d_up = kv_delta(k_tot1, r_tot1, p1, mu1)
        deltas[config.upstream_layer] = d_up.detach().cpu()
        adapter.apply_delta(config.upstream_layer, d_up)
        stage_metas["stage1_upstream_route"] = {
            "layer": config.upstream_layer,
            "valid_fd_samples": int(len(vbad1)),
            "delta_fro": float(torch.linalg.norm(d_up).item()),
        }

        # ---- Stage 2: Exact analytic residual routing on routing_layer (e.g. output 1x512) ----
        state2 = capture_layer_state(
            adapter, examples, (config.routing_layer,), head_layer=config.unfold_layer, batch_size=batch_size
        )
        cur_route_out = state2[config.routing_layer]["output"][:, 0].to(device=device, dtype=torch.float64)
        target_route_all = base_route_out + torch.tensor(
            config.alpha_route * np.clip(true_logs - base_log_pred, -config.residual_clamp, config.residual_clamp),
            dtype=torch.float64,
            device=device,
        )
        rem_route_bad = (target_route_all[sel_bad] - cur_route_out[sel_bad]).unsqueeze(0)
        k_rt = state2[config.routing_layer]["input"].to(device=device, dtype=torch.float64)
        k_edit2 = k_rt[sel_bad].T * sw1.unsqueeze(0)
        r_edit2 = rem_route_bad * sw1.unsqueeze(0)
        if config.anchor_weight_pre > 0 and len(cln_idx) > 0:
            k_tot2 = torch.cat([k_edit2, k_rt[cln_idx].T * math.sqrt(config.anchor_weight_pre)], dim=1)
            r_tot2 = torch.cat([r_edit2, torch.zeros((1, len(cln_idx)), dtype=torch.float64, device=device)], dim=1)
        else:
            k_tot2, r_tot2 = k_edit2, r_edit2

        c0_2g, n0_2 = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, config.routing_layer, batch_size=batch_size
        )
        c0_2g = c0_2g.to(device=device, dtype=torch.float64)
        if len(cln_idx) > 0:
            w_g2 = float(n0_2) * float(golden_extra_weights)
            c0_2 = (c0_2g * w_g2 + k_rt[cln_idx].T @ k_rt[cln_idx]) / (w_g2 + float(len(cln_idx)))
        else:
            c0_2 = c0_2g
        lam2 = max(1e-10, config.lam_pre * max(1e-12, float(torch.mean(torch.diag(c0_2)).item())))
        p2 = soft_nullspace(c0_2, lam2)
        mu2 = max(1e-12, float((p2 @ k_tot2).square().sum().item())) * (config.mu_pre * 0.7)
        d_rt = kv_delta(k_tot2, r_tot2, p2, mu2)
        deltas[config.routing_layer] = d_rt.detach().cpu()
        adapter.apply_delta(config.routing_layer, d_rt)
        stage_metas["stage2_readout_route"] = {
            "layer": config.routing_layer,
            "selected_bad": int(len(sel_bad)),
            "delta_fro": float(torch.linalg.norm(d_rt).item()),
        }

        # ---- Stage 3: Exact analytic nullspace unfolding on unfold_layer (e.g. final_linear2 1x1024) ----
        state3 = capture_layer_state(
            adapter, examples, (config.unfold_layer,), head_layer=config.unfold_layer, batch_size=batch_size
        )
        k_uf = state3[config.unfold_layer]["input"].to(device=device, dtype=torch.float64)
        res3 = state3["_log_pred"] - true_logs
        bad3 = np.where(eligible_mask & ((np.abs(res1) > config.error_threshold) | (np.abs(res3) > 0.6)))[0]
        if len(bad3) == 0:
            bad3 = sel_bad
        sw3 = torch.as_tensor(
            np.sqrt(compute_plan_critical_weights(widths[bad3], res1[bad3], w_cfg)),
            dtype=torch.float64,
            device=device,
        )
        native_uf = adapter.native_readout_target(truth_cards, config.unfold_layer)
        if native_uf is not None:
            nat_pred = state3[config.unfold_layer]["output"][:, 0].to(device=device, dtype=torch.float64)
            nat_truth = torch.tensor(native_uf, dtype=torch.float64, device=device)
            r_uf_bad = (nat_truth[bad3] - nat_pred[bad3]).clamp(
                -config.unfold_residual_clamp, config.unfold_residual_clamp
            ).unsqueeze(0)
        else:
            r_uf_bad = torch.tensor(
                np.clip(true_logs[bad3] - state3["_log_pred"][bad3], -config.unfold_residual_clamp, config.unfold_residual_clamp),
                dtype=torch.float64,
                device=device,
            ).unsqueeze(0)

        k_edit3 = k_uf[bad3].T * sw3.unsqueeze(0)
        r_edit3 = r_uf_bad * sw3.unsqueeze(0)
        if config.anchor_weight_unfold > 0 and len(cln_idx) > 0:
            k_tot3 = torch.cat([k_edit3, k_uf[cln_idx].T * math.sqrt(config.anchor_weight_unfold)], dim=1)
            r_tot3 = torch.cat([r_edit3, torch.zeros((1, len(cln_idx)), dtype=torch.float64, device=device)], dim=1)
        else:
            k_tot3, r_tot3 = k_edit3, r_edit3

        c0_3g, n0_3 = golden_uncentered_covariance(
            adapter, golden_examples, golden_occurrences, config.unfold_layer, batch_size=batch_size
        )
        c0_3g = c0_3g.to(device=device, dtype=torch.float64)
        if len(cln_idx) > 0:
            w_g3 = float(n0_3) * float(golden_extra_weights)
            c0_3 = (c0_3g * w_g3 + k_uf[cln_idx].T @ k_uf[cln_idx]) / (w_g3 + float(len(cln_idx)))
        else:
            c0_3 = c0_3g
        lam3 = max(1e-10, config.lam_unfold * max(1e-12, float(torch.mean(torch.diag(c0_3)).item())))
        p3 = soft_nullspace(c0_3, lam3)
        mu3 = max(1e-12, float((p3 @ k_tot3).square().sum().item())) * config.mu_unfold
        d_uf = kv_delta(k_tot3, r_tot3, p3, mu3)

        gold_rms = float(torch.sqrt(torch.clamp((d_uf @ c0_3g @ d_uf.T).sum(), min=0.0)).item())
        scale_applied = 1.0
        if config.unfold_golden_rms_cap is not None and gold_rms > config.unfold_golden_rms_cap > 0:
            scale_applied = config.unfold_golden_rms_cap / gold_rms
            d_uf = d_uf * scale_applied

        deltas[config.unfold_layer] = d_uf.detach().cpu()
        adapter.apply_delta(config.unfold_layer, d_uf)
        stage_metas["stage3_nullspace_unfold"] = {
            "layer": config.unfold_layer,
            "bad_rows": int(len(bad3)),
            "golden_rms": gold_rms,
            "rms_scale_applied": scale_applied,
            "delta_fro": float(torch.linalg.norm(d_uf).item()),
        }

        # ---- Stage 4 (optional): Polish routing_layer through unfolded monotonic fusion head ----
        if config.enable_polish:
            polish_cfg = PreFusionStageConfig(
                layer=config.routing_layer,
                rank=1,
                lam_rel=config.lam_pre,
                mu_rel=config.polish_mu_rel,
                anchor_weight=config.polish_anchor_weight,
                error_threshold=config.polish_error_threshold,
                clean_threshold=config.clean_threshold,
                residual_clamp=config.residual_clamp,
                use_soft_nullspace=True,
                depth_matched_c0=True,
                max_per_sign=config.max_per_sign,
                seed=config.seed,
                width_weight_power=config.width_weight_power,
                tail_weight_beta=config.tail_weight_beta,
                tail_weight_power=config.tail_weight_power,
                tail_weight_tau=config.polish_error_threshold,
                min_width=config.min_width,
                max_width=config.max_width,
                sign_filter=config.sign_filter,
                subgraph_filter=config.subgraph_filter,
            )
            try:
                d_pol, m_pol = fit_pre_fusion_stage(
                    adapter,
                    rows,
                    golden_examples,
                    golden_occurrences,
                    polish_cfg,
                    head_layer=config.unfold_layer,
                    batch_size=batch_size,
                    golden_extra_weights=golden_extra_weights,
                )
                deltas[config.routing_layer] = deltas[config.routing_layer] + d_pol.detach().cpu()
                adapter.apply_delta(config.routing_layer, d_pol)
                stage_metas["stage4_polish"] = m_pol
            except InsufficientFitError:
                stage_metas["stage4_polish"] = {"skipped_reason": "resolved_by_unfold"}
    finally:
        adapter.rollback()

    return deltas, {"config": asdict(config), "stages": stage_metas}


def default_price_route_and_unfold_config() -> RouteAndUnfoldConfig:
    """Locked Stage-1 zero-backprop Route-and-Unfold preset for PRICE (0/700 Golden, r50<=1.01)."""
    return RouteAndUnfoldConfig(
        upstream_layer="linear",
        routing_layer="output",
        unfold_layer=DEFAULT_HEAD_LAYER,
        upstream_rank=16,
        alpha_route=-3.5,
        lam_pre=8e-6,
        mu_pre=0.18,
        lam_unfold=1e-6,
        mu_unfold=0.05,
        width_weight_power=0.5,
        tail_weight_beta=0.5,
        unfold_golden_rms_cap=None,
        enable_polish=False,
    )


@dataclass(frozen=True)
class AutoCalibrateConfig:
    """Model-agnostic zero-backprop auto-calibration settings for any Tier-1 whitebox adapter.

    Selects surgical layer stack and soft-nullspace damping purely through ``BaseCardAdapter``
    using an internal source-grouped split of ``support`` + offline Golden perturbation budgets
    (never accesses external validation or holdout splits).
    """

    max_pre_layers: int = 2
    val_fraction: float = 0.20
    lam_grid: tuple[float, ...] = (1e-5, 1e-4)
    mu_grid: tuple[float, ...] = (0.015, 0.06, 0.20)
    deadzone_grid: tuple[float, ...] = (0.5, 0.8)
    pure_golden_options: tuple[bool, ...] = (True, False)
    anchor_weight: float = 4.0
    residual_clamp: float = 5.0
    max_golden_rms: float = 0.025
    max_golden_p99_diff: float = 0.08
    max_clean_drift: float = 0.05
    min_calibration_score: float = 0.02
    allow_budget_relaxation: bool = False
    enable_bottleneck_fallback: bool = True
    use_fast_cache: bool = True
    max_rank: int = 16
    max_per_sign: int = 2500
    golden_eval_limit: int = 2000
    seed: int = 42


class _CachedEntryAdapter(BaseCardAdapter):
    """Exact suffix-forward proxy caching frozen upstream activations at ``first_layer``."""

    def __init__(self, base: BaseCardAdapter, first_layer: str, input_map: dict[int, Tensor]):
        self._base = base
        self._first_layer = first_layer
        self._input_map = input_map

    def get_surgical_targets(self):
        return self._base.get_surgical_targets()

    def get_patchable_bottlenecks(self):
        return self._base.get_patchable_bottlenecks()

    def default_head_layer(self) -> str:
        return self._base.default_head_layer()

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        return self._base.default_diagnostic_layers()

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str):
        return self._base.native_readout_target(truth_cards, head_layer)

    def tail_forward_from_layer(self, layer_name: str, layer_output: Tensor, *, target_layer: str | None = None):
        return self._base.tail_forward_from_layer(layer_name, layer_output, target_layer=target_layer)

    def forward_from_layer_input(self, first_layer: str, first_input: Tensor, capture_layers: Sequence[str] = ()):
        return self._base.forward_from_layer_input(first_layer, first_input, capture_layers)

    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
        if not hook_fns and all(id(ex) in self._input_map for ex in batch):
            stacked = torch.stack([self._input_map[id(ex)] for ex in batch], dim=0)
            res = self._base.forward_from_layer_input(self._first_layer, stacked, capture_layers)
            if res is not None:
                return res
        return self._base.forward_with_hooks(batch, capture_layers, hook_fns)

    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        self._base.apply_delta(layer_name, delta_W)

    def rollback(self) -> None:
        self._base.rollback()


def _detect_narrow_bottleneck_triple(
    targets: dict,
    layer_stack: Sequence[str],
    head_layer: str,
) -> tuple[str, str, str] | None:
    """Detect a model-agnostic ``(wide upstream, narrow 1-D routing bottleneck, head)`` triple.

    Triggers solely from layer weight dimensions without any model-name checks:
    if a non-head layer in ``layer_stack`` has scalar output dimension (``out_dim == 1``)
    and high input width (``in_dim >= 32``), pairs it with the nearest preceding high-dim
    layer (``out_dim >= 32``) and ``head_layer`` for generic Route-and-Unfold fallback.
    """
    if head_layer not in targets:
        return None
    pre = [n for n in layer_stack if n != head_layer and n in targets]
    if len(pre) < 2:
        return None
    for idx in range(len(pre) - 1, 0, -1):
        cand = pre[idx]
        w = targets[cand].weight
        if int(w.shape[0]) == 1 and int(w.shape[1]) >= 32:
            for up_idx in range(idx - 1, -1, -1):
                up = pre[up_idx]
                if int(targets[up].weight.shape[0]) >= 32:
                    return (up, cand, head_layer)
    return None


def _predict_log_cards(adapter: BaseCardAdapter, examples: Sequence, batch_size: int) -> np.ndarray:
    if not examples:
        return np.empty(0, dtype=np.float64)
    chunks = []
    for batch in _batches(examples, batch_size):
        preds, _ = adapter.forward_with_hooks(batch, ())
        chunks.append(np.asarray(preds, dtype=np.float64))
    return np.concatenate(chunks, axis=0)


def _row_group_key(row, idx: int) -> str:
    rec = getattr(row, "record", None)
    if rec is not None:
        for attr in ("root_sql_id", "parent_query_id"):
            val = getattr(rec, attr, None)
            if val is not None:
                return str(val)
    sid = getattr(row, "statement_id", None)
    if sid is not None:
        return str(sid)
    return f"row_{idx}"


def _auto_select_layer_stack(adapter: BaseCardAdapter, max_pre_layers: int) -> tuple[str, ...]:
    """Automatically choose up to ``max_pre_layers`` penultimate diagnostic layers + readout head."""
    targets = adapter.get_surgical_targets()
    if not targets:
        raise ValueError("adapter exposes no surgical target linear layers")
    head = adapter.default_head_layer()
    names = list(targets.keys())
    if head not in targets:
        head = names[-1]
    diag_set = {n for n in adapter.default_diagnostic_layers() if n in targets and n != head}
    diag_ordered = [n for n in names if n in diag_set]
    pre = diag_ordered if diag_ordered else [n for n in names if n != head]
    chosen_pre = pre[-max(0, int(max_pre_layers)):] if max_pre_layers > 0 else []
    return tuple(chosen_pre) + (head,)


@torch.no_grad()
def auto_calibrate_pre_fusion(
    adapter: BaseCardAdapter,
    rows: Sequence,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    *,
    config: AutoCalibrateConfig | None = None,
    batch_size: int = 128,
    golden_extra_weights: float = 2.0,
) -> tuple[dict[str, Tensor], dict]:
    """Model-agnostic zero-backprop auto-calibration and final fit for any ``BaseCardAdapter``.

    Zero model-specific branches: discovers linear layers via ``BaseCardAdapter``, splits
    ``support`` internally by parent query source, scans compact soft-nullspace damping &
    deadzone presets under strict offline Golden log-perturbation budgets, and refits the
    winning universal schedule on full ``support``.
    """
    cfg = config or AutoCalibrateConfig()
    if not rows:
        raise InsufficientFitError("support split is empty for auto-calibration")

    targets = adapter.get_surgical_targets()
    head_layer = adapter.default_head_layer()
    layer_stack = _auto_select_layer_stack(adapter, cfg.max_pre_layers)

    # Source-grouped 80/20 internal calibration split strictly within support
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        groups.setdefault(_row_group_key(row, idx), []).append(idx)
    rng = np.random.default_rng(cfg.seed)
    group_keys = sorted(groups.keys())
    if len(group_keys) >= 5:
        perm = rng.permutation(len(group_keys))
        n_val_g = max(1, int(round(len(group_keys) * cfg.val_fraction)))
        val_g = {group_keys[int(i)] for i in perm[:n_val_g]}
        cal_train = [rows[i] for g, idxs in groups.items() if g not in val_g for i in idxs]
        cal_val = [rows[i] for g, idxs in groups.items() if g in val_g for i in idxs]
    else:
        perm = rng.permutation(len(rows))
        n_val = max(1, int(round(len(rows) * cfg.val_fraction)))
        val_set = set(int(i) for i in perm[:n_val])
        cal_train = [rows[i] for i in range(len(rows)) if i not in val_set]
        cal_val = [rows[i] for i in range(len(rows)) if i in val_set]
    if not cal_train or not cal_val:
        cal_train = list(rows)
        cal_val = list(rows)

    # Build exact suffix-forward cache when adapter supports self-contained forward_from_layer_input
    eval_adapter: BaseCardAdapter = adapter
    used_suffix_cache = False
    if cfg.use_fast_cache and layer_stack:
        entry_layer = layer_stack[0]
        probe_st = capture_layer_state(adapter, [cal_train[0].example], (entry_layer,), head_layer=head_layer, batch_size=1)
        entry_in0 = probe_st[entry_layer]["input"]
        if entry_in0 is not None and adapter.forward_from_layer_input(entry_layer, entry_in0, layer_stack) is not None:
            unique_ex: list = []
            seen_ids: set[int] = set()
            for seq in (
                [r.example for r in rows],
                golden_examples,
            ):
                for ex in seq:
                    eid = id(ex)
                    if eid not in seen_ids:
                        seen_ids.add(eid)
                        unique_ex.append(ex)
            cap_all = capture_layer_state(adapter, unique_ex, (entry_layer,), head_layer=head_layer, batch_size=batch_size)
            in_tensor = cap_all[entry_layer]["input"]
            assert in_tensor is not None
            in_map = {id(ex): in_tensor[i] for i, ex in enumerate(unique_ex)}
            eval_adapter = _CachedEntryAdapter(adapter, entry_layer, in_map)
            used_suffix_cache = True

    val_examples = [r.example for r in cal_val]
    val_true_logs = np.log(np.maximum(1.0, np.asarray([_row_truth(r) for r in cal_val], dtype=np.float64)))
    val_base_logs = _predict_log_cards(eval_adapter, val_examples, batch_size)
    val_base_abs = np.abs(val_base_logs - val_true_logs)
    tail_mask = val_base_abs >= 1.0
    clean_mask = val_base_abs < 0.5
    base_p99 = float(np.percentile(val_base_abs, 99))
    base_tail_mae = float(np.mean(val_base_abs[tail_mask])) if np.any(tail_mask) else float(np.mean(val_base_abs))
    base_clean_mae = float(np.mean(val_base_abs[clean_mask])) if np.any(clean_mask) else 0.0

    # Deterministic Golden audit sample for fast perturbation budgeting
    n_gd = len(golden_examples)
    if n_gd > cfg.golden_eval_limit:
        gd_idx = np.sort(rng.choice(n_gd, size=cfg.golden_eval_limit, replace=False))
        gd_eval_ex = [golden_examples[int(i)] for i in gd_idx]
    else:
        gd_eval_ex = list(golden_examples)
    gd_base_logs = _predict_log_cards(eval_adapter, gd_eval_ex, batch_size)

    def _build_stages(lam_rel: float, mu_rel: float, deadzone: float, pure_golden: bool) -> tuple[PreFusionStageConfig, ...]:
        out_stages = []
        for lname in layer_stack:
            mod = targets[lname]
            rank = max(1, min(cfg.max_rank, int(mod.weight.shape[0]), int(mod.weight.shape[1])))
            out_stages.append(
                PreFusionStageConfig(
                    layer=lname,
                    rank=rank,
                    lam_rel=float(lam_rel),
                    mu_rel=float(mu_rel),
                    anchor_weight=float(cfg.anchor_weight),
                    error_threshold=float(deadzone),
                    deadzone_threshold=float(deadzone),
                    clean_threshold=float(deadzone),
                    low_error_c0_weight=0.0 if pure_golden else 1.0,
                    residual_clamp=float(cfg.residual_clamp),
                    width_weight_power=0.5,
                    tail_weight_beta=1.0,
                    tail_weight_tau=1.2,
                    use_soft_nullspace=True,
                    depth_matched_c0=not pure_golden,
                    max_per_sign=cfg.max_per_sign,
                    seed=cfg.seed,
                )
            )
        return tuple(out_stages)

    # Compact universal candidate grid
    grid: list[tuple[float, float, float, bool]] = []
    for pure_gd in cfg.pure_golden_options:
        for dz in cfg.deadzone_grid:
            for mu_r in cfg.mu_grid:
                grid.append((cfg.lam_grid[-1], mu_r, dz, pure_gd))
    if len(cfg.lam_grid) > 1:
        # Also include tighter spectral nullspace candidates on the middle/strong damping points
        lam_tight = cfg.lam_grid[0]
        for mu_r in cfg.mu_grid[1:]:
            grid.append((lam_tight, mu_r, cfg.deadzone_grid[0], True))

    trials: list[dict] = []
    best_safe: tuple[float, tuple[PreFusionStageConfig, ...], dict] | None = None
    best_fallback: tuple[float, float, tuple[PreFusionStageConfig, ...], dict] | None = None
    stage0_cache: dict | None = {} if cfg.use_fast_cache else None

    for lam_r, mu_r, dz, pure_gd in grid:
        stages = _build_stages(lam_r, mu_r, dz, pure_gd)
        try:
            cand_deltas, _ = fit_pre_fusion_sequential(
                eval_adapter,
                cal_train,
                golden_examples,
                golden_occurrences,
                stages,
                head_layer=head_layer,
                batch_size=batch_size,
                golden_extra_weights=golden_extra_weights,
                stage0_cache=stage0_cache,
            )
        except InsufficientFitError:
            trials.append({
                "lam_rel": lam_r, "mu_rel": mu_r, "deadzone": dz, "pure_golden_c0": pure_gd,
                "status": "insufficient_fit",
            })
            continue

        try:
            for lname, dw in cand_deltas.items():
                eval_adapter.apply_delta(lname, dw)
            val_cand_logs = _predict_log_cards(eval_adapter, val_examples, batch_size)
            gd_cand_logs = _predict_log_cards(eval_adapter, gd_eval_ex, batch_size)
        except Exception as exc:
            trials.append({
                "lam_rel": lam_r, "mu_rel": mu_r, "deadzone": dz, "pure_golden_c0": pure_gd,
                "status": f"eval_error:{type(exc).__name__}",
            })
            continue
        finally:
            eval_adapter.rollback()

        gd_diff = np.abs(gd_cand_logs - gd_base_logs)
        gd_rms = float(np.sqrt(np.mean(gd_diff ** 2))) if len(gd_diff) else 0.0
        gd_p99 = float(np.percentile(gd_diff, 99)) if len(gd_diff) else 0.0
        gd_max = float(np.max(gd_diff)) if len(gd_diff) else 0.0

        val_cand_abs = np.abs(val_cand_logs - val_true_logs)
        cand_p99 = float(np.percentile(val_cand_abs, 99))
        cand_tail_mae = float(np.mean(val_cand_abs[tail_mask])) if np.any(tail_mask) else float(np.mean(val_cand_abs))
        cand_clean_mae = float(np.mean(val_cand_abs[clean_mask])) if np.any(clean_mask) else 0.0

        p99_gain = base_p99 - cand_p99
        tail_gain = base_tail_mae - cand_tail_mae
        clean_drift = max(0.0, cand_clean_mae - base_clean_mae)
        score = 0.6 * p99_gain + 0.4 * tail_gain - 3.0 * clean_drift - 2.0 * gd_rms

        within_budget = (
            gd_rms <= cfg.max_golden_rms
            and gd_p99 <= cfg.max_golden_p99_diff
            and clean_drift <= cfg.max_clean_drift
        )
        rec = {
            "lam_rel": lam_r,
            "mu_rel": mu_r,
            "deadzone": dz,
            "pure_golden_c0": pure_gd,
            "golden_rms_diff": round(gd_rms, 5),
            "golden_p99_diff": round(gd_p99, 5),
            "golden_max_diff": round(gd_max, 5),
            "cal_val_p99_gain": round(p99_gain, 4),
            "cal_val_tail_mae_gain": round(tail_gain, 4),
            "cal_val_clean_drift": round(clean_drift, 4),
            "score": round(score, 4),
            "within_budget": bool(within_budget),
        }
        trials.append(rec)

        if within_budget and score >= cfg.min_calibration_score:
            if best_safe is None or score > best_safe[0]:
                best_safe = (score, stages, rec)
        elif cfg.allow_budget_relaxation and score >= cfg.min_calibration_score and clean_drift <= cfg.max_clean_drift * 2.0:
            # Prefer smallest golden_rms_diff only when caller explicitly permits budget relaxation
            if best_fallback is None or (gd_rms < best_fallback[0] - 1e-6) or (abs(gd_rms - best_fallback[0]) <= 1e-6 and score > best_fallback[1]):
                best_fallback = (gd_rms, score, stages, rec)

    # Generic narrow-bottleneck Route-and-Unfold fallback when standard sequential fit abstains
    bottleneck_triple = (
        _detect_narrow_bottleneck_triple(targets, layer_stack, head_layer)
        if cfg.enable_bottleneck_fallback
        else None
    )
    if best_safe is None and bottleneck_triple is not None:
        up_layer, rt_layer, uf_layer = bottleneck_triple
        ru_trials: list[dict] = []
        best_ru: tuple[float, RouteAndUnfoldConfig, dict] | None = None
        ru_cache: dict | None = {} if cfg.use_fast_cache else None
        up_rank = max(1, min(cfg.max_rank, int(targets[up_layer].weight.shape[0]), int(targets[up_layer].weight.shape[1])))
        rms_cap_hi = float(cfg.max_golden_rms) * 0.85
        rms_cap_lo = float(cfg.max_golden_rms) * 0.55
        ru_grid = (
            (-3.5, 8e-6, 0.18, 1e-6, 0.05, rms_cap_hi),
            (-3.5, 4e-6, 0.35, 1e-6, 0.08, rms_cap_lo),
            (-2.0, 1e-5, 0.25, 1e-6, 0.08, rms_cap_hi),
            (-2.0, 5e-6, 0.35, 1e-6, 0.10, rms_cap_lo),
            (2.0,  1e-5, 0.25, 1e-6, 0.08, rms_cap_hi),
            (3.5,  4e-6, 0.35, 1e-6, 0.08, rms_cap_lo),
        )
        for alpha_r, lam_p, mu_p, lam_u, mu_u, rms_cap in ru_grid:
            ru_cfg = RouteAndUnfoldConfig(
                upstream_layer=up_layer,
                routing_layer=rt_layer,
                unfold_layer=uf_layer,
                upstream_rank=up_rank,
                alpha_route=float(alpha_r),
                lam_pre=float(lam_p),
                mu_pre=float(mu_p),
                lam_unfold=float(lam_u),
                mu_unfold=float(mu_u),
                unfold_golden_rms_cap=float(rms_cap),
                width_weight_power=0.5,
                tail_weight_beta=0.5,
                max_per_sign=cfg.max_per_sign,
                seed=cfg.seed,
                enable_polish=False,
            )
            try:
                cand_deltas, _ = fit_route_and_unfold(
                    adapter,
                    cal_train,
                    golden_examples,
                    golden_occurrences,
                    ru_cfg,
                    batch_size=batch_size,
                    golden_extra_weights=golden_extra_weights,
                    route_cache=ru_cache,
                )
            except InsufficientFitError:
                ru_trials.append({"mode": "route_and_unfold", "alpha_route": alpha_r, "status": "insufficient_fit"})
                continue
            try:
                for lname, dw in cand_deltas.items():
                    adapter.apply_delta(lname, dw)
                val_cand_logs = _predict_log_cards(adapter, val_examples, batch_size)
                gd_cand_logs = _predict_log_cards(adapter, gd_eval_ex, batch_size)
            except Exception as exc:
                ru_trials.append({"mode": "route_and_unfold", "alpha_route": alpha_r, "status": f"eval_error:{type(exc).__name__}"})
                continue
            finally:
                adapter.rollback()

            gd_diff = np.abs(gd_cand_logs - gd_base_logs)
            gd_rms = float(np.sqrt(np.mean(gd_diff ** 2))) if len(gd_diff) else 0.0
            gd_p99 = float(np.percentile(gd_diff, 99)) if len(gd_diff) else 0.0
            gd_max = float(np.max(gd_diff)) if len(gd_diff) else 0.0
            val_cand_abs = np.abs(val_cand_logs - val_true_logs)
            cand_p99 = float(np.percentile(val_cand_abs, 99))
            cand_tail_mae = float(np.mean(val_cand_abs[tail_mask])) if np.any(tail_mask) else float(np.mean(val_cand_abs))
            cand_clean_mae = float(np.mean(val_cand_abs[clean_mask])) if np.any(clean_mask) else 0.0
            p99_gain = base_p99 - cand_p99
            tail_gain = base_tail_mae - cand_tail_mae
            clean_drift = max(0.0, cand_clean_mae - base_clean_mae)
            score = 0.6 * p99_gain + 0.4 * tail_gain - 3.0 * clean_drift - 2.0 * gd_rms
            within_budget = (
                gd_rms <= cfg.max_golden_rms
                and gd_p99 <= cfg.max_golden_p99_diff
                and clean_drift <= cfg.max_clean_drift
            )
            ru_rec = {
                "mode": "route_and_unfold",
                "alpha_route": alpha_r,
                "lam_pre": lam_p,
                "mu_pre": mu_p,
                "lam_unfold": lam_u,
                "mu_unfold": mu_u,
                "golden_rms_diff": round(gd_rms, 5),
                "golden_p99_diff": round(gd_p99, 5),
                "golden_max_diff": round(gd_max, 5),
                "cal_val_p99_gain": round(p99_gain, 4),
                "cal_val_tail_mae_gain": round(tail_gain, 4),
                "cal_val_clean_drift": round(clean_drift, 4),
                "score": round(score, 4),
                "within_budget": bool(within_budget),
            }
            ru_trials.append(ru_rec)
            if within_budget and score >= cfg.min_calibration_score:
                if best_ru is None or score > best_ru[0]:
                    best_ru = (score, ru_cfg, ru_rec)

        if best_ru is not None:
            final_deltas, final_meta = fit_route_and_unfold(
                adapter,
                rows,
                golden_examples,
                golden_occurrences,
                best_ru[1],
                batch_size=batch_size,
                golden_extra_weights=golden_extra_weights,
            )
            return final_deltas, {
                "status": "calibrated_bottleneck_route_and_unfold",
                "layer_stack": list(layer_stack),
                "bottleneck_triple": list(bottleneck_triple),
                "relaxed_golden_budget": False,
                "used_suffix_cache": False,
                "selected_trial": best_ru[2],
                "selected_route_config": asdict(best_ru[1]),
                "cal_train_rows": len(cal_train),
                "cal_val_rows": len(cal_val),
                "trials_evaluated": len(trials) + len(ru_trials),
                "trials": trials + ru_trials,
                "final_route_meta": final_meta,
            }
        trials.extend(ru_trials)

    if best_safe is not None:
        chosen_stages = best_safe[1]
        chosen_rec = best_safe[2]
        relaxed = False
    elif cfg.allow_budget_relaxation and best_fallback is not None:
        chosen_stages = best_fallback[2]
        chosen_rec = best_fallback[3]
        relaxed = True
    else:
        return {}, {
            "status": "abstained_no_safe_positive_candidate",
            "layer_stack": list(layer_stack),
            "bottleneck_triple": list(bottleneck_triple) if bottleneck_triple else None,
            "relaxed_golden_budget": False,
            "used_suffix_cache": used_suffix_cache,
            "trials_evaluated": len(trials),
            "trials": trials,
        }

    # Final closed-form refit on full support + Golden with winning universal configuration
    final_deltas, final_metas = fit_pre_fusion_sequential(
        eval_adapter,
        rows,
        golden_examples,
        golden_occurrences,
        chosen_stages,
        head_layer=head_layer,
        batch_size=batch_size,
        golden_extra_weights=golden_extra_weights,
    )
    return final_deltas, {
        "status": "calibrated",
        "layer_stack": list(layer_stack),
        "bottleneck_triple": list(bottleneck_triple) if bottleneck_triple else None,
        "relaxed_golden_budget": relaxed,
        "used_suffix_cache": used_suffix_cache,
        "selected_trial": chosen_rec,
        "selected_stages": [asdict(st) for st in chosen_stages],
        "cal_train_rows": len(cal_train),
        "cal_val_rows": len(cal_val),
        "trials_evaluated": len(trials),
        "trials": trials,
        "final_stage_metas": final_metas,
    }


__all__ = [
    "AutoCalibrateConfig",
    "DEFAULT_HEAD_LAYER",
    "InsufficientFitError",
    "MAX_PATCH_BYTES",
    "PreFusionStageConfig",
    "RouteAndUnfoldConfig",
    "auto_calibrate_pre_fusion",
    "capture_layer_state",
    "compute_plan_critical_weights",
    "default_alece_stages",
    "default_mscn_stages",
    "default_price_plan_critical_stages",
    "default_price_route_and_unfold_config",
    "default_price_stages",
    "default_stages_for_adapter",
    "factorize_lowrank_patch",
    "fit_pre_fusion_sequential",
    "fit_pre_fusion_stage",
    "fit_route_and_unfold",
    "golden_uncentered_covariance",
    "load_lowrank_patch",
    "reconstruct_lowrank_deltas",
    "save_lowrank_patch",
    "summarize_subgraph_pathology",
]
