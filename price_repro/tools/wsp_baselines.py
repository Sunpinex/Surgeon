"""Model-agnostic continual learning & model-editing baselines for WSP-Card benchmarks.

Provides clean, fair implementations of canonical baselines operating across
``PRICEAdapter``, ``ALECEAdapter``, ``MSCNAdapter``, and arbitrary differentiable
``BaseCardAdapter`` subclasses:

1. ``EWC + LwF`` (Kirkpatrick et al., PNAS 2017; Li & Hoiem, TPAMI 2017):
   Empirical output-space diagonal Fisher information computed on the unlabeled
   Golden set, combined with Learning-without-Forgetting self-distillation on
   matched surgical layers.
2. ``Adam-NSCL / OGD`` (Wang et al., CVPR 2021; Farajtabar et al., AISTATS 2020):
   Backpropagation gradient descent whose weight gradients and accumulated
   updates are projected into the exact Golden input-covariance nullspace
   ``G <- G @ P_lambda``.
3. ``AlphaEdit-Style`` (Fang et al., ICLR 2025 Oral paradigm):
   Zero-backprop closed-form key-value editing using hard SVD singular-value
   truncation null-space projection ``P_hard = U_null @ U_null.T`` with uniform
   sample weights (no plan-critical weighting, no Route-and-Unfold).
4. ``Full-FT + LwF``:
   Full-parameter AdamW fine-tuning with unlabeled Golden self-distillation,
   tracking full model weight footprint and returning an exact state-dict patch.
5. ``AdamW + LwF`` and ``LoRA + LwF`` on matched surgical layers (unified across
   PRICE, ALECE, and MSCN).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from time import perf_counter
from typing import Any

import numpy as np
from scipy.stats import ks_2samp
import torch
from torch import Tensor, nn

from price.data import collate as price_collate
from wsp_card.adapters.alece_adapter import ALECEAdapter
from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pre_fusion_surgery import (
    capture_layer_state,
    golden_uncentered_covariance,
)


@dataclass
class DifferentiableBridge:
    """Unified differentiable forward and target transform for a BaseCardAdapter."""

    adapter: BaseCardAdapter
    model: nn.Module
    device: torch.device
    forward_grad: Callable[[Sequence[Any]], Tensor]
    target_tensor: Callable[[np.ndarray], Tensor]
    default_layers: tuple[str, ...]
    default_ranks: dict[str, int]


def make_bridge(adapter: BaseCardAdapter) -> DifferentiableBridge:
    """Build a ``DifferentiableBridge`` for PRICE, ALECE, MSCN, or a custom adapter."""
    if isinstance(adapter, PRICEAdapter):
        model = adapter.model
        device = adapter.device
        bins = model.config.bins

        def _fwd(batch: Sequence[Any]) -> Tensor:
            inputs = tuple(t.to(device) for t in price_collate(batch, bins))
            return model(*inputs).reshape(-1)

        def _tgt(truth_cards: np.ndarray) -> Tensor:
            vals = 1.0 + np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64)))
            return torch.as_tensor(vals, dtype=torch.float32, device=device)

        targets = adapter.get_surgical_targets()
        layers = tuple(l for l in ("linear", "output", "final_linear2") if l in targets)
        ranks = {"linear": 16, "output": 1, "final_linear2": 1}
        return DifferentiableBridge(adapter, model, device, _fwd, _tgt, layers, ranks)

    if isinstance(adapter, ALECEAdapter):
        model = adapter.model
        device = adapter.device

        def _fwd(batch: Sequence[Any]) -> Tensor:
            q_vecs, masks = adapter._collate(batch)
            return model(q_vecs, masks).reshape(-1)

        def _tgt(truth_cards: np.ndarray) -> Tensor:
            vals = np.clip(
                np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64))),
                0.0,
                float(model.log_max),
            )
            return torch.as_tensor(vals, dtype=torch.float32, device=device)

        layers = ("regressor.0", "regressor.2", "regressor.4")
        ranks = {"regressor.0": 16, "regressor.2": 16, "regressor.4": 1}
        return DifferentiableBridge(adapter, model, device, _fwd, _tgt, layers, ranks)

    if isinstance(adapter, MSCNAdapter):
        model = adapter.model
        device = adapter.device

        def _fwd(batch: Sequence[Any]) -> Tensor:
            groups, masks = adapter._batch(batch)
            return model(groups, masks)[0].reshape(-1)

        def _tgt(truth_cards: np.ndarray) -> Tensor:
            vals = np.clip(
                np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64))),
                0.0,
                float(model.log_max),
            )
            return torch.as_tensor(vals, dtype=torch.float32, device=device)

        layers = ("hidden_layer", "output")
        ranks = {"hidden_layer": 16, "output": 1}
        return DifferentiableBridge(adapter, model, device, _fwd, _tgt, layers, ranks)

    # Generic fallback for arbitrary BaseCardAdapter subclasses exposing `.model` and `._forward_grad`
    model = getattr(adapter, "model", None)
    if not isinstance(model, nn.Module):
        raise TypeError("Custom adapter must expose an nn.Module `.model` for gradient baselines")
    device = next(model.parameters()).device
    fwd_fn = getattr(adapter, "forward_grad", None)
    if not callable(fwd_fn):
        raise TypeError("Custom adapter must expose callable `forward_grad(batch)` for gradient baselines")

    def _tgt(truth_cards: np.ndarray) -> Tensor:
        vals = np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64)))
        return torch.as_tensor(vals, dtype=torch.float32, device=device)

    specs = adapter.default_surgery_stage_specs()
    layers = tuple(str(s["layer"]) for s in specs) or tuple(adapter.get_surgical_targets().keys())
    ranks = {l: int(s.get("rank", 16)) for l, s in zip(layers, specs)} if specs else {l: 16 for l in layers}
    return DifferentiableBridge(adapter, model, device, fwd_fn, _tgt, layers, ranks)


def _snapshot_state(model: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_state(model: nn.Module, snap: dict[str, Tensor]) -> None:
    with torch.no_grad():
        device_map = {k: v.to(p.device, dtype=p.dtype) for (k, p), v in zip(model.state_dict().items(), snap.values(), strict=True)}
        model.load_state_dict(device_map, strict=True)
    model.eval().requires_grad_(False)


def _compute_teacher_outputs(
    bridge: DifferentiableBridge, examples: Sequence[Any], batch_size: int = 256
) -> Tensor:
    preds = []
    bridge.model.eval()
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            preds.append(bridge.forward_grad(examples[i : i + batch_size]).detach())
    return torch.cat(preds, dim=0)


def _normalize_weights(weights: Sequence[float | int] | None, n: int) -> np.ndarray:
    if weights is None or len(weights) != n:
        p = np.ones(n, dtype=np.float64)
    else:
        p = np.maximum(1e-9, np.asarray(weights, dtype=np.float64))
    return p / float(p.sum())


def fit_adamw_matched_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    layers: Sequence[str] | None = None,
    steps: int = 120,
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    golden_distill_weight: float = 2.0,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], dict]:
    """Matched-layer AdamW fine-tuning + unlabeled Golden self-distillation (LwF)."""
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    chosen = tuple(layers) if layers is not None else bridge.default_layers
    targets = adapter.get_surgical_targets()
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_y = bridge.target_tensor(np.array([float(r.truth) for r in sup_rows], dtype=np.float64))
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)

    try:
        bridge.model.eval()
        for p in bridge.model.parameters():
            p.requires_grad_(False)
        orig = {}
        params = []
        for lname in chosen:
            w = targets[lname].weight
            orig[lname] = w.detach().clone()
            w.requires_grad_(True)
            params.append(w)

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
                opt.zero_grad(set_to_none=True)
                sp = bridge.forward_grad([sup_ex[int(i)] for i in si])
                loss_s = nn.functional.smooth_l1_loss(sp, sup_y[torch.as_tensor(si, device=bridge.device)], beta=0.5)
                gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                loss_g = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                (loss_s + golden_distill_weight * loss_g).backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()

        deltas = {lname: (targets[lname].weight.detach() - orig[lname]).cpu().double() for lname in chosen}
    finally:
        _restore_state(bridge.model, snap)

    return deltas, {
        "method": "adamw_lwf",
        "layers": list(chosen),
        "steps": steps,
        "lr": lr,
        "golden_distill_weight": golden_distill_weight,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


def fit_lora_matched_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    layers: Sequence[str] | None = None,
    ranks: dict[str, int] | None = None,
    steps: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    golden_distill_weight: float = 2.0,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], dict]:
    """Matched-layer LoRA fine-tuning + unlabeled Golden self-distillation (LwF)."""
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    chosen = tuple(layers) if layers is not None else bridge.default_layers
    rank_map = dict(bridge.default_ranks if ranks is None else ranks)
    targets = adapter.get_surgical_targets()
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_y = bridge.target_tensor(np.array([float(r.truth) for r in sup_rows], dtype=np.float64))
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)

    hooks = []
    try:
        bridge.model.eval()
        for p in bridge.model.parameters():
            p.requires_grad_(False)
        torch.manual_seed(seed)
        lora_params = []
        factors = {}
        for lname in chosen:
            mod = targets[lname]
            d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            r = max(1, min(int(rank_map.get(lname, 16)), d_out, d_in))
            a = nn.Parameter(torch.randn(r, d_in, device=bridge.device) * (1.0 / math.sqrt(d_in)))
            b = nn.Parameter(torch.zeros(d_out, r, device=bridge.device))
            factors[lname] = (b, a)
            lora_params.extend([a, b])

            def _make_hook(bb=b, aa=a):
                def _hk(_mod, inputs, output):
                    return output + (inputs[0] @ aa.T) @ bb.T
                return _hk

            hooks.append(mod.register_forward_hook(_make_hook()))

        opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
                opt.zero_grad(set_to_none=True)
                sp = bridge.forward_grad([sup_ex[int(i)] for i in si])
                loss_s = nn.functional.smooth_l1_loss(sp, sup_y[torch.as_tensor(si, device=bridge.device)], beta=0.5)
                gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                loss_g = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                (loss_s + golden_distill_weight * loss_g).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 5.0)
                opt.step()

        deltas = {lname: (b.detach() @ a.detach()).cpu().double() for lname, (b, a) in factors.items()}
    finally:
        for h in hooks:
            h.remove()
        _restore_state(bridge.model, snap)

    return deltas, {
        "method": "lora_lwf",
        "layers": list(chosen),
        "ranks": {l: int(factors[l][1].shape[0]) for l in chosen},
        "steps": steps,
        "lr": lr,
        "golden_distill_weight": golden_distill_weight,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


def fit_ewc_lwf_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    layers: Sequence[str] | None = None,
    steps: int = 120,
    lr: float = 3e-4,
    ewc_lambda: float = 500.0,
    golden_distill_weight: float = 2.0,
    fisher_samples: int = 1024,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], dict]:
    """EWC + LwF continual learning baseline (Kirkpatrick et al., PNAS 2017; Li & Hoiem, TPAMI 2017).

    Estimates the diagonal empirical Fisher Information Matrix on unlabeled Golden
    examples (``F_i = E_G[(d y_hat / d theta_i)^2]``), normalized by its mean, and
    penalizes quadratic drift from frozen weights alongside Golden self-distillation.
    """
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    chosen = tuple(layers) if layers is not None else bridge.default_layers
    targets = adapter.get_surgical_targets()
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_y = bridge.target_tensor(np.array([float(r.truth) for r in sup_rows], dtype=np.float64))
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)
    rng = np.random.default_rng(seed)

    try:
        bridge.model.eval()
        for p in bridge.model.parameters():
            p.requires_grad_(False)
        orig = {}
        params = []
        for lname in chosen:
            w = targets[lname].weight
            orig[lname] = w.detach().clone()
            w.requires_grad_(True)
            params.append(w)

        # Step 1: Diagonal output-space Fisher on unlabeled Golden samples (mini-batched stochastic trace)
        n_f = min(len(gd_examples), max(64, int(fisher_samples)))
        f_idx = rng.choice(len(gd_examples), size=n_f, replace=(n_f > len(gd_examples)), p=gd_probs)
        fisher = {lname: torch.zeros_like(orig[lname]) for lname in chosen}
        n_batches = 0
        with torch.enable_grad():
            # Use Rademacher random-sign estimator per batch (unbiased diagonal Fisher estimator)
            for s in range(0, n_f, 32):
                b_idx = f_idx[s : s + 32]
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
                preds = bridge.forward_grad([gd_examples[int(i)] for i in b_idx])
                signs = torch.where(
                    torch.as_tensor(rng.integers(0, 2, size=len(b_idx)), device=bridge.device) == 0,
                    -1.0,
                    1.0,
                ).to(preds.dtype)
                # E[(sum_j s_j * grad_j)^2] = sum_j grad_j^2 (unbiased empirical Fisher diagonal)
                ((preds * signs).sum() / math.sqrt(len(b_idx))).backward()
                for lname in chosen:
                    g = targets[lname].weight.grad
                    if g is not None:
                        fisher[lname].add_(g.detach().square())
                n_batches += 1

        # Normalize diagonal Fisher globally so ewc_lambda is scale-invariant across architectures
        total_f = sum(float(f.sum().item()) for f in fisher.values())
        total_n = sum(int(f.numel()) for f in fisher.values())
        mean_f = max(1e-12, total_f / max(1, total_n * max(1, n_batches)))
        norm_fisher = {lname: (f / (max(1, n_batches) * mean_f)).detach() for lname, f in fisher.items()}

        # Step 2: EWC + LwF fine-tuning
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
                opt.zero_grad(set_to_none=True)
                sp = bridge.forward_grad([sup_ex[int(i)] for i in si])
                loss_s = nn.functional.smooth_l1_loss(sp, sup_y[torch.as_tensor(si, device=bridge.device)], beta=0.5)
                gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                loss_g = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                loss_ewc = torch.zeros((), device=bridge.device, dtype=torch.float32)
                for lname in chosen:
                    diff = targets[lname].weight - orig[lname]
                    loss_ewc = loss_ewc + 0.5 * (norm_fisher[lname] * diff.square()).sum() / max(1, diff.numel())
                (loss_s + golden_distill_weight * loss_g + ewc_lambda * loss_ewc).backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()

        deltas = {lname: (targets[lname].weight.detach() - orig[lname]).cpu().double() for lname in chosen}
    finally:
        _restore_state(bridge.model, snap)

    return deltas, {
        "method": "ewc_lwf",
        "layers": list(chosen),
        "steps": steps,
        "lr": lr,
        "ewc_lambda": ewc_lambda,
        "golden_distill_weight": golden_distill_weight,
        "fisher_samples": n_f,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


def fit_adam_nscl_ogd_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    layers: Sequence[str] | None = None,
    steps: int = 120,
    lr: float = 5e-4,
    lam_rel: float = 1e-4,
    golden_distill_weight: float = 1.0,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], dict]:
    """Adam-NSCL / OGD nullspace-projected gradient descent baseline (Wang et al., CVPR 2021).

    Computes the exact Golden input-activation covariance ``C0`` at every target linear
    layer and projects both per-step gradients (``G <- G @ P_lambda``) and accumulated
    weight updates into the Golden soft-nullspace ``P_lambda = (I + C0 / lam)^{-1}``.
    """
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    chosen = tuple(layers) if layers is not None else bridge.default_layers
    targets = adapter.get_surgical_targets()
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_y = bridge.target_tensor(np.array([float(r.truth) for r in sup_rows], dtype=np.float64))
    gd_occ = [1.0] * len(gd_examples) if gd_weights is None else list(gd_weights)
    gd_probs = _normalize_weights(gd_occ, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)

    # Step 1: Compute exact per-layer Golden input-covariance soft-nullspace projectors P_l
    projectors: dict[str, Tensor] = {}
    with torch.no_grad():
        for lname in chosen:
            c0, _ = golden_uncentered_covariance(adapter, gd_examples, gd_occ, lname, batch_size=batch_size)
            d_in = int(c0.shape[0])
            tr_scale = float(torch.trace(c0).item()) / max(1, d_in)
            lam = max(1e-12, float(lam_rel) * max(tr_scale, 1e-12))
            eye = torch.eye(d_in, dtype=torch.float64, device=c0.device)
            p_mat = torch.linalg.solve(eye + c0 / lam, eye)
            projectors[lname] = p_mat.to(device=bridge.device, dtype=targets[lname].weight.dtype)

    try:
        bridge.model.eval()
        for p in bridge.model.parameters():
            p.requires_grad_(False)
        orig = {}
        params = []
        for lname in chosen:
            w = targets[lname].weight
            orig[lname] = w.detach().clone()
            w.requires_grad_(True)
            params.append(w)

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
                opt.zero_grad(set_to_none=True)
                sp = bridge.forward_grad([sup_ex[int(i)] for i in si])
                loss_s = nn.functional.smooth_l1_loss(sp, sup_y[torch.as_tensor(si, device=bridge.device)], beta=0.5)
                if golden_distill_weight > 0.0:
                    gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                    loss_g = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                    loss = loss_s + golden_distill_weight * loss_g
                else:
                    loss = loss_s
                loss.backward()
                # Project layer gradients strictly into Golden nullspace before Adam step (Adam-NSCL / OGD)
                for lname in chosen:
                    w = targets[lname].weight
                    if w.grad is not None:
                        w.grad.copy_(w.grad @ projectors[lname])
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()

        deltas = {
            lname: ((targets[lname].weight.detach() - orig[lname]) @ projectors[lname]).cpu().double()
            for lname in chosen
        }
    finally:
        _restore_state(bridge.model, snap)

    return deltas, {
        "method": "adam_nscl_ogd",
        "layers": list(chosen),
        "steps": steps,
        "lr": lr,
        "lam_rel": lam_rel,
        "golden_distill_weight": golden_distill_weight,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


@torch.no_grad()
def fit_alphaedit_style_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    layers: Sequence[str] | None = None,
    svd_threshold: float = 1e-2,
    mu_rel: float = 0.10,
    rank: int = 16,
    error_threshold: float = 0.7,
    residual_clamp: float = 6.0,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[dict[str, Tensor], dict]:
    """AlphaEdit-style hard null-space closed-form editing baseline (Fang et al., ICLR 2025 Oral).

    Contrasts directly against WSP-Card by using:
      - Hard SVD truncation null-space projector ``P_hard = U_null @ U_null.T`` retaining
        eigenvectors with ``sigma_i < svd_threshold * sigma_max`` (with a minimum 10% tail
        fallback when the Golden covariance is full rank).
      - Uniform sample weighting (no plan-critical width/tail weighting).
      - Standard closed-form KV update on linear layers without Route-and-Unfold.
    """
    t0 = perf_counter()
    targets = adapter.get_surgical_targets()
    head_layer = adapter.default_head_layer()
    if layers is None:
        specs = adapter.default_surgery_stage_specs(plan_critical=False)
        chosen = tuple(str(s["layer"]) for s in specs if str(s["layer"]) in targets)
        if not chosen:
            chosen = tuple(list(targets.keys())[-2:])
    else:
        chosen = tuple(layers)

    gd_occ = [1.0] * len(gd_examples) if gd_weights is None else list(gd_weights)
    examples = [r.example for r in sup_rows]
    truth_cards = np.array([float(r.truth) for r in sup_rows], dtype=np.float64)
    true_logs = np.log(np.maximum(1.0, truth_cards))

    deltas: dict[str, Tensor] = {}
    stage_stats: list[dict] = []
    rng = np.random.default_rng(seed)

    try:
        for lname in chosen:
            device = targets[lname].weight.device
            d_out, d_in = int(targets[lname].weight.shape[0]), int(targets[lname].weight.shape[1])

            # 1. Hard SVD null-space projector P_hard = U_null @ U_null.T (AlphaEdit ICLR 2025)
            c0, _ = golden_uncentered_covariance(adapter, gd_examples, gd_occ, lname, batch_size=batch_size)
            evals, evecs = torch.linalg.eigh(c0)
            s_max = float(evals[-1].item()) if len(evals) > 0 else 1.0
            null_mask = evals < (float(svd_threshold) * max(s_max, 1e-12))
            min_keep = max(1, int(math.ceil(0.10 * d_in)))
            if int(null_mask.sum().item()) < min_keep:
                u_null = evecs[:, :min_keep]
            else:
                u_null = evecs[:, null_mask]
            p_hard = (u_null @ u_null.T).to(device=device, dtype=torch.float64)
            null_dim = int(u_null.shape[1])

            # 2. Capture activations & residuals on support (uniform weighting)
            state = capture_layer_state(adapter, examples, (lname,), head_layer=head_layer, batch_size=batch_size)
            log_pred = state["_log_pred"]
            residuals = log_pred - true_logs
            bad_idx = np.where(np.abs(residuals) > float(error_threshold))[0]
            if len(bad_idx) == 0:
                stage_stats.append({"layer": lname, "skipped": True, "null_dim": null_dim, "d_in": d_in})
                continue
            if len(bad_idx) > 2000:
                bad_idx = np.sort(rng.choice(bad_idx, size=2000, replace=False))

            inputs_all = state[lname]["input"].to(device=device, dtype=torch.float64)
            outputs_all = state[lname]["output"].to(device=device, dtype=torch.float64)
            k_bad = inputs_all[bad_idx]
            clean_idx = np.where(np.abs(residuals) <= 0.3)[0]
            if len(clean_idx) > 2000:
                clean_idx = np.sort(rng.choice(clean_idx, size=2000, replace=False))
            k_clean = inputs_all[clean_idx] if len(clean_idx) > 0 else None

            # 3. Desired layer output delta R (exact analytic on linear readout head; 2-sided FD upstream)
            native_target = adapter.native_readout_target(truth_cards, head_layer)
            if lname == head_layer and native_target is not None:
                nat_pred = outputs_all[bad_idx, 0]
                nat_true = torch.tensor(native_target[bad_idx], dtype=torch.float64, device=device)
                target_out_delta = (nat_true - nat_pred).clamp(-residual_clamp, residual_clamp).unsqueeze(1)
            else:
                eff_rank = max(1, min(int(rank), d_out, len(bad_idx)))
                if d_out == 1:
                    directions = torch.ones((1, 1), dtype=torch.float64, device=device)
                else:
                    centered = outputs_all[bad_idx] - outputs_all.mean(dim=0, keepdim=True)
                    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
                    eff_rank = max(1, min(eff_rank, int(vh.shape[0])))
                    directions = vh[:eff_rank].T.contiguous()

                bad_examples = [examples[int(i)] for i in bad_idx]
                use_native = native_target is not None
                if use_native:
                    nat_pred = state[head_layer]["output"][bad_idx, 0].to(device=device, dtype=torch.float64)
                    nat_true = torch.tensor(native_target[bad_idx], dtype=torch.float64, device=device)
                    desired_scalar = (nat_true - nat_pred).clamp(-residual_clamp, residual_clamp)
                else:
                    desired_scalar = torch.tensor(
                        np.clip(true_logs[bad_idx] - log_pred[bad_idx], -residual_clamp, residual_clamp),
                        dtype=torch.float64,
                        device=device,
                    )

                def _probe_delta(delta_vec: Tensor) -> Tensor:
                    outs = []
                    for s in range(0, len(bad_examples), batch_size):
                        b = bad_examples[s : s + batch_size]

                        def _add_hook(vals: Tensor, dv=delta_vec):
                            if vals.ndim == 3:
                                patched = vals.clone()
                                patched[:, 0] = patched[:, 0] + dv.to(vals)
                                return patched
                            return vals + dv.to(vals)

                        lp, caps = adapter.forward_with_hooks(
                            b, (head_layer,) if use_native else (), {lname: _add_hook}
                        )
                        if use_native:
                            outs.append(caps[head_layer]["output"][:, 0].detach().to(device=device, dtype=torch.float64))
                        else:
                            outs.append(torch.as_tensor(lp, dtype=torch.float64, device=device))
                    return torch.cat(outs, dim=0)

                base_rms = float(outputs_all[bad_idx].square().mean().sqrt().item())
                eps = max(0.05, 0.10 * base_rms)
                slopes = torch.zeros((len(bad_idx), directions.shape[1]), dtype=torch.float64, device=device)
                for j in range(directions.shape[1]):
                    vec = directions[:, j].to(dtype=targets[lname].weight.dtype)
                    y_pos = _probe_delta(vec * eps)
                    y_neg = _probe_delta(-vec * eps)
                    slopes[:, j] = (y_pos - y_neg) / (2.0 * eps)
                slope_sq = slopes.square().sum(dim=1)
                damping = max(1e-6, 0.15 * float(slope_sq.median().item()))
                alpha = (desired_scalar / (slope_sq + damping)).unsqueeze(1) * slopes
                target_out_delta = alpha @ directions.T  # [N_bad, d_out]

            # 4. AlphaEdit hard nullspace normal equation (Fang et al., ICLR 2025):
            #    min ||Delta W K_1 - R||^2 + aw * ||Delta W K_p||^2 + mu ||Delta W||^2  s.t. Delta W = V P_hard
            #    Scale ridge mu by unprojected activation energy so hard truncation never causes ill-conditioning.
            kp_bad = k_bad @ p_hard
            n_bad = max(1, len(bad_idx))
            gram = (kp_bad.T @ kp_bad) / n_bad
            if k_clean is not None and len(k_clean) > 0:
                kp_cln = k_clean @ p_hard
                gram = gram + 5.0 * (kp_cln.T @ kp_cln) / max(1, len(k_clean))
            unproj_tr = float((k_bad.square().sum() / n_bad).item()) / max(1, d_in)
            mu = max(1e-6, float(mu_rel) * max(unproj_tr, 1e-6))
            rhs = (target_out_delta.T @ kp_bad) / n_bad  # [d_out, d_in]
            eye = torch.eye(d_in, dtype=torch.float64, device=device)
            delta_w = torch.linalg.solve(gram + mu * eye, rhs.T).T @ p_hard
            if not torch.isfinite(delta_w).all():
                raise ValueError(f"AlphaEdit solver produced non-finite delta on {lname}")

            adapter.apply_delta(lname, delta_w)
            deltas[lname] = delta_w.detach().cpu().double()
            stage_stats.append({
                "layer": lname,
                "bad_n": int(len(bad_idx)),
                "null_dim": null_dim,
                "d_in": d_in,
                "null_frac": round(null_dim / max(1, d_in), 4),
            })
    finally:
        adapter.rollback()

    return deltas, {
        "method": "alphaedit_style",
        "layers": list(chosen),
        "svd_threshold": svd_threshold,
        "mu_rel": mu_rel,
        "uses_backprop": False,
        "stages": stage_stats,
        "fit_s": round(perf_counter() - t0, 2),
    }


def fit_full_ft_lwf_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    steps: int = 120,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    golden_distill_weight: float = 2.0,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], int, dict]:
    """Full-parameter AdamW fine-tuning + unlabeled Golden self-distillation (LwF).

    Returns ``(state_delta, full_model_bytes, meta)`` where ``state_delta`` maps every
    floating-point parameter name to ``W_new - W_old`` (CPU float32) and ``full_model_bytes``
    reports the exact uncompressed float32 storage footprint of the full updated model.
    """
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_y = bridge.target_tensor(np.array([float(r.truth) for r in sup_rows], dtype=np.float64))
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)

    try:
        bridge.model.eval()
        trainable = []
        for p in bridge.model.parameters():
            if p.is_floating_point():
                p.requires_grad_(True)
                trainable.append(p)

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
                opt.zero_grad(set_to_none=True)
                sp = bridge.forward_grad([sup_ex[int(i)] for i in si])
                loss_s = nn.functional.smooth_l1_loss(sp, sup_y[torch.as_tensor(si, device=bridge.device)], beta=0.5)
                gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                loss_g = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                (loss_s + golden_distill_weight * loss_g).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                opt.step()

        state_delta: dict[str, Tensor] = {}
        total_params = 0
        for k, v in bridge.model.state_dict().items():
            if v.is_floating_point():
                diff = (v.detach().cpu().float() - snap[k].float())
                state_delta[k] = diff
                total_params += int(v.numel())
        full_bytes = total_params * 4
    finally:
        _restore_state(bridge.model, snap)

    return state_delta, full_bytes, {
        "method": "full_ft_lwf",
        "trainable_params": total_params,
        "steps": steps,
        "lr": lr,
        "golden_distill_weight": golden_distill_weight,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


@torch.no_grad()
def apply_full_state_delta(model: nn.Module, state_delta: dict[str, Tensor]) -> dict[str, Tensor]:
    """Apply a full ``state_delta`` in place and return the clean snapshot for rollback."""
    snap = _snapshot_state(model)
    new_state = {}
    for k, v in model.state_dict().items():
        if k in state_delta:
            new_state[k] = v + state_delta[k].to(device=v.device, dtype=v.dtype)
        else:
            new_state[k] = v
    model.load_state_dict(new_state, strict=True)
    return snap


def fit_ddup_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    steps: int = 120,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    alpha_kd: float = 0.70,
    ood_error_threshold: float = 0.50,
    ks_alpha: float = 0.05,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[dict[str, Tensor], int, dict]:
    """DDUp baseline (Kurmanji & Triantafillou, SIGMOD 2023): Detect, Distill and Update.

    Two-stage OOD updating paradigm faithfully adapted for learned cardinality estimators:
      1. **Detect**: Two-sample Kolmogorov-Smirnov test comparing incoming support error
         distribution against the in-distribution reference baseline to trigger updates
         only under statistically significant OOD shift (``p < ks_alpha``).
      2. **Distill & Update**: Freezes the original model as Teacher ``f_T`` and updates
         Student ``f_S`` via backpropagation with cosine annealing on the convex objective
         ``(1 - alpha_kd) * L_new(f_S(x_ood), y_ood) + alpha_kd * L_KD(f_S(x_old), f_T(x_old))``
         combining OOD supervision with replay-buffer knowledge distillation.
    """
    t0 = perf_counter()
    bridge = make_bridge(adapter)
    snap = _snapshot_state(bridge.model)

    sup_ex = [r.example for r in sup_rows]
    sup_truth = np.array([float(r.truth) for r in sup_rows], dtype=np.float64)
    sup_y = bridge.target_tensor(sup_truth)
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))
    gd_teacher = _compute_teacher_outputs(bridge, gd_examples)
    sup_teacher = _compute_teacher_outputs(bridge, sup_ex)

    # Stage 1: Statistical OOD Detection via two-sample KS test on residual magnitudes
    sup_abs_err = torch.abs(sup_teacher - sup_y).detach().cpu().numpy()
    id_ref = sup_abs_err[sup_abs_err < float(ood_error_threshold)]
    if len(id_ref) < 10:
        # Reference low-error half-normal baseline when all incoming rows are OOD
        rng_ref = np.random.default_rng(seed)
        id_ref = np.abs(rng_ref.normal(0.0, 0.25, size=max(64, len(sup_abs_err))))
    # In scipy.stats.ks_2samp(x, y, alternative="less"), H1 is F_x(t) < F_y(t),
    # i.e. x (incoming error distribution) is stochastically LARGER than y (in-distribution ref).
    ks_res = ks_2samp(sup_abs_err, id_ref, alternative="less")
    ks_stat = float(ks_res.statistic)
    ks_pval = float(ks_res.pvalue)
    ood_mask = sup_abs_err >= float(ood_error_threshold)
    ood_frac = float(np.mean(ood_mask)) if len(ood_mask) else 0.0
    ood_detected = bool(
        ks_pval < float(ks_alpha)
        and float(np.mean(sup_abs_err)) > float(np.mean(id_ref))
        and ood_frac >= 0.05
    )

    if not ood_detected:
        return {}, 0, {
            "method": "ddup",
            "ood_detected": False,
            "ks_stat": round(ks_stat, 5),
            "ks_p_value": ks_pval,
            "ood_fraction": round(ood_frac, 4),
            "alpha_kd": float(alpha_kd),
            "uses_backprop": True,
            "fit_s": round(perf_counter() - t0, 2),
        }

    # Prioritize OOD-detected subset (blended with full support for smooth manifold transition)
    ood_indices = np.where(ood_mask)[0]
    id_indices = np.where(~ood_mask)[0]
    if len(ood_indices) < 8:
        ood_indices = np.arange(len(sup_ex))

    # Stage 2: Teacher-Student Knowledge Distillation + Replay Buffer Update
    try:
        bridge.model.eval()
        trainable = []
        for p in bridge.model.parameters():
            if p.is_floating_point():
                p.requires_grad_(True)
                trainable.append(p)

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
        rng = np.random.default_rng(seed)
        with torch.enable_grad():
            for _ in range(steps):
                n_ood_b = min(batch_size, len(ood_indices))
                si_ood = rng.choice(ood_indices, size=n_ood_b, replace=(len(ood_indices) < batch_size))
                gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)

                opt.zero_grad(set_to_none=True)
                sp_ood = bridge.forward_grad([sup_ex[int(i)] for i in si_ood])
                loss_new = nn.functional.smooth_l1_loss(
                    sp_ood, sup_y[torch.as_tensor(si_ood, device=bridge.device)], beta=0.5
                )

                gp = bridge.forward_grad([gd_examples[int(i)] for i in gi])
                loss_kd = nn.functional.mse_loss(gp, gd_teacher[torch.as_tensor(gi, device=bridge.device)])
                # Also distill on clean in-distribution support replay when present
                if len(id_indices) >= 16:
                    si_id = rng.choice(id_indices, size=min(batch_size // 2, len(id_indices)), replace=False)
                    sp_id = bridge.forward_grad([sup_ex[int(i)] for i in si_id])
                    loss_kd = 0.75 * loss_kd + 0.25 * nn.functional.mse_loss(
                        sp_id, sup_teacher[torch.as_tensor(si_id, device=bridge.device)]
                    )

                loss = (1.0 - float(alpha_kd)) * loss_new + float(alpha_kd) * loss_kd
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                opt.step()
                sched.step()

        state_delta: dict[str, Tensor] = {}
        total_params = 0
        for k, v in bridge.model.state_dict().items():
            if v.is_floating_point():
                state_delta[k] = v.detach().cpu().float() - snap[k].float()
                total_params += int(v.numel())
        full_bytes = total_params * 4
    finally:
        _restore_state(bridge.model, snap)

    return state_delta, full_bytes, {
        "method": "ddup",
        "ood_detected": True,
        "ks_stat": round(ks_stat, 5),
        "ks_p_value": ks_pval,
        "ood_fraction": round(ood_frac, 4),
        "alpha_kd": float(alpha_kd),
        "trainable_params": total_params,
        "steps": steps,
        "lr": lr,
        "uses_backprop": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


class LIMAOCompositionHead(nn.Module):
    """Attention-based modular composition network (LIMAO, PVLDB 2025).

    Composes Module 0 (the frozen base estimator with zero residual) and ``M`` newly
    spawned specialist sub-networks via scaled dot-product attention over query features.
    """

    def __init__(self, in_dim: int, num_modules: int = 4, module_hidden: int = 64, attn_dim: int = 64):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_modules = int(num_modules)
        self.attn_dim = int(attn_dim)
        self.in_norm = nn.LayerNorm(self.in_dim)

        # Scaled dot-product attention router across (base module 0 + M specialist modules)
        self.query_proj = nn.Linear(self.in_dim, self.attn_dim)
        self.module_keys = nn.Parameter(torch.randn(self.num_modules + 1, self.attn_dim) * 0.05)

        # M independent modular sub-networks predicting specialized log-cardinality corrections
        self.modules_list = nn.ModuleList()
        for _ in range(self.num_modules):
            fc1 = nn.Linear(self.in_dim, module_hidden)
            fc2 = nn.Linear(module_hidden, 1)
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
            self.modules_list.append(nn.Sequential(fc1, nn.GELU(), fc2))

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(composed_log_delta, attention_weights)``."""
        hn = self.in_norm(h)
        q = self.query_proj(hn)                                       # (B, attn_dim)
        logits = (q @ self.module_keys.T) / math.sqrt(self.attn_dim)  # (B, M+1)
        weights = torch.softmax(logits, dim=-1)                       # (B, M+1)

        # Module 0 is the frozen base estimator (0 residual delta); modules 1..M are specialists
        zero_base = torch.zeros((hn.shape[0], 1), dtype=hn.dtype, device=hn.device)
        spec_outs = [mod(hn) for mod in self.modules_list]
        all_deltas = torch.cat([zero_base, *spec_outs], dim=-1)       # (B, M+1)
        composed = torch.sum(weights * all_deltas, dim=-1)            # (B,)
        return composed, weights


class LIMAOModularWrapper:
    """Runtime wrapper composing a frozen BaseCardAdapter with LIMAO attention modules."""

    def __init__(
        self,
        adapter: BaseCardAdapter,
        head: LIMAOCompositionHead,
        feature_layer: str,
        *,
        clamp_delta: float = 8.0,
    ):
        self.adapter = adapter
        self.head = head.eval()
        self.feature_layer = str(feature_layer)
        self.clamp_delta = float(clamp_delta)

    @property
    def device(self) -> torch.device:
        return next(self.head.parameters()).device

    @torch.no_grad()
    def predict_cardinalities(self, batch: Sequence[Any]) -> np.ndarray:
        base_log, caps = self.adapter.forward_with_hooks(batch, (self.feature_layer,))
        feat = caps[self.feature_layer]["output"]
        if feat.ndim == 3:
            feat = feat[:, 0]
        feat = feat.to(device=self.device, dtype=torch.float32)
        delta_t, _ = self.head(feat)
        delta_np = np.clip(delta_t.detach().cpu().numpy().astype(np.float64), -self.clamp_delta, self.clamp_delta)
        log_pred = np.clip(np.asarray(base_log, dtype=np.float64) + delta_np, 0.0, 35.0)
        return np.maximum(1.0, np.exp(log_pred))


def fit_limao_modular_baseline(
    adapter: BaseCardAdapter,
    sup_rows: Sequence[Any],
    gd_examples: Sequence[Any],
    gd_weights: Sequence[float | int] | None = None,
    *,
    feature_layer: str | None = None,
    num_modules: int = 4,
    module_hidden: int = 64,
    attn_dim: int = 64,
    steps: int = 180,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    replay_weight: float = 3.0,
    base_gate_reg: float = 0.15,
    batch_size: int = 128,
    seed: int = 20261206,
) -> tuple[LIMAOModularWrapper, int, dict]:
    """LIMAO modular lifelong learning baseline (Zhang, Xie & Sabek, PVLDB 2025).

    Strictly freezes the original cardinality estimator as Module 0, spawns ``num_modules``
    specialist sub-networks over the penultimate fixed-dimension bottleneck, and trains an
    attention-based modular composition router using experience replay (support + Golden).
    """
    t0 = perf_counter()
    targets = adapter.get_surgical_targets()
    head_layer = adapter.default_head_layer()
    if feature_layer is None:
        diag = [n for n in adapter.default_diagnostic_layers() if n in targets and n != head_layer]
        pre = diag if diag else [n for n in targets if n != head_layer]
        high_dim_pre = [n for n in pre if int(targets[n].weight.shape[0]) >= 8]
        chosen_pool = high_dim_pre if high_dim_pre else pre
        feature_layer = chosen_pool[-1] if chosen_pool else head_layer

    device = targets[head_layer].weight.device
    sup_ex = [r.example for r in sup_rows]
    sup_truth = np.array([float(r.truth) for r in sup_rows], dtype=np.float64)
    sup_true_log = np.log(np.maximum(1.0, sup_truth))

    # Extract frozen base features & log-cardinalities once (strictly frozen backbone!)
    sup_state = capture_layer_state(adapter, sup_ex, (feature_layer,), head_layer=head_layer, batch_size=batch_size)
    sup_h = sup_state[feature_layer]["output"].to(device=device, dtype=torch.float32)
    sup_base_log = np.asarray(sup_state["_log_pred"], dtype=np.float64)
    sup_res_y = torch.as_tensor(np.clip(sup_true_log - sup_base_log, -8.0, 8.0), dtype=torch.float32, device=device)

    gd_state = capture_layer_state(adapter, gd_examples, (feature_layer,), head_layer=head_layer, batch_size=batch_size)
    gd_h = gd_state[feature_layer]["output"].to(device=device, dtype=torch.float32)
    gd_probs = _normalize_weights(gd_weights, len(gd_examples))

    torch.manual_seed(seed)
    comp_head = LIMAOCompositionHead(
        in_dim=int(sup_h.shape[1]),
        num_modules=num_modules,
        module_hidden=module_hidden,
        attn_dim=attn_dim,
    ).to(device)
    comp_head.train()

    opt = torch.optim.AdamW(comp_head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)

    with torch.enable_grad():
        for _ in range(steps):
            si = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
            gi = rng.choice(len(gd_examples), size=min(batch_size, len(gd_examples)), replace=True, p=gd_probs)
            si_t = torch.as_tensor(si, dtype=torch.long, device=device)
            gi_t = torch.as_tensor(gi, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            pred_s, _ws = comp_head(sup_h[si_t])
            loss_new = nn.functional.smooth_l1_loss(pred_s, sup_res_y[si_t], beta=0.5)

            pred_g, wg = comp_head(gd_h[gi_t])
            loss_replay = nn.functional.mse_loss(pred_g, torch.zeros_like(pred_g))
            # Encourage attention router to preserve base Module 0 on historical replay queries
            loss_gate = torch.mean(-torch.log(torch.clamp(wg[:, 0], min=1e-6)))
            loss = loss_new + float(replay_weight) * loss_replay + float(base_gate_reg) * loss_gate
            loss.backward()
            torch.nn.utils.clip_grad_norm_(comp_head.parameters(), 5.0)
            opt.step()
            sched.step()

    comp_head.eval().requires_grad_(False)
    module_params = int(sum(p.numel() for p in comp_head.parameters()))
    module_bytes = module_params * 4
    wrapper = LIMAOModularWrapper(adapter, comp_head, feature_layer)
    return wrapper, module_bytes, {
        "method": "limao_modular",
        "feature_layer": feature_layer,
        "num_modules": int(num_modules),
        "module_hidden": int(module_hidden),
        "attn_dim": int(attn_dim),
        "module_params": module_params,
        "module_bytes": module_bytes,
        "steps": steps,
        "lr": lr,
        "replay_weight": float(replay_weight),
        "uses_backprop": True,
        "adds_runtime_module": True,
        "fit_s": round(perf_counter() - t0, 2),
    }


__all__ = [
    "DifferentiableBridge",
    "LIMAOCompositionHead",
    "LIMAOModularWrapper",
    "apply_full_state_delta",
    "fit_adam_nscl_ogd_baseline",
    "fit_adamw_matched_baseline",
    "fit_alphaedit_style_baseline",
    "fit_ddup_baseline",
    "fit_ewc_lwf_baseline",
    "fit_full_ft_lwf_baseline",
    "fit_limao_modular_baseline",
    "fit_lora_matched_baseline",
    "make_bridge",
]
