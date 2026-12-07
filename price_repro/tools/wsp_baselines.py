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


__all__ = [
    "DifferentiableBridge",
    "apply_full_state_delta",
    "fit_adam_nscl_ogd_baseline",
    "fit_adamw_matched_baseline",
    "fit_alphaedit_style_baseline",
    "fit_ewc_lwf_baseline",
    "fit_full_ft_lwf_baseline",
    "fit_lora_matched_baseline",
    "make_bridge",
]
