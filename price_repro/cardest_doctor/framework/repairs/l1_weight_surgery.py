"""Closed-form interventions in linear-layer output and input spaces."""
from collections import defaultdict
from contextlib import nullcontext

import torch

from .ops import bounded, pack
from .l2_lightweight_train import frozen_base


def capture(adapter, rows, module, *, jacobian=False):
    """Collect aligned input/output tokens without sampling pad tokens.

    Examples with matching token counts share a batch. The output Jacobian is
    computed per token; gradients over a sum separate because examples do not interact.
    Captured tensors stay on the model device for float64 linear algebra.
    Freeze the backbone for Jacobians so autograd only tracks dependencies
    after the selected activation.
    """
    groups = defaultdict(list)
    batch_key = getattr(adapter, "repair_batch_key", None)
    for index, row in enumerate(rows):
        groups[batch_key(row) if batch_key else index].append(row)
    keys, values, corrections = [], [], []
    def hook(_module, args, result):
        # Force a differentiable output even if the adapter freezes every parameter.
        if jacobian and not result.requires_grad:
            result = result.detach().requires_grad_(True)
        state.append((args[0], result))
        return result
    handle = module.register_forward_hook(hook)
    try:
        with frozen_base(adapter) if jacobian else nullcontext():
            for members in groups.values():
                for start in range(0, len(members), 32):
                    batch = members[start:start + 32]
                    state = []
                    with torch.set_grad_enabled(jacobian):
                        pred = adapter.forward_tensor(batch).reshape(-1)
                        if len(state) != 1:
                            raise ValueError("selected linear must be called exactly once in each forward pass")
                        x, y = state[0]
                        if x.ndim < 2 or x.size(0) != len(batch):
                            raise ValueError("expected batch-major linear activations")
                        if x.numel() == 0:
                            continue
                        if jacobian:
                            if not pred.requires_grad:
                                raise ValueError("target activation does not influence model output")
                            gradient, = torch.autograd.grad(pred.sum(), y, allow_unused=True)
                            if gradient is None:
                                raise ValueError("target activation does not influence model output")
                            if any(row.cardinality is None for row in batch):
                                raise ValueError("KV injection requires support labels")
                            target = torch.log1p(pred.new_tensor([row.cardinality for row in batch]))
                            g = gradient.detach().reshape(len(batch), -1, y.size(-1))
                            norm2 = g.square().sum(dim=(1, 2))
                            coeff = (target - pred.detach()) / norm2.clamp_min(1e-12)
                            corrections.append((g * coeff[:, None, None]).reshape(-1, y.size(-1)).double())
                        keys.append(x.detach().reshape(-1, x.size(-1)).double())
                        values.append(y.detach().reshape(-1, y.size(-1)).double())
    finally:
        handle.remove()
    if not keys:
        raise ValueError("no valid tokens at selected layer")
    return torch.cat(keys), torch.cat(values), torch.cat(corrections) if corrections else None


class L1CaptureCache:
    """Reuse exact captures for one target layer within a fixed estimator state."""

    def __init__(self, adapter, support, golden, *, max_bytes=64 * 1024 * 1024):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("capture cache size must be a nonnegative integer")
        self._adapter = adapter
        self._splits = ((support, tuple(support)), (golden, tuple(golden)))
        self._max_bytes = max_bytes
        self.clear()

    def clear(self):
        self._module = None
        self._entries = {}
        self._bytes = 0

    def capture(self, adapter, rows, module, *, jacobian=False):
        if adapter is not self._adapter:
            raise ValueError("capture cache belongs to a different estimator")
        for index, (sequence, original_rows) in enumerate(self._splits):
            if rows is sequence:
                if len(rows) != len(original_rows) or any(a is not b for a, b in zip(rows, original_rows)):
                    raise ValueError("capture cache split rows have changed")
                break
        else:
            raise ValueError("capture cache only accepts its bound support and Golden splits")
        if self._module is not module:
            self.clear()
            self._module = module
        key = (index, jacobian)
        if key in self._entries:
            return self._entries[key]

        result = capture(adapter, rows, module, jacobian=jacobian)
        size = sum(tensor.numel() * tensor.element_size() for tensor in result if tensor is not None)
        if size <= self._max_bytes - self._bytes:
            self._entries[key] = result
            self._bytes += size
        return result


def principal_directions(values, rank):
    if rank > min(values.shape):
        raise ValueError("rank exceeds available activation samples or width")
    # Use the smaller dimension when finding directions in wide activation spaces.
    if values.size(0) < values.size(1):
        _, _, vt = torch.linalg.svd(values, full_matrices=False)
        return vt[:rank]
    _, vecs = torch.linalg.eigh(values.T @ values)
    return vecs[:, -rank:].T.flip(0)


def build_l1(adapter, support, golden, kind, layer, cfg, *, capture_inputs=None):
    module = adapter.get_named_linear_modules()[layer]
    weight = module.weight.detach().double()
    alpha = bounded(cfg, "alpha", 0.2, 0, 1)
    if kind == "L1_tau_norm":
        tau = bounded(cfg, "tau", 0.5, 0, 1)
        norms = weight.norm(dim=1)
        good = norms > 1e-12
        if not good.any():
            raise ValueError("linear weights contain no nonzero row")
        median = norms[good].quantile(0.5)
        scale = (median / norms.clamp_min(1e-12)).pow(tau)
        factors = torch.where(good, 1 + alpha * (scale - 1), torch.ones_like(scale))
        return {"kind": "row_scale", "layer": layer, "factors": pack(factors)}, {"median_row_norm": median.item()}

    ridge = bounded(cfg, "ridge", 0.01, 1e-8, 1e6)
    collect = capture if capture_inputs is None else capture_inputs
    k0, v0, _ = collect(adapter, golden, module)
    k1, v1, residual = collect(adapter, support, module, jacobian=kind == "L1_kv_inject")
    eye = torch.eye(k0.size(1), dtype=k0.dtype, device=k0.device)
    cov = (k0.T @ k0) / len(k0)
    projection = torch.linalg.solve(cov + ridge * eye, ridge * eye)
    if kind == "L1_ablate":
        rank = bounded(cfg, "rank", 1, 1, min(16, *weight.shape, *v1.shape), integer=True)
        dirs = principal_directions(v1 - v0.mean(0), rank)
        a, b = dirs @ weight @ projection, -alpha * dirs.T
        delta = b @ a
        spec = {"kind": "lora", "layers": [{"layer": layer, "a": pack(a), "b": pack(b)}]}
    else:
        mu = bounded(cfg, "mu", 1., 1e-8, 1e6)
        # Projected keys solve the multi-output ridge regression in float64.
        projected = k1 @ projection
        inverse_rhs = torch.linalg.solve(projected.T @ projected + mu * eye, projection)
        delta = alpha * (residual.T @ projected) @ inverse_rhs
        spec = {"kind": "weight_delta", "layer": layer, "delta": pack(delta)}
    return spec, {"support_tokens": len(k1), "golden_tokens": len(k0), "delta_fro": delta.norm().item(),
                  "golden_linear_drift_rms": (k0 @ delta.T).square().mean().sqrt().item()}
