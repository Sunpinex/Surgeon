"""Budgeted correction fitting. Only local patch parameters enter the optimizer."""
from contextlib import contextmanager
import time

import torch
from torch.nn import functional as F

from .ops import bounded, pack


@contextmanager
def frozen_base(adapter):
    params = list(adapter.model.parameters())
    previous = [parameter.requires_grad for parameter in params]
    try:
        for parameter in params:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, previous_value in zip(params, previous):
            parameter.requires_grad_(previous_value)


def build_l2(adapter, support, golden, kind, layer, cfg):
    started = time.monotonic()
    seconds = bounded(cfg, "seconds", 120., 0.01, 120.)
    deadline = started + seconds
    steps = bounded(cfg, "steps", 40, 1, 5000, integer=True)
    batch_size = bounded(cfg, "batch_size", 16, 1, 256, integer=True)
    lr = bounded(cfg, "lr", 0.002, 1e-7, 0.1)
    anchor = bounded(cfg, "golden_weight", 3., 0.001, 1e4)
    seed = bounded(cfg, "seed", 42, 0, 2**31 - 1, integer=True)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    modules = adapter.get_named_linear_modules()
    device = modules[layer].weight.device
    def boundary():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.monotonic() < deadline

    def param(*dims, scale=1.):
        return torch.nn.Parameter((torch.randn(dims, generator=rng)*scale).to(device))

    def zero(*dims):
        return torch.nn.Parameter(torch.zeros(dims, device=device))

    def take(rows):
        ids = torch.randperm(len(rows), generator=rng)[:batch_size].tolist()
        return [rows[i] for i in ids]

    def ensure_time():
        if not boundary():
            raise TimeoutError("L2 repair exceeded its wall-time budget during feature preparation")

    def cached_features(rows):
        scores, features = [], []
        with torch.no_grad():
            for i in range(0, len(rows), batch_size):
                ensure_time()
                batch = rows[i:i + batch_size]
                scores.append(adapter.forward_tensor(batch).detach().reshape(-1))
                features.append(adapter.residual_features(batch).detach())
        return torch.cat(scores), torch.cat(features)

    def target(rows):
        if any(row.cardinality is None for row in rows):
            raise ValueError("L2 requires cardinality labels on support queries")
        return torch.log1p(torch.tensor([row.cardinality for row in rows], device=device, dtype=torch.float32))

    handles, factors = [], {}
    full_target = target(support)
    last_loss = last_drift = None
    completed = 0
    with frozen_base(adapter):
        try:
            if kind == "L2_residual":
                z1, x1 = cached_features(support)
                _, x0 = cached_features(golden)
                ref = torch.cat((x1, x0))
                mean, std = ref.mean(0), ref.std(0, unbiased=False).clamp_min(0.01)
                x1, x0 = (x1 - mean) / std, (x0 - mean) / std
                dim = x1.size(1)
                width = bounded(cfg, "hidden", 6, 1, 64, integer=True)
                w1, b1, w2, b2 = param(width, dim, scale=dim**-0.5), zero(width), zero(2, width), zero(2)
                params = [w1, b1, w2, b2]
                def correction(x):
                    h = F.linear(x, w1, b1).tanh()
                    delta, gate = F.linear(h, w2, b2).unbind(-1)
                    return delta * gate.sigmoid()
                def objectives():
                    idx = torch.randperm(len(support), generator=rng)[:batch_size].to(device)
                    ids0 = torch.randperm(len(golden), generator=rng)[:batch_size].to(device)
                    return F.mse_loss(z1[idx]+correction(x1[idx]), full_target[idx]), correction(x0[ids0]).square().mean()
            else:
                raw_rank = bounded(cfg, "rank", 4, 1, 8, integer=True)
                other = cfg.get("second_layer")
                names = [layer] if other is None else [layer, other]
                if any(not isinstance(name, str) or name not in modules for name in names) or len(set(names)) != len(names):
                    raise ValueError("LoRA targets must be distinct named linear layers")
                for name in names:
                    module = modules[name]
                    rank = min(raw_rank, module.in_features, module.out_features)
                    factors[name] = (param(rank, module.in_features, scale=module.in_features**-0.5), zero(module.out_features, rank))
                # Golden references are obtained before installing any trainable effects.
                ref0 = []
                with torch.no_grad():
                    for i in range(0, len(golden), batch_size):
                        ensure_time()
                        ref0.append(adapter.forward_tensor(golden[i:i + batch_size]).detach().reshape(-1))
                z0 = torch.cat(ref0)
                for name, (a, b) in factors.items():
                    def add(_module, args, out, a=a, b=b):
                        return out + F.linear(F.linear(args[0], a), b)
                    handles.append(modules[name].register_forward_hook(add))
                params = [p for pair in factors.values() for p in pair]
                def objectives():
                    rows = take(support)
                    ids = torch.randperm(len(golden), generator=rng)[:batch_size].tolist()
                    gold_pred = adapter.forward_tensor([golden[i] for i in ids]).reshape(-1)
                    return F.mse_loss(adapter.forward_tensor(rows).reshape(-1), target(rows)), F.mse_loss(gold_pred, z0[ids])

            optimizer = torch.optim.Adam(params, lr=lr)
            longest_step = 0.
            for _ in range(steps):
                if not boundary():
                    break
                step_start = time.monotonic()
                # Leave room to serialize a completed fit before its deadline.
                if completed and step_start + 1.5 * longest_step + 0.02 >= deadline:
                    break
                optimizer.zero_grad(set_to_none=True)
                loss1, drift = objectives()
                loss = loss1 + anchor * drift
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite L2 training loss")
                loss.backward()
                if not boundary():
                    break
                optimizer.step()
                if not boundary():
                    # No patch is returned after an over-budget optimizer step.
                    raise TimeoutError("L2 optimizer step exceeded the wall-time budget")
                completed += 1
                last_loss, last_drift = loss1.item(), drift.item()
                longest_step = max(longest_step, time.monotonic() - step_start)
            if not completed:
                raise TimeoutError("L2 budget expired before completing an update")
            if kind == "L2_residual":
                spec = {"kind": "residual", "mean": pack(mean), "scale": pack(std),
                        "w1": pack(w1), "b1": pack(b1), "w2": pack(w2), "b2": pack(b2)}
            else:
                spec = {"kind": "lora", "layers": [{"layer": name, "a": pack(a), "b": pack(b)}
                                                for name, (a, b) in factors.items()]}
            if not boundary():
                raise TimeoutError("L2 fitting exceeded the wall-time budget; candidate discarded")
            return spec, {"steps": completed, "trainable_parameters": sum(p.numel() for p in params),
                          "fit_seconds": time.monotonic()-started, "budget_seconds": seconds,
                          "last_support_mse": last_loss, "last_golden_drift_mse": last_drift}
        finally:
            for handle in handles:
                handle.remove()
