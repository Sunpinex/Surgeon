"""Pure tensor operations and a closed schema for serializable repair specifications."""
import json
import math

import torch
from torch.nn import functional as F


def apply_residual(features, spec):
    def get(k):
        return torch.as_tensor(spec[k], dtype=features.dtype, device=features.device)
    x = (features - get("mean")) / get("scale")
    hidden = torch.tanh(F.linear(x, get("w1"), get("b1")))
    value, gate = F.linear(hidden, get("w2"), get("b2")).unbind(-1)
    return value * gate.sigmoid()


def clamp_activation(output, spec):
    def get(k):
        return torch.as_tensor(spec[k], dtype=output.dtype, device=output.device)
    directions = get("directions")
    projection = (output - get("center")) @ directions.T
    excess = projection.sign() * (projection.abs() - get("threshold")).clamp_min(0)
    return output - float(spec["alpha"]) * (excess @ directions)


def _tensor(spec, key, shape=None):
    try:
        values = torch.tensor(spec[key], dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid array in {key}") from exc
    if values.numel() == 0 or not values.isfinite().all():
        raise ValueError(f"empty or nonfinite {key}")
    if shape is not None and tuple(values.shape) != shape:
        raise ValueError(f"{key}: expected shape {shape} but got {tuple(values.shape)}")
    return values


def validate_patch(spec, linears, residual_dim=None):
    """Validate the entire JSON patch before any mutation of a staged model."""
    if not isinstance(spec, dict):
        raise ValueError("expected a JSON repair object")
    # Limit persisted specs and reject custom Python objects or non-finite JSON.
    try:
        nbytes = len(json.dumps(spec, separators=(",", ":"), allow_nan=False).encode())
    except (ValueError, TypeError) as exc:
        raise ValueError("repair spec must contain finite JSON values") from exc
    if nbytes > 32 * 1024 * 1024:
        raise ValueError("repair specification exceeds 32 MiB")
    kind = spec.get("kind")
    keys = {"cartesian": set(), "filtered_cartesian": set(), "weight_delta": {"layer", "delta"},
            "row_scale": {"layer", "factors"}, "lora": {"layers"},
            "residual": {"mean", "scale", "w1", "b1", "w2", "b2"},
            "activation_clamp": {"layer", "directions", "center", "threshold", "alpha"}}
    if kind not in keys or set(spec) != keys[kind] | {"kind"}:
        raise ValueError("unknown repair kind or invalid repair fields")

    def layer(entry):
        key = entry["layer"]
        if not isinstance(key, str) or key not in linears:
            raise ValueError(f"unknown linear target {key!r}")
        return linears[key]

    if kind == "weight_delta":
        _tensor(spec, "delta", tuple(layer(spec).weight.shape))
    elif kind == "row_scale":
        if not (_tensor(spec, "factors", (layer(spec).out_features,)) > 0).all():
            raise ValueError("row scaling must preserve signs")
    elif kind == "lora":
        targets = spec["layers"]
        if not isinstance(targets, list) or not 1 <= len(targets) <= 2:
            raise ValueError("expected one or two low-rank updates")
        seen = set()
        for entry in targets:
            if set(entry) != {"layer", "a", "b"}:
                raise ValueError("invalid low-rank update")
            module = layer(entry)
            a = _tensor(entry, "a")
            if a.ndim != 2 or not 1 <= a.size(0) <= min(module.out_features, module.in_features) or a.size(1) != module.in_features:
                raise ValueError("invalid low-rank input factor")
            _tensor(entry, "b", (module.out_features, a.size(0)))
            if entry["layer"] in seen:
                raise ValueError("duplicate low-rank target")
            seen.add(entry["layer"])
    elif kind == "activation_clamp":
        dim = layer(spec).out_features
        directions = _tensor(spec, "directions")
        if directions.ndim != 2 or directions.size(1) != dim or directions.size(0) > min(dim, 16):
            raise ValueError("invalid clamp directions")
        rank = directions.size(0)
        if not torch.allclose(directions @ directions.T, torch.eye(rank), atol=1e-4, rtol=1e-4):
            raise ValueError("clamp directions must be orthonormal")
        _tensor(spec, "center", (dim,))
        if (_tensor(spec, "threshold", (rank,)) < 0).any():
            raise ValueError("negative clamp threshold")
        if not isinstance(spec["alpha"], (int, float)) or not 0 <= spec["alpha"] <= 1:
            raise ValueError("clamp alpha must lie in [0,1]")
    elif kind == "residual":
        w1 = _tensor(spec, "w1")
        if w1.ndim != 2 or not 1 <= w1.size(0) <= 64 or (residual_dim is not None and w1.size(1) != residual_dim):
            raise ValueError("invalid residual feature or hidden width")
        hidden, dim = w1.shape
        for key, shape in (("mean", (dim,)), ("scale", (dim,)), ("b1", (hidden,)), ("w2", (2, hidden)), ("b2", (2,))):
            _tensor(spec, key, shape)
        if (_tensor(spec, "scale") <= 0).any():
            raise ValueError("residual normalization scale must be positive")
    return nbytes


def bounded(config, name, default, low, high, integer=False):
    value = config.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def pack(tensor):
    return tensor.detach().to(device="cpu", dtype=torch.float32).tolist()
