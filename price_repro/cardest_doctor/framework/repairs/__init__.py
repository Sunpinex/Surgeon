"""Construct staged candidates using only the visible support and Golden anchors."""
import time

from .l1_weight_surgery import build_l1
from .l2_lightweight_train import build_l2
from .l3_inference_guard import build_l3
from .ops import validate_patch

_COMMON_L2 = {"steps", "seconds", "batch_size", "lr", "golden_weight", "seed"}
REPAIR_CONFIG = {
    "L1_ablate": {"rank", "alpha", "ridge"},
    "L1_kv_inject": {"alpha", "ridge", "mu"},
    "L1_tau_norm": {"tau", "alpha"},
    "L2_residual": _COMMON_L2 | {"hidden"},
    "L2_lora": _COMMON_L2 | {"rank", "second_layer"},
    "L3_guard": set(),
    "L3_clamp": {"rank", "quantile", "alpha"},
}


def build_candidate(adapter, support, golden, kind, layer=None, config=None, *, l1_cache=None):
    """Return (finite JSON patch, measured construction costs), leaving adapter unchanged.

    Publish/stage the result separately via adapter.apply_patch(spec) before judging.
    """
    start = time.monotonic()
    cfg = {} if config is None else config
    if kind not in REPAIR_CONFIG or not isinstance(cfg, dict) or set(cfg) - REPAIR_CONFIG[kind]:
        raise ValueError(f"unknown repair kind or configuration for {kind}")
    if kind == "L3_guard":
        spec, metrics = build_l3(adapter, support, golden, kind, None, cfg)
        nbytes = validate_patch(spec, {})
        return spec, {"level": kind, "seconds": time.monotonic()-start, "spec_bytes": nbytes, "extra_bytes": nbytes}
    modules = adapter.get_named_linear_modules()
    if not modules:
        raise ValueError("repair requires named linear layers")
    if layer is None:
        layer = next(reversed(modules))
    if not isinstance(layer, str) or layer not in modules:
        raise ValueError("unknown named linear layer")
    if not len(support) or not len(golden):
        raise ValueError("support and Golden examples are required")
    if kind.startswith("L1"):
        spec, metrics = build_l1(adapter, support, golden, kind, layer, cfg,
                                 capture_inputs=l1_cache.capture if l1_cache is not None else None)
    else:
        builder = {"L2": build_l2, "L3": build_l3}[kind[:2]]
        spec, metrics = builder(adapter, support, golden, kind, layer, cfg)
    nbytes = validate_patch(spec, modules)
    return spec, {**metrics, "level": kind, "seconds": time.monotonic()-start, "spec_bytes": nbytes, "extra_bytes": nbytes}
