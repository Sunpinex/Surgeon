"""Inference-only bounds and Golden-centered projection thresholds."""
import torch

from .l1_weight_surgery import capture, principal_directions
from .ops import bounded, pack


def build_l3(adapter, support, golden, kind, layer, cfg):
    if kind == "L3_guard":
        if ("filtered_cartesian" in adapter.capabilities and all(len(rows) for rows in (support, golden))
                and all(getattr(row, "filtered_cartesian_bound", None) is not None
                        for rows in (support, golden) for row in rows)):
            return {"kind": "filtered_cartesian"}, {}
        return {"kind": "cartesian"}, {}
    module = adapter.get_named_linear_modules()[layer]
    _, normal, _ = capture(adapter, golden, module)
    _, bad, _ = capture(adapter, support, module)
    rank = bounded(cfg, "rank", 1, 1, min(16, *bad.shape), integer=True)
    quantile = bounded(cfg, "quantile", 0.99, 0.5, 1.)
    alpha = bounded(cfg, "alpha", 0.5, 0, 1.)
    center = normal.mean(0)
    dirs = principal_directions(bad - center, rank)
    projections = ((normal - center) @ dirs.T).abs()
    threshold = projections.quantile(quantile, dim=0)
    return {"kind": "activation_clamp", "layer": layer, "directions": pack(dirs), "center": pack(center),
            "threshold": pack(threshold), "alpha": alpha}, {"support_tokens": len(bad), "golden_tokens": len(normal)}
