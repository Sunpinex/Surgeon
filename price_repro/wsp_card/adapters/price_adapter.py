"""Native PRICE forward adapter for weight-space surgery."""

from collections.abc import Callable, Mapping, Sequence
import json
from math import log1p
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from price.data import Example, collate
from price.engine import load_checkpoint
from price.features import feature_token_keys
from price.model import PRICE
from price.sql import Column, Query

from .base import BaseCardAdapter, LayerCapture


_BOTTLENECKS = {
    "s": "scale_embedding",
    "s'": "scale_encoder",
    "s''": "filter_encoder",
}
_FEATURE_GROUPS = ("join histograms", "directional fanouts", "tables", "filters")
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_FLOAT32_LOG_MAX = log1p(_FLOAT32_MAX)


def price_pg_log_estimate(example: Example) -> float:
    """Return log(1 + PG estimate) after native float32 conversion."""
    estimate = example.pg_estimate
    if not 0 <= estimate <= _FLOAT32_MAX:
        raise ValueError("PG estimate must be finite and fit the native float32 input")
    return log1p(float(np.float32(estimate)))


def aligned_price_features(query: Query, example: Example, *, bins: int = 40,
                           artifact_compat: bool = False) -> tuple[str, np.ndarray]:
    """Return a canonical token layout and a normalized collision vector.

    Compare vectors only within the same database, logical query group and
    returned layout. Fanouts are keyed by directed join endpoints and retain
    duplicate edges. The layout captures every valid token of the unpadded
    example. Counts and padded masks are derived from that layout by collate.
    Probabilities retain their native scale. Nonnegative unbounded features
    use log1p(value) / log1p(float32_max), with the PG estimate included.
    The raw example is retained as supplied for model inference.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError("PRICE alignment requires a positive integer bin count")
    if not query.tables or len(set(query.tables)) != len(query.tables):
        raise ValueError("PRICE alignment requires distinct, nonempty tables")

    def column_key(column: Column) -> tuple[str, str]:
        return column.table, column.name

    join_columns, edges, tables, filter_columns = feature_token_keys(query, artifact_compat=artifact_compat)
    keys_by_group = (
        tuple(map(column_key, join_columns)),
        tuple((column_key(source), column_key(target)) for source, target in edges),
        tables,
        tuple(map(column_key, filter_columns)),
    )
    layout = []
    vector_parts = []
    for index, (name, keys, values, width) in enumerate(zip(
            _FEATURE_GROUPS, keys_by_group, example.features, (bins, bins, 4, bins + 3), strict=True)):
        if isinstance(values, Tensor):
            values = values.detach().to(device="cpu", dtype=torch.float32).numpy()
        matrix = np.asarray(values, dtype=np.float32)
        if not keys and matrix.shape == (0,):
            matrix = matrix.reshape(0, width)
        if matrix.shape != (len(keys), width):
            raise ValueError(f"PRICE {name} must match its {len(keys)} unpadded tokens of width {width}")
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError(f"PRICE {name} require finite nonnegative values")

        # Sorting tied rows by their values preserves the multiset of repeated
        # directional tokens, without changing any model inputs.
        order = sorted(range(len(keys)), key=lambda row: (keys[row], tuple(matrix[row])))
        layout.append([keys[row] for row in order])
        aligned = matrix[order].astype(np.float64)
        if index == 1:
            aligned = np.log1p(aligned) / _FLOAT32_LOG_MAX
        elif index == 2:
            aligned[:, 0] = np.log1p(aligned[:, 0]) / _FLOAT32_LOG_MAX
        if (aligned > 1).any():
            raise ValueError(f"PRICE {name} have probabilities outside [0, 1]")
        vector_parts.append(aligned.ravel())

    layout_sig = json.dumps([bins, layout], ensure_ascii=False, separators=(",", ":"))
    vector_parts.append([price_pg_log_estimate(example) / _FLOAT32_LOG_MAX])
    return layout_sig, np.concatenate(vector_parts)


class PRICEAdapter(BaseCardAdapter):
    """Use the frozen native model architecture with local intervention hooks."""

    def __init__(self, model: PRICE, *, device=None, include_pre_fusion_targets: bool = False):
        self.model = model if device is None else model.to(device)
        self.model.eval().requires_grad_(False)
        self._clean_weights: dict[str, Tensor] = {}
        self._include_pre_fusion_targets = bool(include_pre_fusion_targets)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device="cpu", include_pre_fusion_targets: bool = False):
        """Load weights without changing the checkpoint file."""
        return cls(
            load_checkpoint(path, device=device),
            device=device,
            include_pre_fusion_targets=include_pre_fusion_targets,
        )

    @property
    def device(self):
        return self.model.final_linear2.weight.device

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        blocks = self.model.filter_encoder.blocks
        targets = {
            f"filter_encoder.blocks.{index}.feed_forward.net.2": blocks[index].feed_forward.net[2]
            for index in range(max(0, len(blocks) - 2), len(blocks))
        }
        if self._include_pre_fusion_targets:
            targets["filter_encoder.output"] = self.model.filter_encoder.output
            targets["linear"] = self.model.linear
            targets["output"] = self.model.output
        targets["final_linear2"] = self.model.final_linear2
        return targets

    def get_patchable_bottlenecks(self) -> list[str]:
        return list(_BOTTLENECKS)

    @torch.no_grad()
    def forward_with_hooks(
        self,
        batch: Sequence[Example],
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        raw, captures = self._forward(batch, capture_layers, hook_fns)
        return np.log(np.maximum(1., _decode_cardinalities(raw))), captures

    @torch.no_grad()
    def predict_cardinalities(
        self,
        batch: Sequence[Example],
        *,
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> np.ndarray:
        """Decode native PRICE outputs for the judge's cardinality checks."""
        raw, _ = self._forward(batch, (), hook_fns)
        return _decode_cardinalities(raw)

    def _forward(self, batch, capture_layers, hook_fns):
        if len(batch) == 0:
            raise ValueError("PRICE forward requires at least one query")
        callbacks = dict(hook_fns or {})
        modules = {
            **{key: self.model.get_submodule(name) for key, name in _BOTTLENECKS.items()},
            **self.get_surgical_targets(),
        }
        names = list(dict.fromkeys([*capture_layers, *callbacks]))
        if any(name not in modules for name in names):
            raise ValueError("capture or hook names must be supported PRICE layers")
        if not all(callable(callback) for callback in callbacks.values()):
            raise ValueError("each PRICE forward hook must be callable")
        inputs = tuple(tensor.to(self.device) for tensor in collate(batch, self.model.config.bins))
        mask = inputs[-2]
        captures: dict[str, LayerCapture] = {}
        captured = set(capture_layers)

        def hook_for(name):
            def hook(_module, args, output):
                virtual = name in _BOTTLENECKS
                values = output[:, 0] if virtual else output
                replacement = callbacks.get(name)
                if replacement is not None:
                    values = _replacement(values, replacement(values.clone()))
                    if virtual:
                        output = output.clone()
                        output[:, 0] = values
                    else:
                        output = values

                if name in captured:
                    source = None
                    if name != "s":
                        source = args[0][:, 0] if virtual else args[0]
                    valid = mask if values.ndim == 3 else mask[:, 0]
                    if valid.shape != values.shape[:-1]:
                        raise RuntimeError("PRICE capture and valid-token mask shapes differ")
                    captures[name] = {
                        "input": source.detach().clone() if source is not None else None,
                        "output": values.detach().clone(),
                        "valid_mask": valid.detach().clone(),
                    }
                return output

            return hook

        handles = []
        try:
            for name in names:
                handles.append(modules[name].register_forward_hook(hook_for(name)))
            raw = self.model(*inputs).detach().cpu().double().numpy()
        finally:
            for handle in handles:
                handle.remove()
        if raw.shape != (len(batch),) or not np.isfinite(raw).all():
            raise ValueError("PRICE must return one finite native score per query")
        return raw, captures

    @torch.no_grad()
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        layer = self.get_surgical_targets().get(layer_name)
        if layer is None:
            raise ValueError("layer is outside the WSP PRICE surgical targets")
        if (not isinstance(delta_W, Tensor) or not delta_W.is_floating_point()
                or delta_W.shape != layer.weight.shape):
            raise ValueError("delta must be a real floating point Tensor matching the target weight")
        merged = layer.weight + delta_W.detach().to(layer.weight)
        if not torch.isfinite(merged).all():
            raise ValueError("delta would produce nonfinite PRICE weights")
        if layer_name not in self._clean_weights:
            self._clean_weights[layer_name] = layer.weight.detach().clone()
        layer.weight.copy_(merged)

    @torch.no_grad()
    def rollback(self) -> None:
        targets = self.get_surgical_targets()
        for layer_name, weight in self._clean_weights.items():
            targets[layer_name].weight.copy_(weight)
        self._clean_weights.clear()

    def default_head_layer(self) -> str:
        return "final_linear2"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        targets = self.get_surgical_targets()
        preferred = [name for name in ("filter_encoder.output", "linear", "output") if name in targets]
        rest = [name for name in targets if name != "final_linear2" and name not in preferred]
        chosen = preferred + rest
        return tuple(chosen) if chosen else tuple(targets.keys())

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str) -> np.ndarray | None:
        if head_layer == "final_linear2":
            return 1.0 + np.log1p(np.asarray(truth_cards, dtype=np.float64))
        return None

    def default_surgery_stage_specs(self, *, plan_critical: bool = False) -> tuple[dict, ...]:
        targets = self.get_surgical_targets()
        missing = [name for name in ("linear", "output") if name not in targets]
        if missing:
            raise ValueError(
                "PRICEAdapter must be initialized with include_pre_fusion_targets=True "
                f"for default pre-fusion surgery (missing {missing})"
            )
        if plan_critical:
            return (
                {
                    "layer": "linear",
                    "rank": 16,
                    "lam_rel": 1e-4,
                    "mu_rel": 0.12,
                    "anchor_weight": 5.0,
                    "error_threshold": 1.5,
                    "clean_threshold": 0.3,
                    "residual_clamp": 6.0,
                    "use_soft_nullspace": True,
                    "depth_matched_c0": True,
                    "max_per_sign": 2000,
                    "seed": 42,
                    "width_weight_power": 1.0,
                    "tail_weight_beta": 1.0,
                    "tail_weight_power": 1.0,
                    "tail_weight_tau": 1.5,
                },
                {
                    "layer": "output",
                    "rank": 1,
                    "lam_rel": 1e-4,
                    "mu_rel": 0.08,
                    "anchor_weight": 5.0,
                    "error_threshold": 1.5,
                    "clean_threshold": 0.3,
                    "residual_clamp": 6.0,
                    "use_soft_nullspace": True,
                    "depth_matched_c0": True,
                    "max_per_sign": 2000,
                    "seed": 42,
                    "width_weight_power": 1.0,
                    "tail_weight_beta": 1.0,
                    "tail_weight_power": 1.0,
                    "tail_weight_tau": 1.5,
                },
            )
        return (
            {
                "layer": "linear",
                "rank": 16,
                "lam_rel": 1e-4,
                "mu_rel": 0.15,
                "anchor_weight": 5.0,
                "error_threshold": 1.5,
                "clean_threshold": 0.3,
                "residual_clamp": 3.5,
                "use_soft_nullspace": True,
                "depth_matched_c0": True,
                "max_per_sign": 2000,
                "seed": 42,
            },
            {
                "layer": "output",
                "rank": 1,
                "lam_rel": 1e-4,
                "mu_rel": 0.10,
                "anchor_weight": 5.0,
                "error_threshold": 1.5,
                "clean_threshold": 0.3,
                "residual_clamp": 3.5,
                "use_soft_nullspace": True,
                "depth_matched_c0": True,
                "max_per_sign": 2000,
                "seed": 42,
            },
        )


def _replacement(observed: Tensor, proposed: Tensor) -> Tensor:
    if (not isinstance(proposed, Tensor) or not proposed.is_floating_point()
            or proposed.shape != observed.shape):
        raise ValueError("hook must return a real floating point Tensor matching the layer output")
    proposed = proposed.detach().to(observed)
    if not torch.isfinite(proposed).all():
        raise ValueError("hook returned a nonfinite PRICE activation")
    return proposed


def _decode_cardinalities(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        decoded = np.expm1(raw - 1.)
    if not np.isfinite(decoded).all():
        raise ValueError("PRICE produced a nonfinite cardinality")
    return decoded
