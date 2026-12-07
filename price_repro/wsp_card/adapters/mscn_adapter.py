"""Forward-only MSCN adapter using native set encoders and masked pooling."""

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNExample

from .base import BaseCardAdapter, LayerCapture


_SETS = ("samples", "predicates", "joins")
_POOLS = ("sample_pool", "predicate_pool", "join_pool")
_TARGETS = ("sample_encoder.2", "predicate_encoder.2", "join_encoder.2",
            "hidden_layer", "output")


class MSCNAdapter(BaseCardAdapter):
    """Expose MSCN linear weights and the three pooled set representations."""

    def __init__(self, model: MSCN, *, device=None):
        if not isinstance(model, MSCN) or not isfinite(model.log_max) or model.log_max <= 0:
            raise ValueError("MSCN requires a native model with finite positive log_max")
        self.model = model if device is None else model.to(device)
        self.model.eval().requires_grad_(False)
        self._clean_weights: dict[str, Tensor] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, encoding_id: str,
                        source_sha256: str, device="cpu"):
        """Load local MSCN weights bound to the caller's source and encoding."""
        payload = torch.load(path, map_location=device, weights_only=True)
        if (not encoding_id or not source_sha256 or not isinstance(payload, dict)
                or payload.get("format") != "mscn-doctor-v1"
                or payload.get("source_sha256") != source_sha256
                or not isinstance(payload.get("config"), dict)
                or payload["config"].get("encoding_id") != encoding_id):
            raise ValueError("MSCN checkpoint source or feature encoding differs")
        model = MSCN(**payload["config"])
        model.load_state_dict(payload["state_dict"], strict=True)
        return cls(model, device=device)

    @property
    def device(self):
        return self.model.output.weight.device

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        return {name: self.model.get_submodule(name) for name in _TARGETS}

    def get_patchable_bottlenecks(self) -> list[str]:
        return list(_POOLS)

    @torch.no_grad()
    def forward_with_hooks(
        self, batch: Sequence[MSCNExample], capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        raw, captures = self._forward(batch, capture_layers, hook_fns)
        return np.log(np.maximum(1., _decode_cardinalities(raw))), captures

    @torch.no_grad()
    def predict_cardinalities(self, batch: Sequence[MSCNExample], *, hook_fns=None) -> np.ndarray:
        raw, _ = self._forward(batch, (), hook_fns)
        return _decode_cardinalities(raw)

    def _batch(self, batch):
        if len(batch) == 0:
            raise ValueError("MSCN forward requires at least one query")
        groups, masks = [], []
        for name, width in zip(_SETS, self.model.widths, strict=True):
            values = []
            for row in batch:
                value = torch.as_tensor(getattr(row, name), device=self.device,
                                        dtype=self.model.output.weight.dtype)
                if value.ndim == 1 and value.numel() == 0:
                    value = value.reshape(0, width)
                if value.ndim != 2 or value.shape[1] != width or not torch.isfinite(value).all():
                    raise ValueError("MSCN sets require finite matrices with their native feature widths")
                values.append(value)
            lengths = torch.tensor([len(value) for value in values], device=self.device)
            group = pad_sequence(values, batch_first=True)
            groups.append(group)
            masks.append(torch.arange(group.shape[1], device=self.device)[None] < lengths[:, None])
        return groups, masks

    def _forward(self, batch, capture_layers, hook_fns):
        callbacks = dict(hook_fns or {})
        names = set(capture_layers) | set(callbacks)
        if not names <= set(_TARGETS + _POOLS):
            raise ValueError("capture or hook names must be supported MSCN layers")
        if not all(callable(callback) for callback in callbacks.values()):
            raise ValueError("each MSCN forward hook must be callable")
        groups, masks = self._batch(batch)
        row_mask = torch.ones(len(batch), dtype=torch.bool, device=self.device)
        captures: dict[str, LayerCapture] = {}

        def intervene(name, output):
            if name not in callbacks:
                return output
            replacement = callbacks[name](output.clone())
            if (not isinstance(replacement, Tensor) or not replacement.is_floating_point()
                    or replacement.shape != output.shape):
                raise ValueError("hook must return a real floating point Tensor matching the layer output")
            replacement = replacement.detach().to(output)
            if not torch.isfinite(replacement).all():
                raise ValueError("hook returned a nonfinite MSCN activation")
            return replacement

        def capture(name, source, output, mask):
            if name in capture_layers:
                captures[name] = {"input": None if source is None else source.detach().clone(),
                                  "output": output.detach().clone(), "valid_mask": mask.clone()}

        def linear_hook(name, mask):
            def hook(_module, args, output):
                output = intervene(name, output)
                capture(name, args[0], output, mask)
                return output
            return hook

        def pooled_hook(_module, args):
            # These slices are exactly the three masked means from native MSCN.forward.
            # A pre-hook also permits interventions on an empty set's zero pooled vector.
            pooled = []
            for name, output in zip(_POOLS, args[0].split(self.model.hidden, dim=1), strict=True):
                output = intervene(name, output)
                capture(name, None, output, row_mask)
                pooled.append(output)
            return (torch.cat(pooled, dim=1),)

        handles = []
        try:
            for name, mask in zip(_TARGETS, (*masks, row_mask, row_mask), strict=True):
                if name in names:
                    handles.append(self.model.get_submodule(name).register_forward_hook(linear_hook(name, mask)))
            if names & set(_POOLS):
                handles.append(self.model.hidden_layer.register_forward_pre_hook(pooled_hook))
            raw = self.model(groups, masks)[0].detach().cpu().double().numpy()
        finally:
            for handle in handles:
                handle.remove()
        if raw.shape != (len(batch),) or not np.isfinite(raw).all():
            raise ValueError("MSCN must return one finite native score per query")
        return raw, captures

    @torch.no_grad()
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        layer = self.get_surgical_targets().get(layer_name)
        if layer is None:
            raise ValueError("layer is outside the WSP MSCN surgical targets")
        if (not isinstance(delta_W, Tensor) or not delta_W.is_floating_point()
                or delta_W.shape != layer.weight.shape):
            raise ValueError("delta must be a real floating point Tensor matching the target weight")
        merged = layer.weight + delta_W.detach().to(layer.weight)
        if not torch.isfinite(merged).all():
            raise ValueError("delta would produce nonfinite MSCN weights")
        if layer_name not in self._clean_weights:
            self._clean_weights[layer_name] = layer.weight.detach().clone()
        layer.weight.copy_(merged)

    @torch.no_grad()
    def rollback(self) -> None:
        targets = self.get_surgical_targets()
        for name, weight in self._clean_weights.items():
            targets[name].weight.copy_(weight)
        self._clean_weights.clear()

    def default_head_layer(self) -> str:
        return "output"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        targets = self.get_surgical_targets()
        preferred = [name for name in ("hidden_layer", "output") if name in targets]
        return tuple(preferred) if preferred else tuple(targets.keys())

    def default_surgery_stage_specs(self, *, plan_critical: bool = False) -> tuple[dict, ...]:
        extra = {"width_weight_power": 0.3, "tail_weight_beta": 1.0} if plan_critical else {}
        return (
            {
                "layer": "hidden_layer",
                "rank": 16,
                "lam_rel": 1e-4,
                "mu_rel": 0.010,
                "anchor_weight": 2.0,
                "error_threshold": 0.5,
                "deadzone_threshold": 0.5,
                "clean_threshold": 0.5,
                "low_error_c0_weight": 0.0,
                "residual_clamp": 6.0,
                "use_soft_nullspace": True,
                "depth_matched_c0": False,
                "max_per_sign": 3000,
                "seed": 42,
                **extra,
            },
            {
                "layer": "output",
                "rank": 1,
                "lam_rel": 1e-4,
                "mu_rel": 0.010,
                "anchor_weight": 2.0,
                "error_threshold": 0.5,
                "deadzone_threshold": 0.5,
                "clean_threshold": 0.5,
                "low_error_c0_weight": 0.0,
                "residual_clamp": 6.0,
                "use_soft_nullspace": True,
                "depth_matched_c0": False,
                "max_per_sign": 3000,
                "seed": 42,
                **extra,
            },
        )


def _decode_cardinalities(raw: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        cardinalities = np.expm1(raw)
    if not np.isfinite(cardinalities).all() or (cardinalities < 0).any():
        raise ValueError("MSCN produced invalid cardinalities")
    return cardinalities
