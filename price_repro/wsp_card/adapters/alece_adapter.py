"""ALECE-PyTorch (PVLDB 2023) model and forward-only ``BaseCardAdapter``.

Architecture & Fidelity Notes vs Official TensorFlow 2.10 ``pfl-cs/ALECE``:
  - Preserved core architecture:
      1. ``DataEncoder``: multi-head Self-Attention + FFN over database attribute states D,
         capturing implicit cross-attribute distributions and correlations into Z.
      2. ``QueryAnalyzer``: multi-head Cross-Attention (Q = query representation, K/V = Z)
         + FFN bridging SPJ query predicates/joins with encoded database states.
      3. High-dimensional ``regressor`` MLP (512 -> 256 -> 1) predicting log1p(cardinality)
         with exact linear readout (no 3-D fusion bottleneck or sigmoid ceiling).
  - Transparent implementation differences (hence formally named ``ALECE-PyTorch``):
      1. Implemented natively in PyTorch (instead of official TF 2.10) to share the same
         ``@torch.no_grad()`` runtime, GPU memory space, and ``BaseCardAdapter`` protocol.
      2. Database state matrix ``D`` uses ``DatabaseStats`` 1-D histograms/MCV/table-scale
         summaries rather than official TF online incremental bucket histograms; query input
         adds a residual ``query_skip_proj`` branch alongside ``QueryAnalyzer`` cross-attention.
      3. Trained strictly on disjoint TPC-DS ``support``/training queries with verified
         baseline accuracy (TPC-DS val/holdout ``sqQ99=3.86``, ``rtQ99=11.13``, ``PE99=1.914``).

``ALECEAdapter`` implements the model-agnostic ``BaseCardAdapter`` protocol so the
converged ``wsp_card`` diagnosis and zero-backprop soft-nullspace surgery pipeline
runs on ``ALECE-PyTorch`` without a single model-specific branch in the core engine.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .alece_features import ALECEExample
from .base import BaseCardAdapter, LayerCapture


@dataclass(frozen=True)
class ALECEConfig:
    """Architecture hyperparameters for PyTorch ALECE."""

    d_data: int
    d_query: int
    n_attrs: int
    d_model: int = 256
    num_heads: int = 4
    d_ff: int = 512
    num_data_layers: int = 2
    num_query_layers: int = 2
    dropout: float = 0.05
    log_max: float = 20.0
    encoding_id: str = ""


class _SelfAttentionBlock(nn.Module):
    """Data-Encoder Transformer block: Multi-Head Self-Attention + FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class _CrossAttentionBlock(nn.Module):
    """Query-Analyzer Transformer block: Multi-Head Cross-Attention (Q, Z, Z) + FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: Tensor, z: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        attn_out, _ = self.cross_attn(q, z, z, key_padding_mask=key_padding_mask, need_weights=False)
        q = self.norm1(q + self.drop(attn_out))
        q = self.norm2(q + self.drop(self.ffn(q)))
        return q


class ALECE(nn.Module):
    """Attention-based Learned Cardinality Estimator (PyTorch implementation)."""

    def __init__(self, config: ALECEConfig, db_states: np.ndarray | Tensor | None = None):
        super().__init__()
        self.config = config
        self.log_max = float(config.log_max)
        if not isfinite(self.log_max) or self.log_max <= 0:
            raise ValueError("ALECE requires finite positive log_max")

        if db_states is None:
            init_states = torch.zeros(config.n_attrs, config.d_data, dtype=torch.float32)
        else:
            init_states = torch.as_tensor(db_states, dtype=torch.float32).clone()
            if init_states.shape != (config.n_attrs, config.d_data):
                raise ValueError(
                    f"db_states shape {tuple(init_states.shape)} != expected {(config.n_attrs, config.d_data)}"
                )
        self.register_buffer("db_states", init_states)

        self.data_input_proj = nn.Linear(config.d_data, config.d_model)
        self.data_encoder = nn.ModuleList([
            _SelfAttentionBlock(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_data_layers)
        ])

        self.query_input_proj = nn.Linear(config.d_query, config.d_model)
        self.query_skip_proj = nn.Linear(config.d_query, config.d_model)
        self.query_analyzer = nn.ModuleList([
            _CrossAttentionBlock(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_query_layers)
        ])

        # High-dimensional feed-forward regression head (exact linear log1p readout)
        self.regressor = nn.Sequential(
            nn.Linear(config.d_model * 2, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    @torch.no_grad()
    def update_db_states(self, db_states: np.ndarray | Tensor) -> None:
        """Refresh database histogram state buffer for dynamic workloads without retraining."""
        tensor = torch.as_tensor(db_states, dtype=self.db_states.dtype, device=self.db_states.device)
        if tensor.shape != self.db_states.shape:
            raise ValueError(f"updated db_states shape {tuple(tensor.shape)} != {tuple(self.db_states.shape)}")
        self.db_states.copy_(tensor)

    def encode_database(self) -> Tensor:
        """Encode DB attribute states D -> Z [1, n_attrs, d_model]."""
        z = self.data_input_proj(self.db_states.unsqueeze(0))
        for block in self.data_encoder:
            z = block(z)
        return z

    def forward(
        self,
        query_vecs: Tensor,
        attr_masks: Tensor | None = None,
        *,
        _hook_cross_pool: Callable[[Tensor], Tensor] | None = None,
        _hook_reg_hidden: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        bsz = int(query_vecs.shape[0])
        z = self.encode_database().expand(bsz, -1, -1)
        q = self.query_input_proj(query_vecs).unsqueeze(1)  # [B, 1, d_model]

        # Key padding mask: ignore attributes outside active tables ONLY when at least one attr is active
        kpm = None
        if attr_masks is not None:
            has_any = attr_masks.any(dim=1, keepdim=True)
            safe_mask = torch.where(has_any, attr_masks, torch.ones_like(attr_masks))
            kpm = ~safe_mask

        for block in self.query_analyzer:
            q = block(q, z, key_padding_mask=kpm)

        cross_pool = q.squeeze(1)  # [B, d_model]
        if _hook_cross_pool is not None:
            cross_pool = _hook_cross_pool(cross_pool)

        skip = torch.nn.functional.elu(self.query_skip_proj(query_vecs))
        fused = torch.cat([cross_pool, skip], dim=-1)  # [B, 2*d_model]

        h = self.regressor[1](self.regressor[0](fused))
        h = self.regressor[3](self.regressor[2](h))
        if _hook_reg_hidden is not None:
            h = _hook_reg_hidden(h)
        raw = self.regressor[4](h).squeeze(-1)
        return raw


def _decode_cardinalities(raw: np.ndarray, log_max: float) -> np.ndarray:
    clipped = np.clip(raw, 0.0, float(log_max))
    with np.errstate(over="ignore"):
        cards = np.expm1(clipped)
    if not np.isfinite(cards).all() or (cards < 0.0).any():
        raise ValueError("ALECE produced invalid cardinalities")
    return cards


class ALECEAdapter(BaseCardAdapter):
    """Forward-only WSP adapter for PyTorch ``ALECE`` models."""

    def __init__(self, model: ALECE, *, device=None):
        if not isinstance(model, ALECE):
            raise ValueError("ALECEAdapter requires an ALECE module instance")
        self.model = model if device is None else model.to(device)
        self.model.eval().requires_grad_(False)
        self._clean_weights: dict[str, Tensor] = {}

        d_last = max(0, len(self.model.data_encoder) - 1)
        q_last = max(0, len(self.model.query_analyzer) - 1)
        self._target_names = (
            f"data_encoder.{d_last}.ffn.2",
            f"query_analyzer.{q_last}.ffn.2",
            "regressor.0",
            "regressor.2",
            "regressor.4",
        )
        self._bottleneck_names = ("cross_attn_pool", "regressor_hidden")

    @property
    def device(self) -> torch.device:
        return self.model.regressor[4].weight.device

    @classmethod
    def save_checkpoint(
        cls,
        path: str | Path,
        model: ALECE,
        *,
        source_sha256: str = "",
    ) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "alece-wsp-v1",
            "source_sha256": str(source_sha256),
            "config": asdict(model.config),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, dest)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        encoding_id: str | None = None,
        source_sha256: str | None = None,
        device="cpu",
    ) -> "ALECEAdapter":
        payload = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != "alece-wsp-v1":
            raise ValueError("unsupported ALECE checkpoint format")
        if source_sha256 is not None and payload.get("source_sha256") != source_sha256:
            raise ValueError("ALECE checkpoint source_sha256 differs")
        cfg = ALECEConfig(**payload["config"])
        if encoding_id is not None and cfg.encoding_id != encoding_id:
            raise ValueError("ALECE checkpoint encoding_id differs")
        model = ALECE(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        return cls(model, device=device)

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        return {name: self.model.get_submodule(name) for name in self._target_names}

    def get_patchable_bottlenecks(self) -> list[str]:
        return list(self._bottleneck_names)

    def default_head_layer(self) -> str:
        return "regressor.4"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        q_last = max(0, len(self.model.query_analyzer) - 1)
        return (f"query_analyzer.{q_last}.ffn.2", "regressor.0", "regressor.2", "regressor.4")

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str) -> np.ndarray | None:
        if head_layer == "regressor.4":
            return np.clip(np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64))), 0.0, self.model.log_max)
        return None

    def default_surgery_stage_specs(self, *, plan_critical: bool = False) -> tuple[dict, ...]:
        extra = (
            {"width_weight_power": 0.5, "tail_weight_beta": 1.0, "tail_weight_tau": 1.2}
            if plan_critical
            else {}
        )
        return (
            {
                "layer": "regressor.0",
                "rank": 16,
                "lam_rel": 1e-6,
                "mu_rel": 0.08,
                "anchor_weight": 8.0,
                "error_threshold": 0.5,
                "clean_threshold": 0.3,
                "residual_clamp": 6.0,
                "use_soft_nullspace": True,
                "depth_matched_c0": True,
                "max_per_sign": 2000,
                "seed": 42,
                **extra,
            },
            {
                "layer": "regressor.2",
                "rank": 16,
                "lam_rel": 1e-6,
                "mu_rel": 0.06,
                "anchor_weight": 8.0,
                "error_threshold": 0.5,
                "clean_threshold": 0.3,
                "residual_clamp": 6.0,
                "use_soft_nullspace": True,
                "depth_matched_c0": True,
                "max_per_sign": 2000,
                "seed": 42,
                **extra,
            },
            {
                "layer": "regressor.4",
                "rank": 1,
                "lam_rel": 1e-6,
                "mu_rel": 0.05,
                "anchor_weight": 8.0,
                "error_threshold": 0.5,
                "clean_threshold": 0.3,
                "residual_clamp": 6.0,
                "use_soft_nullspace": True,
                "depth_matched_c0": True,
                "max_per_sign": 2000,
                "seed": 42,
                **extra,
            },
        )

    def _collate(self, batch: Sequence[ALECEExample]) -> tuple[Tensor, Tensor]:
        if len(batch) == 0:
            raise ValueError("ALECE forward requires at least one query")
        q_vecs = np.stack([np.asarray(item.query_vec, dtype=np.float32) for item in batch], axis=0)
        masks = np.stack([np.asarray(item.attr_mask, dtype=bool) for item in batch], axis=0)
        if q_vecs.shape[1] != self.model.config.d_query or not np.isfinite(q_vecs).all():
            raise ValueError("ALECE query vectors must be finite with matching d_query width")
        if masks.shape[1] != self.model.config.n_attrs:
            raise ValueError("ALECE attr_mask width does not match n_attrs")
        return (
            torch.as_tensor(q_vecs, device=self.device, dtype=self.model.regressor[4].weight.dtype),
            torch.as_tensor(masks, device=self.device, dtype=torch.bool),
        )

    @torch.no_grad()
    def _forward(
        self,
        batch: Sequence[ALECEExample],
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        callbacks = dict(hook_fns or {})
        valid_names = set(self._target_names) | set(self._bottleneck_names)
        names = set(capture_layers) | set(callbacks)
        if not names <= valid_names:
            raise ValueError(f"unsupported ALECE capture/hook layer(s): {sorted(names - valid_names)}")
        if not all(callable(cb) for cb in callbacks.values()):
            raise ValueError("each ALECE forward hook must be callable")

        q_vecs, attr_masks = self._collate(batch)
        bsz = int(q_vecs.shape[0])
        row_mask = torch.ones(bsz, dtype=torch.bool, device=self.device)
        captures: dict[str, LayerCapture] = {}

        def _intervene(name: str, tensor: Tensor) -> Tensor:
            if name not in callbacks:
                return tensor
            proposed = callbacks[name](tensor.clone())
            if (
                not isinstance(proposed, Tensor)
                or not proposed.is_floating_point()
                or proposed.shape != tensor.shape
            ):
                raise ValueError("hook must return a real floating point Tensor matching layer output shape")
            proposed = proposed.detach().to(tensor)
            if not torch.isfinite(proposed).all():
                raise ValueError("hook returned a nonfinite ALECE activation")
            return proposed

        def _linear_hook(name: str):
            def _hook(_module, args, output):
                out = _intervene(name, output)
                if name in capture_layers:
                    src = args[0]
                    # For 3-D sequence layers (data_encoder/query_analyzer), expose per-query valid mask
                    if out.ndim == 3:
                        vm = torch.ones(out.shape[:2], dtype=torch.bool, device=out.device)
                    else:
                        vm = row_mask
                    captures[name] = {
                        "input": src.detach().clone(),
                        "output": out.detach().clone(),
                        "valid_mask": vm.clone(),
                    }
                return out
            return _hook

        def _bottleneck_cb(name: str):
            def _cb(val: Tensor) -> Tensor:
                out = _intervene(name, val)
                if name in capture_layers:
                    captures[name] = {
                        "input": None,
                        "output": out.detach().clone(),
                        "valid_mask": row_mask.clone(),
                    }
                return out
            return _cb

        handles = []
        try:
            for name in self._target_names:
                if name in names:
                    handles.append(self.model.get_submodule(name).register_forward_hook(_linear_hook(name)))
            raw = self.model(
                q_vecs,
                attr_masks,
                _hook_cross_pool=_bottleneck_cb("cross_attn_pool") if "cross_attn_pool" in names else None,
                _hook_reg_hidden=_bottleneck_cb("regressor_hidden") if "regressor_hidden" in names else None,
            ).detach().cpu().double().numpy()
        finally:
            for handle in handles:
                handle.remove()

        if raw.shape != (bsz,) or not np.isfinite(raw).all():
            raise ValueError("ALECE must return one finite native score per query")
        return raw, captures

    @torch.no_grad()
    def forward_with_hooks(
        self,
        batch: Sequence[ALECEExample],
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        raw, captures = self._forward(batch, capture_layers, hook_fns)
        cards = _decode_cardinalities(raw, self.model.log_max)
        return np.log(np.maximum(1.0, cards)), captures

    @torch.no_grad()
    def predict_cardinalities(
        self,
        batch: Sequence[ALECEExample],
        *,
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> np.ndarray:
        raw, _ = self._forward(batch, (), hook_fns)
        return _decode_cardinalities(raw, self.model.log_max)

    @torch.no_grad()
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        layer = self.get_surgical_targets().get(layer_name)
        if layer is None:
            raise ValueError("layer is outside the WSP ALECE surgical targets")
        if (
            not isinstance(delta_W, Tensor)
            or not delta_W.is_floating_point()
            or delta_W.shape != layer.weight.shape
        ):
            raise ValueError("delta must be a real floating point Tensor matching the target weight")
        merged = layer.weight + delta_W.detach().to(layer.weight)
        if not torch.isfinite(merged).all():
            raise ValueError("delta would produce nonfinite ALECE weights")
        if layer_name not in self._clean_weights:
            self._clean_weights[layer_name] = layer.weight.detach().clone()
        layer.weight.copy_(merged)

    @torch.no_grad()
    def rollback(self) -> None:
        targets = self.get_surgical_targets()
        for name, weight in self._clean_weights.items():
            targets[name].weight.copy_(weight)
        self._clean_weights.clear()


__all__ = ["ALECE", "ALECEAdapter", "ALECEConfig"]
