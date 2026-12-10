"""QueryFormer (PVLDB 2022) Tree Transformer model and forward-only ``BaseCardAdapter``.

Faithfully implements the core plan-based Tree Transformer architecture of
Zhao et al. (VLDB 2022) natively in PyTorch for WSP-Card Universal:
  1. ``FeatureEmbed``: fuses operator type, join type, table, up to 3 filter triples,
     50-bin column histogram slices (``hist_embed``), and 1,000-row physical table
     sample bitmaps (``sample_embed``) into ``d_model`` node representations.
  2. ``TreeEncoderLayer`` stack: multi-head self-attention with learned shortest-path
     tree distance bias (``rel_pos_encoder``), tree-height positional encoding
     (``height_encoder``), ancestor/super-token ``attn_bias``, and FFN blocks.
  3. ``Prediction`` readout head: reads the global ``<SUPER>`` token at index 0
     through ``pred_fc1 -> GELU -> pred_fc2 -> GELU -> pred_out -> Sigmoid``
     (preserving the original paper's normalized ``Sigmoid`` log-cardinality readout).

``QueryFormerAdapter`` implements ``BaseCardAdapter`` (``TIER1_E2E_WHITEBOX``) and
intentionally returns ``None`` from ``native_readout_target()`` so the model-agnostic
WSP-Card surgery engine automatically edits through the nonlinear ``Sigmoid`` readout
using two-sided finite-difference probing without any model-specific branches.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .base import BaseCardAdapter, LayerCapture
from .queryformer_features import QueryFormerExample


@dataclass(frozen=True)
class QueryFormerConfig:
    """Architecture hyperparameters for PyTorch QueryFormer."""

    num_node_types: int
    num_join_types: int
    num_tables: int
    num_columns: int
    num_ops: int = 7
    max_nodes: int = 30
    max_filters: int = 3
    hist_bins: int = 50
    sample_size: int = 1000
    max_rel_dist: int = 20
    embed_size: int = 64
    d_model: int = 256
    num_heads: int = 8
    d_ff: int = 512
    num_layers: int = 4
    pred_hid: int = 256
    pred_mid: int = 128
    dropout: float = 0.05
    log_max: float = 22.0
    use_sigmoid_head: bool = True
    encoding_id: str = ""


class FeatureEmbed(nn.Module):
    """Per-node plan operator, filter, histogram, and sample bitmap embedder."""

    def __init__(self, config: QueryFormerConfig):
        super().__init__()
        self.config = config
        es = int(config.embed_size)
        col_dim = max(8, es // 2)
        op_dim = max(4, es // 4)
        join_dim = max(8, es // 2)

        self.type_embed = nn.Embedding(config.num_node_types, es, padding_idx=0)
        self.join_embed = nn.Embedding(config.num_join_types, join_dim, padding_idx=0)
        self.table_embed = nn.Embedding(config.num_tables, es, padding_idx=0)
        self.col_embed = nn.Embedding(config.num_columns, col_dim, padding_idx=0)
        self.op_embed = nn.Embedding(config.num_ops, op_dim, padding_idx=0)

        flt_in = config.max_filters * (col_dim + op_dim + 1)
        self.filter_proj = nn.Sequential(
            nn.Linear(flt_in, es),
            nn.GELU(),
        )
        self.hist_embed = nn.Sequential(
            nn.Linear(config.max_filters * config.hist_bins, es),
            nn.GELU(),
        )
        self.sample_embed = nn.Sequential(
            nn.Linear(config.sample_size, es),
            nn.GELU(),
        )

        concat_dim = es + join_dim + es + es + es + es
        self.node_proj = nn.Linear(concat_dim, config.d_model)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        node_type_ids: Tensor,
        join_ids: Tensor,
        table_ids: Tensor,
        filter_col_ids: Tensor,
        filter_op_ids: Tensor,
        filter_vals: Tensor,
        hist_vecs: Tensor,
        sample_bitmaps: Tensor,
    ) -> Tensor:
        bsz, n_nodes = node_type_ids.shape
        t_emb = self.type_embed(node_type_ids)
        j_emb = self.join_embed(join_ids)
        tbl_emb = self.table_embed(table_ids)

        c_emb = self.col_embed(filter_col_ids)            # (B, N, F, col_dim)
        o_emb = self.op_embed(filter_op_ids)              # (B, N, F, op_dim)
        v_emb = filter_vals.unsqueeze(-1)                 # (B, N, F, 1)
        flt_cat = torch.cat([c_emb, o_emb, v_emb], dim=-1).reshape(bsz, n_nodes, -1)
        f_emb = self.filter_proj(flt_cat)

        h_emb = self.hist_embed(hist_vecs)
        s_emb = self.sample_embed(sample_bitmaps)

        fused = torch.cat([t_emb, j_emb, tbl_emb, f_emb, h_emb, s_emb], dim=-1)
        return self.norm(self.node_proj(fused))


class TreeMultiHeadAttention(nn.Module):
    """Multi-head self-attention with QueryFormer tree relative-distance & ancestor bias."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, rel_pos_bias: Tensor, attn_bias: Tensor) -> Tensor:
        bsz, n_nodes, _ = x.shape
        q = self.q_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + rel_pos_bias + attn_bias.unsqueeze(1)
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)
        ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)
        return self.out_proj(ctx)


class TreeEncoderLayer(nn.Module):
    """One Tree Transformer encoder layer: Pre-LN Tree Attention + Pre-LN FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = TreeMultiHeadAttention(d_model, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, rel_pos_bias: Tensor, attn_bias: Tensor) -> Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), rel_pos_bias, attn_bias))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class QueryFormer(nn.Module):
    """QueryFormer Tree Transformer for physical query plan cardinality estimation."""

    def __init__(self, config: QueryFormerConfig):
        super().__init__()
        self.config = config
        self.log_max = float(config.log_max)
        if not isfinite(self.log_max) or self.log_max <= 0:
            raise ValueError("QueryFormer requires finite positive log_max")

        self.feature_embed = FeatureEmbed(config)
        self.height_encoder = nn.Embedding(config.max_nodes + 2, config.d_model, padding_idx=0)
        self.rel_pos_encoder = nn.Embedding(config.max_rel_dist + 4, config.num_heads)
        self.super_token_embed = nn.Parameter(torch.zeros(1, 1, config.d_model))
        nn.init.normal_(self.super_token_embed, mean=0.0, std=0.02)

        self.encoder_layers = nn.ModuleList([
            TreeEncoderLayer(config.d_model, config.num_heads, config.d_ff, config.dropout)
            for _ in range(config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)

        # High-dimensional Prediction head reading the global <SUPER> representation
        # Note: uses GELU (smooth non-saturating activation) + paper's Sigmoid readout
        self.pred_fc1 = nn.Linear(config.d_model, config.pred_hid)
        self.pred_act1 = nn.GELU()
        self.pred_fc2 = nn.Linear(config.pred_hid, config.pred_mid)
        self.pred_act2 = nn.GELU()
        self.pred_out = nn.Linear(config.pred_mid, 1)

    def encode_plan(
        self,
        node_type_ids: Tensor,
        join_ids: Tensor,
        table_ids: Tensor,
        filter_col_ids: Tensor,
        filter_op_ids: Tensor,
        filter_vals: Tensor,
        hist_vecs: Tensor,
        sample_bitmaps: Tensor,
        heights: Tensor,
        rel_pos: Tensor,
        attn_bias: Tensor,
    ) -> Tensor:
        """Encode physical plan tree into contextual node embeddings ``(B, max_nodes, d_model)``."""
        x = self.feature_embed(
            node_type_ids,
            join_ids,
            table_ids,
            filter_col_ids,
            filter_op_ids,
            filter_vals,
            hist_vecs,
            sample_bitmaps,
        )
        x = x + self.height_encoder(heights)
        # Inject learnable global <SUPER> token embedding at position 0
        x = x.clone()
        x[:, 0:1, :] = x[:, 0:1, :] + self.super_token_embed

        rel_pos_bias = self.rel_pos_encoder(rel_pos).permute(0, 3, 1, 2).contiguous()
        for layer in self.encoder_layers:
            x = layer(x, rel_pos_bias, attn_bias)
        return self.final_norm(x)

    def forward(
        self,
        node_type_ids: Tensor,
        join_ids: Tensor,
        table_ids: Tensor,
        filter_col_ids: Tensor,
        filter_op_ids: Tensor,
        filter_vals: Tensor,
        hist_vecs: Tensor,
        sample_bitmaps: Tensor,
        heights: Tensor,
        rel_pos: Tensor,
        attn_bias: Tensor,
        *,
        super_token_hook: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        """Return predicted ``log1p(cardinality)`` in ``[0, log_max]`` shape ``(B,)``."""
        h = self.encode_plan(
            node_type_ids,
            join_ids,
            table_ids,
            filter_col_ids,
            filter_op_ids,
            filter_vals,
            hist_vecs,
            sample_bitmaps,
            heights,
            rel_pos,
            attn_bias,
        )
        super_vec = h[:, 0, :]
        if super_token_hook is not None:
            super_vec = super_token_hook(super_vec)
        z = self.pred_act1(self.pred_fc1(super_vec))
        z = self.pred_act2(self.pred_fc2(z))
        raw = self.pred_out(z).squeeze(-1)
        if self.config.use_sigmoid_head:
            return torch.sigmoid(raw) * self.log_max
        return raw


def collate_queryformer_batch(
    batch: Sequence[QueryFormerExample],
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Collate a sequence of ``QueryFormerExample`` into GPU/CPU tensors (unpacking bitmaps)."""
    if len(batch) == 0:
        raise ValueError("QueryFormer forward requires at least one example")

    packed = np.stack([ex.sample_bitmaps_packed for ex in batch], axis=0)  # (B, N, S//8)
    unpacked = np.unpackbits(packed, axis=-1).astype(np.float32)

    return {
        "node_type_ids": torch.as_tensor(np.stack([ex.node_type_ids for ex in batch]), dtype=torch.long, device=device),
        "join_ids": torch.as_tensor(np.stack([ex.join_ids for ex in batch]), dtype=torch.long, device=device),
        "table_ids": torch.as_tensor(np.stack([ex.table_ids for ex in batch]), dtype=torch.long, device=device),
        "filter_col_ids": torch.as_tensor(np.stack([ex.filter_col_ids for ex in batch]), dtype=torch.long, device=device),
        "filter_op_ids": torch.as_tensor(np.stack([ex.filter_op_ids for ex in batch]), dtype=torch.long, device=device),
        "filter_vals": torch.as_tensor(np.stack([ex.filter_vals for ex in batch]), dtype=dtype, device=device),
        "hist_vecs": torch.as_tensor(
            np.stack([ex.hist_vecs for ex in batch]).astype(np.float32), dtype=dtype, device=device
        ),
        "sample_bitmaps": torch.as_tensor(unpacked, dtype=dtype, device=device),
        "node_mask": torch.as_tensor(np.stack([ex.node_mask for ex in batch]), dtype=torch.bool, device=device),
        "heights": torch.as_tensor(np.stack([ex.heights for ex in batch]), dtype=torch.long, device=device),
        "rel_pos": torch.as_tensor(np.stack([ex.rel_pos for ex in batch]), dtype=torch.long, device=device),
        "attn_bias": torch.as_tensor(np.stack([ex.attn_bias for ex in batch]), dtype=dtype, device=device),
    }


def _decode_cardinalities(raw_log1p: np.ndarray, log_max: float) -> np.ndarray:
    clipped = np.clip(np.asarray(raw_log1p, dtype=np.float64), 0.0, float(log_max))
    with np.errstate(over="ignore"):
        cards = np.expm1(clipped)
    if not np.isfinite(cards).all() or (cards < 0).any():
        raise ValueError("QueryFormer produced invalid cardinalities")
    return np.maximum(1.0, cards)


class QueryFormerAdapter(BaseCardAdapter):
    """Forward-only ``TIER1_E2E_WHITEBOX`` adapter for PyTorch QueryFormer.

    Relies strictly on the model-agnostic ``BaseCardAdapter`` protocol:
      - Does NOT override ``default_surgery_stage_specs()`` with model-specific magic numbers;
      - Returns ``None`` from ``native_readout_target()`` so nonlinear ``Sigmoid`` readout
        editing runs natively via universal two-sided finite-difference probing.
    """

    _BOTTLENECKS = ("super_token", "pred_fc1", "pred_fc2")

    def __init__(self, model: QueryFormer, *, device=None):
        if not isinstance(model, QueryFormer):
            raise ValueError("QueryFormerAdapter requires a QueryFormer model instance")
        self.model = model if device is None else model.to(device)
        self.model.eval().requires_grad_(False)
        self._clean_weights: dict[str, Tensor] = {}

    @classmethod
    def save_checkpoint(
        cls,
        path: str | Path,
        model: QueryFormer,
        *,
        source_sha256: str,
        extra_meta: Mapping | None = None,
    ) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "queryformer-wsp-v1",
            "source_sha256": str(source_sha256),
            "config": asdict(model.config),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": dict(extra_meta or {}),
        }
        torch.save(payload, dest)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        encoding_id: str,
        source_sha256: str,
        device="cpu",
    ) -> QueryFormerAdapter:
        payload = torch.load(path, map_location=device, weights_only=True)
        if (
            not encoding_id
            or not source_sha256
            or not isinstance(payload, dict)
            or payload.get("format") != "queryformer-wsp-v1"
            or payload.get("source_sha256") != source_sha256
            or not isinstance(payload.get("config"), dict)
            or payload["config"].get("encoding_id") != encoding_id
        ):
            raise ValueError("QueryFormer checkpoint source or feature encoding differs")
        cfg = QueryFormerConfig(**payload["config"])
        model = QueryFormer(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        return cls(model, device=device)

    @property
    def device(self) -> torch.device:
        return self.model.pred_out.weight.device

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        targets: dict[str, nn.Linear] = {}
        if len(self.model.encoder_layers) > 0:
            targets["enc_last_ffn"] = self.model.encoder_layers[-1].ffn[3]
        targets["pred_fc1"] = self.model.pred_fc1
        targets["pred_fc2"] = self.model.pred_fc2
        targets["pred_out"] = self.model.pred_out
        return targets

    def get_patchable_bottlenecks(self) -> list[str]:
        return list(self._BOTTLENECKS)

    def default_head_layer(self) -> str:
        return "pred_out"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        targets = self.get_surgical_targets()
        order = [name for name in ("enc_last_ffn", "pred_fc1", "pred_fc2", "pred_out") if name in targets]
        return tuple(order)

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str) -> np.ndarray | None:
        # Preserve nonlinear Sigmoid readout universality via finite-difference probing
        if self.model.config.use_sigmoid_head:
            return None
        if head_layer != "pred_out":
            return None
        return np.clip(np.log1p(np.maximum(0.0, np.asarray(truth_cards, dtype=np.float64))), 0.0, self.model.log_max)

    @torch.no_grad()
    def tail_forward_from_layer(
        self,
        layer_name: str,
        layer_output: Tensor,
        *,
        target_layer: str | None = None,
    ) -> Tensor | None:
        """Exact readout-head forward from ``pred_fc1`` / ``pred_fc2`` / ``pred_out`` outputs."""
        if layer_name not in ("pred_fc1", "pred_fc2", "pred_out"):
            return None
        if target_layer is not None and target_layer != "pred_out":
            return None
        dtype = self.model.pred_out.weight.dtype
        x = layer_output.detach().to(device=self.device, dtype=dtype)
        if layer_name == "pred_fc1":
            z = self.model.pred_act1(x)
            z = self.model.pred_act2(self.model.pred_fc2(z))
            raw_lin = self.model.pred_out(z).squeeze(-1)
        elif layer_name == "pred_fc2":
            z = self.model.pred_act2(x)
            raw_lin = self.model.pred_out(z).squeeze(-1)
        else:
            raw_lin = x.squeeze(-1)
        if target_layer == "pred_out":
            return raw_lin.detach().double()
        raw_log1p = torch.sigmoid(raw_lin) * self.model.log_max if self.model.config.use_sigmoid_head else raw_lin
        clipped = torch.clamp(raw_log1p.double(), 0.0, float(self.model.log_max))
        cards = torch.clamp(torch.expm1(clipped), min=1.0)
        return torch.log(cards)

    @torch.no_grad()
    def forward_from_layer_input(
        self,
        first_layer: str,
        first_input: Tensor,
        capture_layers: Sequence[str] = (),
    ) -> tuple[np.ndarray, dict[str, LayerCapture]] | None:
        """Exact readout-MLP forward starting from cached ``pred_fc1`` / ``pred_fc2`` / ``pred_out`` inputs."""
        order = ("pred_fc1", "pred_fc2", "pred_out")
        if first_layer not in order:
            return None
        start_idx = order.index(first_layer)
        valid_cap = set(order[start_idx:])
        if not set(capture_layers) <= valid_cap:
            return None

        dtype = self.model.pred_out.weight.dtype
        x = first_input.detach().to(device=self.device, dtype=dtype)
        row_mask = torch.ones(x.shape[0], dtype=torch.bool, device=self.device)
        captures: dict[str, LayerCapture] = {}
        cap_set = set(capture_layers)

        cur = x
        if start_idx <= 0:
            out1 = self.model.pred_fc1(cur)
            if "pred_fc1" in cap_set:
                captures["pred_fc1"] = {"input": cur.detach().clone(), "output": out1.detach().clone(), "valid_mask": row_mask.clone()}
            cur = self.model.pred_act1(out1)
        if start_idx <= 1:
            out2 = self.model.pred_fc2(cur)
            if "pred_fc2" in cap_set:
                captures["pred_fc2"] = {"input": cur.detach().clone(), "output": out2.detach().clone(), "valid_mask": row_mask.clone()}
            cur = self.model.pred_act2(out2)
        out3 = self.model.pred_out(cur)
        if "pred_out" in cap_set:
            captures["pred_out"] = {"input": cur.detach().clone(), "output": out3.detach().clone(), "valid_mask": row_mask.clone()}

        raw = out3.squeeze(-1)
        if self.model.config.use_sigmoid_head:
            raw = torch.sigmoid(raw) * self.model.log_max
        raw_np = raw.detach().cpu().double().numpy()
        cards = _decode_cardinalities(raw_np, self.model.log_max)
        return np.log(np.maximum(1.0, cards)), captures

    @torch.no_grad()
    def forward_with_hooks(
        self,
        batch: Sequence[QueryFormerExample],
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        raw_log1p, captures = self._forward(batch, capture_layers, hook_fns)
        cards = _decode_cardinalities(raw_log1p, self.model.log_max)
        return np.log(np.maximum(1.0, cards)), captures

    @torch.no_grad()
    def predict_cardinalities(
        self,
        batch: Sequence[QueryFormerExample],
        *,
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> np.ndarray:
        raw_log1p, _ = self._forward(batch, (), hook_fns)
        return _decode_cardinalities(raw_log1p, self.model.log_max)

    def forward_grad(self, batch: Sequence[QueryFormerExample]) -> Tensor:
        """Differentiable forward returning ``log1p(cardinality)`` solely for gradient baselines."""
        tensors = collate_queryformer_batch(batch, self.device, dtype=self.model.pred_out.weight.dtype)
        return self.model(
            tensors["node_type_ids"],
            tensors["join_ids"],
            tensors["table_ids"],
            tensors["filter_col_ids"],
            tensors["filter_op_ids"],
            tensors["filter_vals"],
            tensors["hist_vecs"],
            tensors["sample_bitmaps"],
            tensors["heights"],
            tensors["rel_pos"],
            tensors["attn_bias"],
        ).reshape(-1)

    def _forward(
        self,
        batch: Sequence[QueryFormerExample],
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        callbacks = dict(hook_fns or {})
        targets = self.get_surgical_targets()
        valid_names = set(targets.keys()) | set(self._BOTTLENECKS)
        requested = set(capture_layers) | set(callbacks.keys())
        if not requested <= valid_names:
            raise ValueError(f"Unsupported QueryFormer capture/hook names: {sorted(requested - valid_names)}")
        if not all(callable(cb) for cb in callbacks.values()):
            raise ValueError("Each QueryFormer forward hook must be callable")

        tensors = collate_queryformer_batch(batch, self.device, dtype=self.model.pred_out.weight.dtype)
        row_mask = torch.ones(len(batch), dtype=torch.bool, device=self.device)
        node_mask = tensors["node_mask"]
        captures: dict[str, LayerCapture] = {}

        def _intervene(name: str, output: Tensor) -> Tensor:
            if name not in callbacks:
                return output
            rep = callbacks[name](output.clone())
            if not isinstance(rep, Tensor) or not rep.is_floating_point() or rep.shape != output.shape:
                raise ValueError(f"Hook on {name!r} must return a finite float Tensor of shape {tuple(output.shape)}")
            rep = rep.detach().to(output)
            if not torch.isfinite(rep).all():
                raise ValueError(f"Hook on {name!r} returned non-finite activations")
            return rep

        def _capture(name: str, source: Tensor | None, output: Tensor, mask: Tensor) -> None:
            if name in capture_layers:
                captures[name] = {
                    "input": None if source is None else source.detach().clone(),
                    "output": output.detach().clone(),
                    "valid_mask": mask.clone(),
                }

        def _make_linear_hook(name: str, mask: Tensor):
            def _hook(_mod, args, output):
                out = _intervene(name, output)
                _capture(name, args[0], out, mask)
                return out

            return _hook

        def _super_hook(vec: Tensor) -> Tensor:
            out = _intervene("super_token", vec)
            _capture("super_token", None, out, row_mask)
            return out

        handles = []
        try:
            for name, mod in targets.items():
                if name in requested:
                    mask = node_mask if name == "enc_last_ffn" else row_mask
                    handles.append(mod.register_forward_hook(_make_linear_hook(name, mask)))
            raw = self.model(
                tensors["node_type_ids"],
                tensors["join_ids"],
                tensors["table_ids"],
                tensors["filter_col_ids"],
                tensors["filter_op_ids"],
                tensors["filter_vals"],
                tensors["hist_vecs"],
                tensors["sample_bitmaps"],
                tensors["heights"],
                tensors["rel_pos"],
                tensors["attn_bias"],
                super_token_hook=_super_hook if ("super_token" in requested) else None,
            ).detach().cpu().double().numpy()
        finally:
            for handle in handles:
                handle.remove()

        if raw.shape != (len(batch),) or not np.isfinite(raw).all():
            raise ValueError("QueryFormer returned invalid or non-finite log1p scores")
        return raw, captures

    @torch.no_grad()
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        targets = self.get_surgical_targets()
        layer = targets.get(layer_name)
        if layer is None:
            raise ValueError(f"Layer {layer_name!r} is outside QueryFormer surgical targets")
        if not isinstance(delta_W, Tensor) or not delta_W.is_floating_point() or delta_W.shape != layer.weight.shape:
            raise ValueError("delta_W must be a floating Tensor matching target layer weight shape")
        merged = layer.weight + delta_W.detach().to(layer.weight)
        if not torch.isfinite(merged).all():
            raise ValueError("delta_W would produce non-finite QueryFormer weights")
        if layer_name not in self._clean_weights:
            self._clean_weights[layer_name] = layer.weight.detach().clone()
        layer.weight.copy_(merged)

    @torch.no_grad()
    def rollback(self) -> None:
        targets = self.get_surgical_targets()
        for name, clean in self._clean_weights.items():
            targets[name].weight.copy_(clean)
        self._clean_weights.clear()


__all__ = [
    "FeatureEmbed",
    "QueryFormer",
    "QueryFormerAdapter",
    "QueryFormerConfig",
    "TreeEncoderLayer",
    "TreeMultiHeadAttention",
    "collate_queryformer_batch",
]
