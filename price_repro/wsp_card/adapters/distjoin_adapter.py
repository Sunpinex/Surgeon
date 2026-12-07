"""Decoupled data-driven DistJoin (ANPM + HyperNetwork + analytical join) Tier-3 adapter.

Faithfully models the DistJoin paradigm:
  1. **Per-Table Decoupled ANPM + HyperNetwork (`SingleTableANPM`)**: Each table ``t`` has
     its own independent neural model taking ONLY table-``t`` predicate ranges/equalities
     and dynamically modulating a bucketed join-key distribution via a HyperNetwork
     (low-rank dynamic projection + per-bucket affine modulation) to estimate the joint
     bucketed join-key density ``P_t(k, pred_t)`` over ``K`` global join-key buckets.
  2. **External Analytical Join Product (`DistJoinModel`)**: For a multi-table star join
     over tables ``T``, predictions are combined analytically outside the neural networks:
         hat_c(Q) = Z_join(T) * [sum_k M_k^(1-|T|) prod_{t in T} f_t(k)]
                              / [sum_k M_k^(1-|T|) prod_{t in T} f_t^(0)(k)]
     where ``f_t(k) = N_t * P_t(k, pred_t)`` and ``M_k`` is the number of distinct global
     join keys in bucket ``k``.
  3. **Tier-3 Blackbox Capability Declaration (`DistJoinAdapter`)**: Because internal
     weights are decoupled per table and dynamically modulated per query (no shared
     cross-table fusion ``nn.Linear``), ``DistJoinAdapter`` declares
     ``CapabilityTier.TIER3_BLACKBOX`` so ``UniversalCausalRouter`` automatically skips
     Track-A internal weight editing and routes directly to Track-B residual sketches.
  4. **Read-Only Oracle Table Distribution Hook (`forward_with_oracle_table_dist`)**:
     Replaces either a single table's or all tables' (``table_name="__ALL__"``) ANPM
     bucket distributions with exact physical table join-key distributions to quantify
     single-table ANPM estimation bias vs cross-table conditional independence failure.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from price.sql import Query

from .base import BlackboxCardAdapter, CapabilityTier


@dataclass(frozen=True)
class TableSchemaSpec:
    """Column metadata for one decoupled DistJoin table model."""

    table_name: str
    join_key_col: str
    filter_cols: tuple[str, ...]
    col_mins: tuple[float, ...]
    col_maxs: tuple[float, ...]
    row_count: int
    col_quantiles: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class DistJoinConfig:
    """Architecture and bucket configuration for decoupled DistJoin."""

    num_buckets: int
    hidden_dim: int = 128
    hyper_rank: int = 16
    bucket_key_counts: tuple[float, ...] = ()
    table_specs: dict[str, dict[str, Any]] | None = None
    unfiltered_join_cards: dict[str, float] | None = None
    database: str = "imdb"
    schema_id: str = ""


@dataclass(frozen=True)
class DistJoinExample:
    """Pre-encoded per-table query predicates for decoupled DistJoin inference."""

    tables: tuple[str, ...]
    table_pred_vecs: dict[str, np.ndarray]  # table -> float32 [4 * num_filter_cols]
    table_has_filter: dict[str, bool]
    raw_filters_by_table: dict[str, tuple[tuple[str, str, float], ...]]
    sql: str = ""


def normalize_column_value(val: float, col_idx: int, spec: TableSchemaSpec) -> float:
    """Map a raw numeric predicate bound to ``[0, 1]`` using table-only domain metadata.

    When empirical single-table quantiles ``spec.col_quantiles[col_idx]`` are provided,
    blends empirical CDF position (50%) with monotone log1p-scaled position (50%) so
    heavy-tailed columns (e.g., ``cast_info.nr_order``) and skewed categorical columns
    both receive smooth, collision-free resolution across ``[0, 1]``.
    """
    lo_bound = float(spec.col_mins[col_idx])
    hi_bound = float(spec.col_maxs[col_idx])
    span = max(1e-9, hi_bound - lo_bound)
    if spec.col_quantiles and col_idx < len(spec.col_quantiles) and len(spec.col_quantiles[col_idx]) >= 2:
        qs = np.asarray(spec.col_quantiles[col_idx], dtype=np.float64)
        n_q = len(qs)
        v_clamped = float(np.clip(val, lo_bound, hi_bound))
        lo_pos = int(np.searchsorted(qs, v_clamped, side="left"))
        hi_pos = int(np.searchsorted(qs, v_clamped, side="right"))
        if lo_pos < hi_pos:
            cdf = 0.5 * (float(lo_pos) + float(hi_pos - 1)) / float(n_q - 1)
        elif lo_pos <= 0:
            cdf = 0.0
        elif lo_pos >= n_q:
            cdf = 1.0
        else:
            q0, q1 = float(qs[lo_pos - 1]), float(qs[lo_pos])
            frac = (v_clamped - q0) / max(1e-12, q1 - q0)
            cdf = (float(lo_pos - 1) + float(np.clip(frac, 0.0, 1.0))) / float(n_q - 1)
        log_norm = math.log1p(max(0.0, v_clamped - lo_bound)) / max(1e-9, math.log1p(span))
        return float(np.clip(0.5 * cdf + 0.5 * log_norm, 0.0, 1.0))
    return float(np.clip((val - lo_bound) / span, 0.0, 1.0))


def encode_table_predicates(
    query: Query,
    spec: TableSchemaSpec,
) -> tuple[np.ndarray, bool, tuple[tuple[str, str, float], ...]]:
    """Encode predicates belonging exclusively to ``spec.table_name``.

    For each filter column ``c`` in ``spec.filter_cols``, emits 4 normalized features:
      ``[has_lower, norm_lower, has_upper, norm_upper]`` in ``[0, 1]`` (equality sets both).
    """
    n_cols = len(spec.filter_cols)
    vec = np.zeros(max(1, n_cols * 4), dtype=np.float32)
    col_to_idx = {c: i for i, c in enumerate(spec.filter_cols)}
    lows = [None] * n_cols
    highs = [None] * n_cols
    raw_list: list[tuple[str, str, float]] = []

    for pred in query.filters:
        if pred.column.table != spec.table_name:
            continue
        cname = pred.column.name
        try:
            val = float(pred.value)
        except (TypeError, ValueError):
            continue
        raw_list.append((cname, str(pred.op), val))
        idx = col_to_idx.get(cname)
        if idx is None:
            continue
        norm = normalize_column_value(val, idx, spec)
        op = str(pred.op)
        if op == "=":
            lows[idx] = norm if lows[idx] is None else max(lows[idx], norm)
            highs[idx] = norm if highs[idx] is None else min(highs[idx], norm)
        elif op in (">", ">="):
            lows[idx] = norm if lows[idx] is None else max(lows[idx], norm)
        elif op in ("<", "<="):
            highs[idx] = norm if highs[idx] is None else min(highs[idx], norm)

    has_any = False
    for i in range(n_cols):
        base = i * 4
        if lows[i] is not None:
            vec[base + 0] = 1.0
            vec[base + 1] = float(lows[i])
            has_any = True
        if highs[i] is not None:
            vec[base + 2] = 1.0
            vec[base + 3] = float(highs[i])
            has_any = True
    return vec, has_any, tuple(sorted(raw_list))


def encode_distjoin_query(
    query: Query,
    table_specs: Mapping[str, TableSchemaSpec],
    *,
    sql: str = "",
) -> DistJoinExample:
    """Convert a parsed SQL ``Query`` into a decoupled ``DistJoinExample``."""
    tables = tuple(sorted(query.tables))
    pred_vecs: dict[str, np.ndarray] = {}
    has_flt: dict[str, bool] = {}
    raw_by_t: dict[str, tuple[tuple[str, str, float], ...]] = {}
    for t in tables:
        spec = table_specs.get(t)
        if spec is None:
            raise ValueError(f"Table {t!r} missing from DistJoin schema specs")
        v, h, raw = encode_table_predicates(query, spec)
        pred_vecs[t] = v
        has_flt[t] = h
        raw_by_t[t] = raw
    return DistJoinExample(
        tables=tables,
        table_pred_vecs=pred_vecs,
        table_has_filter=has_flt,
        raw_filters_by_table=raw_by_t,
        sql=sql,
    )


class SingleTableANPM(nn.Module):
    """Decoupled single-table Adaptive Neural Predicate Modulation (ANPM) model.

    Models ``P_t(bucket = k, pred_t)`` for one table using:
      - Static base bucket embedding table ``B in R^{K x R}`` and unconditional marginal
        log-distribution ``base_log_dist in R^K``;
      - HyperNetwork predicate modulator generating per-query low-rank dynamic bucket
        weights ``w_dyn(p) in R^R``, per-bucket affine gate ``gamma(p), beta(p)``,
        and log-selectivity ``log_sel(p) <= 0``.
    """

    def __init__(
        self,
        pred_dim: int,
        num_buckets: int,
        *,
        hidden_dim: int = 128,
        hyper_rank: int = 16,
        row_count: int = 1,
        base_marginal: np.ndarray | None = None,
    ):
        super().__init__()
        self.pred_dim = int(max(1, pred_dim))
        self.num_buckets = int(num_buckets)
        self.hidden_dim = int(hidden_dim)
        self.hyper_rank = int(hyper_rank)
        self.row_count = int(max(1, row_count))

        if base_marginal is None:
            init_marg = np.full(self.num_buckets, 1.0 / self.num_buckets, dtype=np.float32)
        else:
            arr = np.asarray(base_marginal, dtype=np.float64)
            arr = np.maximum(0.0, arr)
            s = float(arr.sum())
            init_marg = (arr / s if s > 0 else np.full(self.num_buckets, 1.0 / self.num_buckets)).astype(np.float32)

        self.register_buffer("base_marginal", torch.from_numpy(init_marg))
        self.register_buffer("base_log_marginal", torch.log(torch.clamp(self.base_marginal, min=1e-12)))

        # Low-rank bucket basis modulated dynamically by HyperNetwork outputs
        self.bucket_basis = nn.Parameter(torch.randn(self.num_buckets, self.hyper_rank) * 0.05)

        # Predicate encoder + HyperNetwork dynamic modulation heads (ANPM)
        self.pred_encoder = nn.Sequential(
            nn.Linear(self.pred_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.hyper_weight_gen = nn.Linear(self.hidden_dim, self.hyper_rank)
        self.hyper_scale_gen = nn.Linear(self.hidden_dim, self.num_buckets)
        self.hyper_shift_gen = nn.Linear(self.hidden_dim, self.num_buckets)
        self.sel_head = nn.Linear(self.hidden_dim, 1)

    def forward(self, pred_vecs: Tensor, has_filter: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return ``(joint_bucket_probs [B, K], selectivity [B])``.

        For rows with ``has_filter == False``, returns exact unconditional ``base_marginal``
        and selectivity ``1.0``.
        """
        h = self.pred_encoder(pred_vecs)
        dyn_w = self.hyper_weight_gen(h)  # [B, R]
        low_rank_logits = dyn_w @ self.bucket_basis.T  # [B, K]
        gamma = 1.0 + 0.5 * torch.tanh(self.hyper_scale_gen(h))
        beta = self.hyper_shift_gen(h)

        # Modulated conditional distribution P(k | pred)
        cond_logits = gamma * (self.base_log_marginal.unsqueeze(0) + low_rank_logits) + beta
        # Mask out structurally empty join-key buckets of this table
        empty_mask = self.base_marginal <= 0.0
        if empty_mask.any():
            cond_logits = cond_logits.masked_fill(empty_mask.unsqueeze(0), -1e9)
        cond_dist = torch.softmax(cond_logits, dim=-1)

        # Predicate selectivity s in [1 / N_t, 1] (prevents catastrophic numerical underflow)
        min_sel = 1.0 / float(self.row_count)
        sel = min_sel + (1.0 - min_sel) * torch.sigmoid(self.sel_head(h)).squeeze(-1)
        joint_probs = cond_dist * sel.unsqueeze(-1)

        if has_filter is not None:
            hf = has_filter.to(dtype=torch.bool, device=pred_vecs.device)
            base_exp = self.base_marginal.unsqueeze(0).expand_as(joint_probs)
            ones = torch.ones_like(sel)
            joint_probs = torch.where(hf.unsqueeze(-1), joint_probs, base_exp)
            sel = torch.where(hf, sel, ones)
        return joint_probs, sel


class DistJoinModel(nn.Module):
    """Collection of per-table decoupled ``SingleTableANPM`` models + analytical join combiner."""

    def __init__(
        self,
        config: DistJoinConfig,
        table_specs: Mapping[str, TableSchemaSpec],
        base_marginals: Mapping[str, np.ndarray] | None = None,
    ):
        super().__init__()
        self.config = config
        self.num_buckets = int(config.num_buckets)
        self.table_specs: dict[str, TableSchemaSpec] = dict(table_specs)
        self.unfiltered_join_cards: dict[str, float] = dict(config.unfiltered_join_cards or {})

        if config.bucket_key_counts:
            mk = np.asarray(config.bucket_key_counts, dtype=np.float64)
        else:
            mk = np.ones(self.num_buckets, dtype=np.float64)
        self.register_buffer("bucket_key_counts", torch.from_numpy(np.maximum(1.0, mk)))

        models: dict[str, SingleTableANPM] = {}
        for tname, spec in sorted(self.table_specs.items()):
            pred_dim = max(1, 4 * len(spec.filter_cols))
            marg = None if base_marginals is None else base_marginals.get(tname)
            models[tname] = SingleTableANPM(
                pred_dim,
                self.num_buckets,
                hidden_dim=config.hidden_dim,
                hyper_rank=config.hyper_rank,
                row_count=spec.row_count,
                base_marginal=marg,
            )
        self.table_models = nn.ModuleDict(models)

    @property
    def device(self) -> torch.device:
        return self.bucket_key_counts.device

    def predict_table_bucket_freqs(
        self,
        table_name: str,
        pred_vecs: np.ndarray,
        has_filter: np.ndarray,
    ) -> np.ndarray:
        """Predict per-query join-key bucket row counts ``N_t * P_t(k, pred_t)``."""
        mod: SingleTableANPM = self.table_models[table_name]  # type: ignore[assignment]
        pv = torch.as_tensor(pred_vecs, dtype=torch.float32, device=self.device)
        hf = torch.as_tensor(has_filter, dtype=torch.bool, device=self.device)
        joint_probs, _ = mod(pv, hf)
        freqs = joint_probs.detach().cpu().double().numpy() * float(mod.row_count)
        return freqs

    def analytical_join_from_freqs(
        self,
        tables: tuple[str, ...],
        per_table_freqs: Mapping[str, np.ndarray],
    ) -> float:
        """Combine decoupled per-table bucketed join-key frequency vectors analytically."""
        if len(tables) == 1:
            t0 = tables[0]
            return float(max(0.0, float(np.sum(per_table_freqs[t0]))))

        mk = self.bucket_key_counts.detach().cpu().double().numpy()
        # Analytical bucketed star-join expectation under within-bucket key uniformity:
        #   E[join rows in bucket k] = M_k * prod_{t in T} (f_t(k) / M_k)
        #                            = M_k^(1 - |T|) * prod_{t in T} f_t(k)
        n_tabs = len(tables)
        prod_f = np.ones(self.num_buckets, dtype=np.float64)
        prod_f0 = np.ones(self.num_buckets, dtype=np.float64)
        for t in tables:
            prod_f *= np.maximum(0.0, np.asarray(per_table_freqs[t], dtype=np.float64))
            mod: SingleTableANPM = self.table_models[t]  # type: ignore[assignment]
            base_f0 = mod.base_marginal.detach().cpu().double().numpy() * float(mod.row_count)
            prod_f0 *= np.maximum(0.0, base_f0)

        scale = np.power(mk, 1.0 - float(n_tabs))
        est_num = float(np.sum(prod_f * scale))
        join_key = ",".join(sorted(tables))
        if join_key in self.unfiltered_join_cards:
            est_den = float(np.sum(prod_f0 * scale))
            if est_den > 1e-12:
                return float(max(0.0, self.unfiltered_join_cards[join_key] * (est_num / est_den)))
        return float(max(0.0, est_num))


class DistJoinAdapter(BlackboxCardAdapter):
    """Tier-3 blackbox adapter for decoupled ``DistJoinModel``.

    Explicitly declares ``CapabilityTier.TIER3_BLACKBOX`` so ``UniversalCausalRouter``
    skips high-risk internal HyperNetwork weight editing and routes to Track B while
    supporting read-only ``forward_with_oracle_table_dist()`` causal attribution.
    """

    def __init__(self, model: DistJoinModel, *, device: torch.device | str | None = None):
        if not isinstance(model, DistJoinModel):
            raise ValueError("DistJoinAdapter requires a DistJoinModel instance")
        self.model = model if device is None else model.to(device)
        self.model.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.model.device

    def capability_tier(self) -> CapabilityTier:
        return CapabilityTier.TIER3_BLACKBOX

    @classmethod
    def save_checkpoint(cls, path: str | Path, model: DistJoinModel) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(model.config)
        cfg_dict["table_specs"] = {k: asdict(v) for k, v in model.table_specs.items()}
        cfg_dict["unfiltered_join_cards"] = dict(model.unfiltered_join_cards)
        payload = {
            "format": "distjoin-wsp-v1",
            "config": cfg_dict,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(payload, dest)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: torch.device | str = "cpu") -> "DistJoinAdapter":
        payload = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != "distjoin-wsp-v1":
            raise ValueError("unsupported DistJoin checkpoint format")
        cfg_raw = dict(payload["config"])
        specs_raw = cfg_raw.get("table_specs") or {}
        specs = {
            t: TableSchemaSpec(
                table_name=str(s["table_name"]),
                join_key_col=str(s["join_key_col"]),
                filter_cols=tuple(s["filter_cols"]),
                col_mins=tuple(float(x) for x in s["col_mins"]),
                col_maxs=tuple(float(x) for x in s["col_maxs"]),
                row_count=int(s["row_count"]),
                col_quantiles=tuple(tuple(float(x) for x in q) for q in (s.get("col_quantiles") or ())),
            )
            for t, s in specs_raw.items()
        }
        cfg = DistJoinConfig(
            num_buckets=int(cfg_raw["num_buckets"]),
            hidden_dim=int(cfg_raw["hidden_dim"]),
            hyper_rank=int(cfg_raw["hyper_rank"]),
            bucket_key_counts=tuple(float(x) for x in cfg_raw["bucket_key_counts"]),
            table_specs=specs_raw,
            unfiltered_join_cards={str(k): float(v) for k, v in (cfg_raw.get("unfiltered_join_cards") or {}).items()},
            database=str(cfg_raw.get("database", "imdb")),
            schema_id=str(cfg_raw.get("schema_id", "")),
        )
        model = DistJoinModel(cfg, specs)
        model.load_state_dict(payload["state_dict"], strict=True)
        return cls(model, device=device)

    @torch.no_grad()
    def _predict_batch_with_overrides(
        self,
        batch: Sequence[DistJoinExample],
        oracle_overrides: Mapping[str, Callable[[DistJoinExample], np.ndarray] | Mapping[tuple, np.ndarray]] | None = None,
    ) -> np.ndarray:
        n = len(batch)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        # Group queries per table so each SingleTableANPM runs in one batched GPU forward pass
        by_table_indices: dict[str, list[int]] = {}
        for idx, ex in enumerate(batch):
            for t in ex.tables:
                by_table_indices.setdefault(t, []).append(idx)

        table_freqs: dict[str, dict[int, np.ndarray]] = {}
        overrides = oracle_overrides or {}
        for t, idxs in by_table_indices.items():
            ov = overrides.get(t)
            if ov is not None:
                fmap: dict[int, np.ndarray] = {}
                for i in idxs:
                    ex = batch[i]
                    if callable(ov):
                        fmap[i] = np.asarray(ov(ex), dtype=np.float64)
                    else:
                        key = ex.raw_filters_by_table.get(t, ())
                        if key in ov:
                            fmap[i] = np.asarray(ov[key], dtype=np.float64)
                        else:
                            # Fall back to ANPM if key absent in precomputed map
                            fmap[i] = self.model.predict_table_bucket_freqs(
                                t,
                                ex.table_pred_vecs[t][None, :],
                                np.array([ex.table_has_filter[t]], dtype=bool),
                            )[0]
                table_freqs[t] = fmap
            else:
                pv = np.stack([batch[i].table_pred_vecs[t] for i in idxs], axis=0)
                hf = np.asarray([batch[i].table_has_filter[t] for i in idxs], dtype=bool)
                preds = self.model.predict_table_bucket_freqs(t, pv, hf)
                table_freqs[t] = {i: preds[pos] for pos, i in enumerate(idxs)}

        out = np.zeros(n, dtype=np.float64)
        for i, ex in enumerate(batch):
            per_t = {t: table_freqs[t][i] for t in ex.tables}
            out[i] = max(1.0, self.model.analytical_join_from_freqs(ex.tables, per_t))
        return out

    @torch.no_grad()
    def predict_cardinalities(self, batch: Sequence[DistJoinExample], *, hook_fns=None) -> np.ndarray:
        if hook_fns:
            raise ValueError("DistJoinAdapter is TIER3_BLACKBOX and does not support internal layer hooks")
        return self._predict_batch_with_overrides(batch, oracle_overrides=None)

    @torch.no_grad()
    def forward_with_oracle_table_dist(
        self,
        batch: Sequence[DistJoinExample],
        table_name: str,
        oracle_dist: Any,
    ) -> np.ndarray | None:
        """Read-only diagnostic forward pass replacing table ANPM output with exact table distribution.

        Args:
            batch: Sequence of ``DistJoinExample`` items.
            table_name: Single table name (e.g. ``"cast_info"``), OR ``"__ALL__"`` to replace
                all participating tables simultaneously with ``oracle_dist`` (mapping
                ``table_name -> callable_or_dict``).
            oracle_dist: Either a callable ``(example) -> bucket_freq_vec``, a dict mapping
                ``raw_filters_tuple -> bucket_freq_vec``, or (when ``table_name == "__ALL__"``)
                a mapping ``{table_name: callable_or_dict}``.
        """
        if table_name == "__ALL__":
            if not isinstance(oracle_dist, Mapping):
                raise ValueError("table_name='__ALL__' requires a mapping of table_name -> oracle_dist")
            return self._predict_batch_with_overrides(batch, oracle_overrides=oracle_dist)
        if table_name not in self.model.table_models:
            return None
        return self._predict_batch_with_overrides(batch, oracle_overrides={table_name: oracle_dist})


__all__ = [
    "DistJoinAdapter",
    "DistJoinConfig",
    "DistJoinExample",
    "DistJoinModel",
    "SingleTableANPM",
    "TableSchemaSpec",
    "encode_distjoin_query",
    "encode_table_predicates",
]
