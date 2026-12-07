"""Track B: Zero-backprop lightweight subgraph residual sketch for INPUT_FEATURE_BLINDSPOT clusters.

Strictly complementary to Track A (in-model static weight delta ΔW):
- Read-only base model weights: never mutates any neural parameter.
- Zero backpropagation: exact float64 closed-form Ridge Regression over 2nd-order joint
  SQL predicate interaction features extracted directly from ``Query.filters``.
- Exact signature isolation: activates ONLY for ``(join_subgraph_sig, filter_cols_sig)``
  keys flagged as input-feature blindspots; every other query (including Golden anchors)
  receives exactly ``0.0`` perturbation.
- Compact footprint (< 20 KB per blindspot signature) and sub-0.02 ms inference overhead.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from price.sql import Query, parse_sql
from wsp_card.core.subquery_data import filter_columns_signature, join_subgraph_signature


MAX_SKETCH_ENTRY_BYTES = 20_000
_RBF_CENTERS = (0.0, 0.3333333333333333, 0.6666666666666666, 1.0)
_RBF_SIGMA = 0.28
_GRID_CENTERS = (0.125, 0.375, 0.625, 0.875)
_GRID_SIGMA = 0.22
_ALPHAS = (0.1, 0.5, 2.0, 10.0, 30.0, 100.0)


@dataclass(frozen=True)
class SketchFitConfig:
    """Configuration for closed-form 2nd-order predicate residual ridge fitting."""

    min_samples: int = 12
    max_columns: int = 6
    alphas: tuple[float, ...] = _ALPHAS
    num_folds: int = 5
    min_oof_improvement_ratio: float = 0.05
    delta_margin: float = 1.0
    max_abs_delta_cap: float = 12.0
    pool_by_filter_signature: bool = True


@dataclass(frozen=True)
class SubgraphSketchEntry:
    """Compact closed-form ridge residual predictor for colliding blindspot signature(s)."""

    join_subgraph_sig: str
    filter_cols_sig: str
    columns: tuple[str, ...]
    col_mins: tuple[float, ...]
    col_maxs: tuple[float, ...]
    base_log_mean: float
    base_log_scale: float
    weights: tuple[float, ...]
    max_abs_delta: float
    alpha: float
    support_n: int
    oof_mae_before: float
    oof_mae_after: float
    oof_p95_before: float
    oof_p95_after: float
    subgraph_offsets: dict[str, float] | None = None

    @property
    def signature_key(self) -> tuple[str, str]:
        return (self.join_subgraph_sig, self.filter_cols_sig)


@dataclass(frozen=True)
class BlindspotSketchPatch:
    """Collection of isolated Track-B residual sketches keyed by blindspot signature."""

    schema: int
    entries: tuple[SubgraphSketchEntry, ...]

    def lookup_map(self) -> dict[tuple[str, str], SubgraphSketchEntry]:
        out: dict[tuple[str, str], SubgraphSketchEntry] = {}
        for entry in self.entries:
            if entry.subgraph_offsets is not None:
                for sub_sig in entry.subgraph_offsets:
                    out[(sub_sig, entry.filter_cols_sig)] = entry
            else:
                out[entry.signature_key] = entry
        return out

    def to_bytes(self) -> bytes:
        payload = {
            "schema": self.schema,
            "entries": [asdict(entry) for entry in self.entries],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")

    def compile(self) -> "CompiledBlindspotSketch":
        """Precompile integer slot tables and contiguous weight vectors for <0.02 ms inference."""
        return CompiledBlindspotSketch(self)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "BlindspotSketchPatch":
        payload = json.loads(raw.decode("utf-8"))
        if payload.get("schema") != 1 or not isinstance(payload.get("entries"), list):
            raise ValueError("unsupported blindspot sketch schema")
        entries = []
        for item in payload["entries"]:
            raw_off = item.get("subgraph_offsets")
            offsets = None if raw_off is None else {str(k): float(v) for k, v in raw_off.items()}
            entries.append(
                SubgraphSketchEntry(
                    join_subgraph_sig=str(item["join_subgraph_sig"]),
                    filter_cols_sig=str(item["filter_cols_sig"]),
                    columns=tuple(str(c) for c in item["columns"]),
                    col_mins=tuple(float(v) for v in item["col_mins"]),
                    col_maxs=tuple(float(v) for v in item["col_maxs"]),
                    base_log_mean=float(item["base_log_mean"]),
                    base_log_scale=float(item["base_log_scale"]),
                    weights=tuple(float(v) for v in item["weights"]),
                    max_abs_delta=float(item["max_abs_delta"]),
                    alpha=float(item["alpha"]),
                    support_n=int(item["support_n"]),
                    oof_mae_before=float(item["oof_mae_before"]),
                    oof_mae_after=float(item["oof_mae_after"]),
                    oof_p95_before=float(item["oof_p95_before"]),
                    oof_p95_after=float(item["oof_p95_after"]),
                    subgraph_offsets=offsets,
                )
            )
        return cls(schema=1, entries=tuple(entries))


def _col_key(col) -> str:
    return f"{col.table}.{col.name}"


def _literal_to_float(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value)
    try:
        return float(text)
    except ValueError:
        digest = sha256(text.encode("utf-8")).hexdigest()
        return float(int(digest[:12], 16)) / float(16**12)


def _extract_raw_bounds(query: Query, columns: Sequence[str]) -> list[tuple[float | None, float | None, bool]]:
    """Return (lo, hi, is_eq) per canonical column from Query.filters."""
    lo_map: dict[str, float] = {}
    hi_map: dict[str, float] = {}
    eq_map: dict[str, float] = {}
    for pred in query.filters:
        key = _col_key(pred.column)
        val = _literal_to_float(pred.value)
        op = str(pred.op).strip()
        if op == "=":
            eq_map[key] = val
            lo_map[key] = max(lo_map.get(key, -math.inf), val)
            hi_map[key] = min(hi_map.get(key, math.inf), val)
        elif op in (">", ">="):
            lo_map[key] = max(lo_map.get(key, -math.inf), val)
        elif op in ("<", "<="):
            hi_map[key] = min(hi_map.get(key, math.inf), val)
    out = []
    for col in columns:
        is_eq = col in eq_map
        lo = lo_map.get(col)
        hi = hi_map.get(col)
        if lo is not None and not math.isfinite(lo):
            lo = None
        if hi is not None and not math.isfinite(hi):
            hi = None
        out.append((lo, hi, is_eq))
    return out


def _featurize_query(
    query: Query,
    base_log_pred: float,
    columns: Sequence[str],
    col_mins: Sequence[float],
    col_maxs: Sequence[float],
    base_log_mean: float,
    base_log_scale: float,
) -> np.ndarray:
    """Build 2nd-order joint predicate & cross-interaction feature vector phi(q)."""
    raw_bounds = _extract_raw_bounds(query, columns)
    feats: list[float] = [1.0]

    # Normalized base log prediction + quadratic term
    z_norm = max(-4.0, min(4.0, (float(base_log_pred) - base_log_mean) / max(1e-6, base_log_scale)))
    feats.extend([z_norm, z_norm * z_norm])

    mids: list[float] = []
    los: list[float] = []
    his: list[float] = []
    spans: list[float] = []
    raw_los: list[float] = []
    raw_his: list[float] = []
    raw_mids: list[float] = []
    raw_spans: list[float] = []

    for (lo, hi, is_eq), cmin, cmax in zip(raw_bounds, col_mins, col_maxs, strict=True):
        denom = max(1e-9, cmax - cmin)
        r_lo = cmin if lo is None else lo
        r_hi = cmax if hi is None else hi
        if r_hi < r_lo:
            r_lo, r_hi = r_hi, r_lo
        raw_los.append(r_lo)
        raw_his.append(r_hi)
        raw_mids.append(0.5 * (r_lo + r_hi))
        raw_spans.append(max(0.0, r_hi - r_lo))

        n_lo = 0.0 if lo is None else max(-0.5, min(1.5, (lo - cmin) / denom))
        n_hi = 1.0 if hi is None else max(-0.5, min(1.5, (hi - cmin) / denom))
        if n_hi < n_lo:
            n_lo, n_hi = n_hi, n_lo
        if lo is not None and hi is None:
            n_anchor = n_lo
        elif hi is not None and lo is None:
            n_anchor = n_hi
        else:
            n_anchor = 0.5 * (n_lo + n_hi)
        n_span = max(0.0, n_hi - n_lo)
        los.append(n_lo)
        his.append(n_hi)
        mids.append(n_anchor)
        spans.append(n_span)
        feats.extend([
            n_lo,
            n_hi,
            n_anchor,
            n_span,
            math.log1p(n_span * 100.0),
            1.0 if is_eq else 0.0,
            1.0 if lo is not None else 0.0,
            1.0 if hi is not None else 0.0,
        ])
        # 1-D soft RBF basis over active coordinate to resolve sharp corner regions
        for center in _RBF_CENTERS:
            feats.append(math.exp(-0.5 * ((n_anchor - center) / _RBF_SIGMA) ** 2))
        feats.append(n_anchor * z_norm)
        feats.append(n_span * z_norm)

    # Pairwise 2nd-order interactions, interval-overlap geometry, endpoint log-ratios,
    # z_norm scaling interactions (so zero-row disjoint regions can cancel arbitrary base_log),
    # and 4x4 soft 2-D grid.
    _OFFSET_CENTERS = (-2.0, -1.2, -0.6, 0.0, 0.6, 1.2, 2.0)
    _OFFSET_SIGMA = 0.45
    _RATIO_CENTERS = (-0.5, -0.15, 0.0, 0.08, 0.2, 0.5) if len(columns) <= 4 else (-0.3, 0.0, 0.3)
    _RATIO_SIGMA = 0.15
    n_cols = len(columns)
    for a in range(n_cols):
        for b in range(a + 1, n_cols):
            n_scale = max(1e-4, 0.5 * (spans[a] + spans[b]))
            n_rel_off = max(-4.0, min(4.0, (mids[b] - mids[a]) / n_scale))
            n_ov_len = max(0.0, min(his[a], his[b]) - max(los[a], los[b]))
            n_ov_frac = n_ov_len / max(1e-6, min(spans[a], spans[b]) + 1e-6)

            r_scale = max(1e-4, 0.5 * (raw_spans[a] + raw_spans[b]))
            r_rel_off = max(-4.0, min(4.0, (raw_mids[b] - raw_mids[a]) / r_scale))
            r_ov_len = max(0.0, min(raw_his[a], raw_his[b]) - max(raw_los[a], raw_los[b]))
            r_ov_frac = min(1.0, r_ov_len / max(1e-6, min(raw_spans[a], raw_spans[b]) + 1e-6))
            r_disjoint = 1.0 if r_ov_len <= 0.0 else 0.0
            log_ratio = max(-6.0, min(6.0, math.log((abs(raw_mids[b]) + 1.0) / (abs(raw_mids[a]) + 1.0))))
            lr_hb_la = max(-6.0, min(6.0, math.log((abs(raw_his[b]) + 1.0) / (abs(raw_los[a]) + 1.0))))
            lr_ha_lb = max(-6.0, min(6.0, math.log((abs(raw_his[a]) + 1.0) / (abs(raw_los[b]) + 1.0))))

            feats.extend([
                mids[a] * mids[b],
                los[a] * his[b],
                his[a] * los[b],
                spans[a] * spans[b],
                abs(mids[a] - mids[b]),
                n_rel_off,
                abs(n_rel_off),
                n_ov_frac,
                n_ov_frac * z_norm,
                r_rel_off,
                abs(r_rel_off),
                r_ov_frac,
                r_ov_frac * z_norm,
                r_disjoint,
                r_disjoint * z_norm,
                log_ratio,
                log_ratio * z_norm,
                lr_hb_la,
                lr_hb_la * z_norm,
                lr_ha_lb,
                lr_ha_lb * z_norm,
            ])
            for rc in _RATIO_CENTERS:
                rb1 = math.exp(-0.5 * ((lr_hb_la - rc) / _RATIO_SIGMA) ** 2)
                rb2 = math.exp(-0.5 * ((lr_ha_lb - rc) / _RATIO_SIGMA) ** 2)
                rb3 = math.exp(-0.5 * ((log_ratio - rc) / _RATIO_SIGMA) ** 2)
                feats.extend([rb1, rb2, rb3, rb1 * z_norm, rb2 * z_norm, rb3 * z_norm])
            for oc in _OFFSET_CENTERS:
                feats.append(math.exp(-0.5 * ((n_rel_off - oc) / _OFFSET_SIGMA) ** 2))
                feats.append(math.exp(-0.5 * ((r_rel_off - oc) / _OFFSET_SIGMA) ** 2))
            for ca in _GRID_CENTERS:
                ga = math.exp(-0.5 * ((mids[a] - ca) / _GRID_SIGMA) ** 2)
                for cb in _GRID_CENTERS:
                    gb = math.exp(-0.5 * ((mids[b] - cb) / _GRID_SIGMA) ** 2)
                    feats.append(ga * gb)

    return np.asarray(feats, dtype=np.float64)


def _solve_ridge(phi: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    d = phi.shape[1]
    reg = np.eye(d, dtype=np.float64) * float(alpha)
    reg[0, 0] = min(1e-4, float(alpha))  # light penalty on intercept
    gram = phi.T @ phi + reg
    rhs = phi.T @ target
    return np.linalg.solve(gram, rhs)


def _source_folds(source_ids: Sequence[str], num_folds: int) -> np.ndarray:
    unique_sources = sorted(set(source_ids))
    k = max(2, min(num_folds, len(unique_sources)))
    src_to_fold = {
        src: int(sha256(f"blindspot-fold\0{src}".encode("utf-8")).hexdigest()[:12], 16) % k
        for src in unique_sources
    }
    return np.asarray([src_to_fold[s] for s in source_ids], dtype=np.int64)


def fit_blindspot_sketch(
    queries: Sequence[Query],
    base_log_preds: Sequence[float],
    true_log_cards: Sequence[float],
    *,
    database: str = "",
    source_ids: Sequence[str] | None = None,
    target_signatures: Iterable[tuple[str, str]] | None = None,
    config: SketchFitConfig = SketchFitConfig(),
) -> BlindspotSketchPatch:
    """Fit isolated zero-backprop 2nd-order ridge residual sketches for blindspot signatures.

    Parameters
    ----------
    queries:
        Parsed ``Query`` objects from the visible ``support`` split.
    base_log_preds:
        Base model log-cardinality predictions (``ln(max(1, pred))``).
    true_log_cards:
        Exact log-cardinalities (``ln(max(1, truth))``) on ``support``.
    database:
        Database tag matching ``join_subgraph_signature(..., database=database)``.
    source_ids:
        Parent root query IDs for strictly source-isolated OOF cross-validation.
    target_signatures:
        Whitelist of ``(join_subgraph_sig, filter_cols_sig)`` signatures flagged as
        ``INPUT_FEATURE_BLINDSPOT`` by the three-tier honest diagnostic gate. If omitted,
        evaluates every grouped signature with >= ``config.min_samples`` rows.
    """
    n = len(queries)
    if not (n == len(base_log_preds) == len(true_log_cards)):
        raise ValueError("queries, base_log_preds, and true_log_cards must have the same length")
    if source_ids is not None and len(source_ids) != n:
        raise ValueError("source_ids must match queries length")

    whitelist = None if target_signatures is None else set(target_signatures)
    sub_sigs_all = [join_subgraph_signature(q, database=database) for q in queries]
    flt_sigs_all = [filter_columns_signature(q) for q in queries]

    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx in range(n):
        sig = (sub_sigs_all[idx], flt_sigs_all[idx])
        if whitelist is not None and sig not in whitelist:
            continue
        group_key = ("*", flt_sigs_all[idx]) if config.pool_by_filter_signature else sig
        grouped[group_key].append(idx)

    entries: list[SubgraphSketchEntry] = []
    for (g_sub, flt_sig), indices in sorted(grouped.items()):
        if len(indices) < config.min_samples:
            continue
        cols = sorted({_col_key(p.column) for i in indices for p in queries[i].filters})
        if not cols or len(cols) > config.max_columns:
            continue

        # Collect per-column scalar min/max strictly on support rows
        col_vals: dict[str, list[float]] = {c: [] for c in cols}
        for i in indices:
            for p in queries[i].filters:
                ck = _col_key(p.column)
                if ck in col_vals:
                    col_vals[ck].append(_literal_to_float(p.value))
        col_mins = tuple(float(min(col_vals[c])) if col_vals[c] else 0.0 for c in cols)
        col_maxs = tuple(float(max(col_vals[c])) if col_vals[c] else 1.0 for c in cols)

        base_arr = np.asarray([float(base_log_preds[i]) for i in indices], dtype=np.float64)
        true_arr = np.asarray([float(true_log_cards[i]) for i in indices], dtype=np.float64)
        target_res = true_arr - base_arr
        base_mean = float(np.mean(base_arr))
        base_scale = float(max(1.0, np.std(base_arr)))

        base_phi = np.stack([
            _featurize_query(queries[i], float(base_log_preds[i]), cols, col_mins, col_maxs, base_mean, base_scale)
            for i in indices
        ])
        uniq_subs = sorted({sub_sigs_all[i] for i in indices})
        pooled = config.pool_by_filter_signature and len(uniq_subs) > 1
        if pooled:
            sub_to_col = {s: j for j, s in enumerate(uniq_subs)}
            oh = np.zeros((len(indices), len(uniq_subs)), dtype=np.float64)
            for row_j, idx in enumerate(indices):
                oh[row_j, sub_to_col[sub_sigs_all[idx]]] = 1.0
            phi = np.hstack([base_phi, oh])
        else:
            phi = base_phi
        max_abs_delta = float(min(config.max_abs_delta_cap, np.max(np.abs(target_res)) + config.delta_margin))

        if source_ids is not None:
            srcs = [str(source_ids[i]) for i in indices]
        elif pooled:
            # Isolate sibling subqueries sharing identical filter literals into the same CV fold
            srcs = [
                json.dumps(
                    sorted((p.column.table, p.column.name, p.op, str(p.value)) for p in queries[i].filters),
                    separators=(",", ":"),
                )
                for i in indices
            ]
        else:
            srcs = [str(i) for i in indices]
        folds = _source_folds(srcs, config.num_folds)
        unique_folds = np.unique(folds)
        if len(unique_folds) < 2:
            continue

        oof_mae_before = float(np.mean(np.abs(target_res)))
        oof_p95_before = float(np.percentile(np.abs(target_res), 95))

        best_alpha = None
        best_oof_pred = None
        best_mae = math.inf
        for alpha in config.alphas:
            oof_pred = np.zeros(len(indices), dtype=np.float64)
            for f in unique_folds:
                tr = folds != f
                va = folds == f
                if not tr.any() or not va.any():
                    continue
                w_fold = _solve_ridge(phi[tr], target_res[tr], alpha)
                oof_pred[va] = np.clip(phi[va] @ w_fold, -max_abs_delta, max_abs_delta)
            mae = float(np.mean(np.abs(target_res - oof_pred)))
            if mae < best_mae:
                best_mae = mae
                best_alpha = float(alpha)
                best_oof_pred = oof_pred

        if best_alpha is None or best_oof_pred is None:
            continue
        oof_p95_after = float(np.percentile(np.abs(target_res - best_oof_pred), 95))
        # Self-gating safety: only enroll if OOF error genuinely improves
        rel_imp = (oof_mae_before - best_mae) / max(1e-9, oof_mae_before)
        if rel_imp < config.min_oof_improvement_ratio:
            continue

        final_w = _solve_ridge(phi, target_res, best_alpha)
        if pooled:
            d_base = base_phi.shape[1]
            shared_w = final_w[:d_base]
            sub_offsets = {s: float(final_w[d_base + j]) for j, s in enumerate(uniq_subs)}
            entry_sub_sig = "*"
        else:
            shared_w = final_w
            sub_offsets = None
            entry_sub_sig = uniq_subs[0]

        entry = SubgraphSketchEntry(
            join_subgraph_sig=entry_sub_sig,
            filter_cols_sig=flt_sig,
            columns=tuple(cols),
            col_mins=col_mins,
            col_maxs=col_maxs,
            base_log_mean=base_mean,
            base_log_scale=base_scale,
            weights=tuple(float(v) for v in shared_w.tolist()),
            max_abs_delta=max_abs_delta,
            alpha=best_alpha,
            support_n=len(indices),
            oof_mae_before=oof_mae_before,
            oof_mae_after=best_mae,
            oof_p95_before=oof_p95_before,
            oof_p95_after=oof_p95_after,
            subgraph_offsets=sub_offsets,
        )
        entry_bytes = len(json.dumps(asdict(entry), separators=(",", ":")).encode("utf-8"))
        if entry_bytes > MAX_SKETCH_ENTRY_BYTES:
            raise ValueError(f"blindspot sketch entry ({entry_bytes} B) exceeds limit {MAX_SKETCH_ENTRY_BYTES}")
        entries.append(entry)

    return BlindspotSketchPatch(schema=1, entries=tuple(entries))


_OFFSET_CENTERS_ARR = np.asarray((-2.0, -1.2, -0.6, 0.0, 0.6, 1.2, 2.0), dtype=np.float64)
_OFFSET_SIGMA = 0.45
_RATIO_CENTERS_SHORT = np.asarray((-0.5, -0.15, 0.0, 0.08, 0.2, 0.5), dtype=np.float64)
_RATIO_CENTERS_LONG = np.asarray((-0.3, 0.0, 0.3), dtype=np.float64)
_RATIO_SIGMA = 0.15
_RBF_CENTERS_ARR = np.asarray(_RBF_CENTERS, dtype=np.float64)
_GRID_CENTERS_ARR = np.asarray(_GRID_CENTERS, dtype=np.float64)


@dataclass(frozen=True)
class _CompiledEntry:
    entry: SubgraphSketchEntry
    col_pair_to_slot: dict[tuple[str, str], int]
    col_mins: np.ndarray
    col_maxs: np.ndarray
    inv_spans: np.ndarray
    weights: np.ndarray
    inv_base_scale: float
    ratio_centers: np.ndarray


class CompiledBlindspotSketch:
    """Precompiled integer-slot vectorized evaluator for ``BlindspotSketchPatch``."""

    def __init__(self, patch: BlindspotSketchPatch):
        self.patch = patch
        self.lookup: dict[tuple[str, str], _CompiledEntry] = {}
        self.valid_flt_sigs: frozenset[str] = frozenset(e.filter_cols_sig for e in patch.entries)
        self.valid_col_sets: frozenset[frozenset[tuple[str, str]]] = frozenset(
            frozenset(
                (c.split(".", 1)[0], c.split(".", 1)[1])
                for c in e.columns
                if "." in c
            )
            for e in patch.entries
        )
        self._flt_sig_cache: dict[frozenset[tuple[str, str]], str] = {}
        self._sub_sig_cache: dict[tuple[frozenset[str], frozenset[tuple[str, str, str, str]]], str] = {}
        for entry in patch.entries:
            pair_to_slot: dict[tuple[str, str], int] = {}
            for slot, col_str in enumerate(entry.columns):
                if "." in col_str:
                    t, c = col_str.split(".", 1)
                    pair_to_slot[(t, c)] = slot
            col_set = frozenset(pair_to_slot.keys())
            self._flt_sig_cache[col_set] = entry.filter_cols_sig
            cmins = np.asarray(entry.col_mins, dtype=np.float64)
            cmaxs = np.asarray(entry.col_maxs, dtype=np.float64)
            inv_spans = 1.0 / np.maximum(1e-9, cmaxs - cmins)
            ce = _CompiledEntry(
                entry=entry,
                col_pair_to_slot=pair_to_slot,
                col_mins=cmins,
                col_maxs=cmaxs,
                inv_spans=inv_spans,
                weights=np.ascontiguousarray(entry.weights, dtype=np.float64),
                inv_base_scale=1.0 / max(1e-6, float(entry.base_log_scale)),
                ratio_centers=_RATIO_CENTERS_SHORT if len(entry.columns) <= 4 else _RATIO_CENTERS_LONG,
            )
            if entry.subgraph_offsets is not None:
                for sub_sig in entry.subgraph_offsets:
                    self.lookup[(sub_sig, entry.filter_cols_sig)] = ce
            else:
                self.lookup[entry.signature_key] = ce

    def predict_batch(
        self,
        queries: Sequence[Query],
        base_log_preds: Sequence[float],
        *,
        database: str = "",
        precomputed_sigs: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[np.ndarray, int]:
        n = len(queries)
        deltas = np.zeros(n, dtype=np.float64)
        if not self.lookup or n == 0:
            return deltas, 0

        # Fast-path signature matching grouped by compiled entry
        grouped: dict[int, tuple[_CompiledEntry, list[int], list[str]]] = {}
        hits = 0
        lookup = self.lookup
        valid_flts = self.valid_flt_sigs
        if precomputed_sigs is not None:
            for idx, sig in enumerate(precomputed_sigs):
                ce = lookup.get(sig)
                if ce is None:
                    continue
                hits += 1
                key = id(ce)
                bucket = grouped.get(key)
                if bucket is None:
                    grouped[key] = (ce, [idx], [sig[0]])
                else:
                    bucket[1].append(idx)
                    bucket[2].append(sig[0])
        else:
            flt_cache = self._flt_sig_cache
            sub_cache = self._sub_sig_cache
            for idx, q in enumerate(queries):
                flts = q.filters
                if not flts:
                    continue
                col_set = frozenset((p.column.table, p.column.name) for p in flts)
                flt_sig = flt_cache.get(col_set)
                if flt_sig is None:
                    continue
                jkey = (
                    database,
                    frozenset(q.tables),
                    frozenset(
                        (j.left.table, j.left.name, j.right.table, j.right.name)
                        for j in q.joins
                    ),
                )
                sub_sig = sub_cache.get(jkey)
                if sub_sig is None:
                    sub_sig = join_subgraph_signature(q, database=database)
                    sub_cache[jkey] = sub_sig
                ce = lookup.get((sub_sig, flt_sig))
                if ce is None:
                    continue
                hits += 1
                key = id(ce)
                bucket = grouped.get(key)
                if bucket is None:
                    grouped[key] = (ce, [idx], [sub_sig])
                else:
                    bucket[1].append(idx)
                    bucket[2].append(sub_sig)

        if not hits:
            return deltas, 0

        base_arr_all = np.asarray(base_log_preds, dtype=np.float64)
        for ce, idxs, sub_sigs in grouped.values():
            m = len(idxs)
            k = len(ce.entry.columns)
            slot_map = ce.col_pair_to_slot
            lo_mat = np.full((m, k), -math.inf, dtype=np.float64)
            hi_mat = np.full((m, k), math.inf, dtype=np.float64)
            has_lo = np.zeros((m, k), dtype=np.float64)
            has_hi = np.zeros((m, k), dtype=np.float64)
            is_eq = np.zeros((m, k), dtype=np.float64)

            for r_i, q_idx in enumerate(idxs):
                for pred in queries[q_idx].filters:
                    slot = slot_map.get((pred.column.table, pred.column.name))
                    if slot is None:
                        continue
                    v = pred.value
                    val = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _literal_to_float(v)
                    if not math.isfinite(val):
                        continue
                    op = pred.op
                    if op == "=":
                        is_eq[r_i, slot] = 1.0
                        has_lo[r_i, slot] = 1.0
                        has_hi[r_i, slot] = 1.0
                        if val > lo_mat[r_i, slot]:
                            lo_mat[r_i, slot] = val
                        if val < hi_mat[r_i, slot]:
                            hi_mat[r_i, slot] = val
                    elif op == ">=" or op == ">":
                        has_lo[r_i, slot] = 1.0
                        if val > lo_mat[r_i, slot]:
                            lo_mat[r_i, slot] = val
                    elif op == "<=" or op == "<":
                        has_hi[r_i, slot] = 1.0
                        if val < hi_mat[r_i, slot]:
                            hi_mat[r_i, slot] = val

            z_norm = np.clip((base_arr_all[idxs] - ce.entry.base_log_mean) * ce.inv_base_scale, -4.0, 4.0)
            cmin_row = ce.col_mins[None, :]
            cmax_row = ce.col_maxs[None, :]
            r_lo = np.where(has_lo > 0.5, lo_mat, cmin_row)
            r_hi = np.where(has_hi > 0.5, hi_mat, cmax_row)
            swap_r = r_hi < r_lo
            if swap_r.any():
                r_lo_new = np.where(swap_r, r_hi, r_lo)
                r_hi = np.where(swap_r, r_lo, r_hi)
                r_lo = r_lo_new
            r_mid = 0.5 * (r_lo + r_hi)
            r_span = np.maximum(0.0, r_hi - r_lo)

            n_lo = np.where(has_lo > 0.5, np.clip((lo_mat - cmin_row) * ce.inv_spans[None, :], -0.5, 1.5), 0.0)
            n_hi = np.where(has_hi > 0.5, np.clip((hi_mat - cmin_row) * ce.inv_spans[None, :], -0.5, 1.5), 1.0)
            swap_n = n_hi < n_lo
            if swap_n.any():
                n_lo_new = np.where(swap_n, n_hi, n_lo)
                n_hi = np.where(swap_n, n_lo, n_hi)
                n_lo = n_lo_new
            only_lo = (has_lo > 0.5) & (has_hi < 0.5)
            only_hi = (has_hi > 0.5) & (has_lo < 0.5)
            n_anchor = np.where(only_lo, n_lo, np.where(only_hi, n_hi, 0.5 * (n_lo + n_hi)))
            n_span = np.maximum(0.0, n_hi - n_lo)

            blocks: list[np.ndarray] = [
                np.ones((m, 1), dtype=np.float64),
                z_norm[:, None],
                (z_norm * z_norm)[:, None],
            ]
            for c_i in range(k):
                na = n_anchor[:, c_i]
                ns = n_span[:, c_i]
                rbf_1d = np.exp(-0.5 * ((na[:, None] - _RBF_CENTERS_ARR[None, :]) / _RBF_SIGMA) ** 2)
                blocks.append(
                    np.column_stack([
                        n_lo[:, c_i],
                        n_hi[:, c_i],
                        na,
                        ns,
                        np.log1p(ns * 100.0),
                        is_eq[:, c_i],
                        has_lo[:, c_i],
                        has_hi[:, c_i],
                        rbf_1d,
                        na * z_norm,
                        ns * z_norm,
                    ])
                )

            rc = ce.ratio_centers
            for a in range(k):
                for b in range(a + 1, k):
                    ma, mb = n_anchor[:, a], n_anchor[:, b]
                    la, lb = n_lo[:, a], n_lo[:, b]
                    ha, hb = n_hi[:, a], n_hi[:, b]
                    sa, sb = n_span[:, a], n_span[:, b]
                    n_scale = np.maximum(1e-4, 0.5 * (sa + sb))
                    n_rel_off = np.clip((mb - ma) / n_scale, -4.0, 4.0)
                    n_ov_len = np.maximum(0.0, np.minimum(ha, hb) - np.maximum(la, lb))
                    n_ov_frac = n_ov_len / np.maximum(1e-6, np.minimum(sa, sb) + 1e-6)

                    rma, rmb = r_mid[:, a], r_mid[:, b]
                    rla, rlb = r_lo[:, a], r_lo[:, b]
                    rha, rhb = r_hi[:, a], r_hi[:, b]
                    rsa, rsb = r_span[:, a], r_span[:, b]
                    r_scale = np.maximum(1e-4, 0.5 * (rsa + rsb))
                    r_rel_off = np.clip((rmb - rma) / r_scale, -4.0, 4.0)
                    r_ov_len = np.maximum(0.0, np.minimum(rha, rhb) - np.maximum(rla, rlb))
                    r_ov_frac = np.minimum(1.0, r_ov_len / np.maximum(1e-6, np.minimum(rsa, rsb) + 1e-6))
                    r_disjoint = (r_ov_len <= 0.0).astype(np.float64)
                    log_ratio = np.clip(np.log((np.abs(rmb) + 1.0) / (np.abs(rma) + 1.0)), -6.0, 6.0)
                    lr_hb_la = np.clip(np.log((np.abs(rhb) + 1.0) / (np.abs(rla) + 1.0)), -6.0, 6.0)
                    lr_ha_lb = np.clip(np.log((np.abs(rha) + 1.0) / (np.abs(rlb) + 1.0)), -6.0, 6.0)

                    blocks.append(
                        np.column_stack([
                            ma * mb, la * hb, ha * lb, sa * sb, np.abs(ma - mb),
                            n_rel_off, np.abs(n_rel_off), n_ov_frac, n_ov_frac * z_norm,
                            r_rel_off, np.abs(r_rel_off), r_ov_frac, r_ov_frac * z_norm,
                            r_disjoint, r_disjoint * z_norm,
                            log_ratio, log_ratio * z_norm,
                            lr_hb_la, lr_hb_la * z_norm,
                            lr_ha_lb, lr_ha_lb * z_norm,
                        ])
                    )
                    rb1 = np.exp(-0.5 * ((lr_hb_la[:, None] - rc[None, :]) / _RATIO_SIGMA) ** 2)
                    rb2 = np.exp(-0.5 * ((lr_ha_lb[:, None] - rc[None, :]) / _RATIO_SIGMA) ** 2)
                    rb3 = np.exp(-0.5 * ((log_ratio[:, None] - rc[None, :]) / _RATIO_SIGMA) ** 2)
                    # Interleave [rb1_j, rb2_j, rb3_j, rb1_j*z, rb2_j*z, rb3_j*z] per center j
                    rc_cols = []
                    for j in range(len(rc)):
                        rc_cols.extend([rb1[:, j], rb2[:, j], rb3[:, j], rb1[:, j] * z_norm, rb2[:, j] * z_norm, rb3[:, j] * z_norm])
                    blocks.append(np.column_stack(rc_cols))

                    ob1 = np.exp(-0.5 * ((n_rel_off[:, None] - _OFFSET_CENTERS_ARR[None, :]) / _OFFSET_SIGMA) ** 2)
                    ob2 = np.exp(-0.5 * ((r_rel_off[:, None] - _OFFSET_CENTERS_ARR[None, :]) / _OFFSET_SIGMA) ** 2)
                    off_cols = []
                    for j in range(len(_OFFSET_CENTERS_ARR)):
                        off_cols.extend([ob1[:, j], ob2[:, j]])
                    blocks.append(np.column_stack(off_cols))

                    ga = np.exp(-0.5 * ((ma[:, None] - _GRID_CENTERS_ARR[None, :]) / _GRID_SIGMA) ** 2)
                    gb = np.exp(-0.5 * ((mb[:, None] - _GRID_CENTERS_ARR[None, :]) / _GRID_SIGMA) ** 2)
                    grid = (ga[:, :, None] * gb[:, None, :]).reshape(m, -1)
                    blocks.append(grid)

            phi = np.hstack(blocks)
            raw = phi @ ce.weights
            if ce.entry.subgraph_offsets is not None:
                offs = np.asarray([float(ce.entry.subgraph_offsets.get(ss, 0.0)) for ss in sub_sigs], dtype=np.float64)
                raw = raw + offs
            raw = np.clip(raw, -ce.entry.max_abs_delta, ce.entry.max_abs_delta)
            deltas[idxs] = raw

        return deltas, hits


_COMPILED_CACHE: dict[int, tuple[BlindspotSketchPatch, CompiledBlindspotSketch]] = {}


def _get_compiled(sketch: BlindspotSketchPatch) -> CompiledBlindspotSketch:
    key = id(sketch)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None and cached[0] is sketch:
        return cached[1]
    compiled = sketch.compile()
    if len(_COMPILED_CACHE) > 64:
        _COMPILED_CACHE.clear()
    _COMPILED_CACHE[key] = (sketch, compiled)
    return compiled


def predict_sketch_log_deltas(
    queries: Sequence[Query],
    base_log_preds: Sequence[float],
    sketch: BlindspotSketchPatch,
    *,
    database: str = "",
    precomputed_sigs: Sequence[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, int]:
    """Return per-query log-space corrections (exact 0.0 for every non-blindspot query)."""
    compiled = _get_compiled(sketch)
    return compiled.predict_batch(
        queries, base_log_preds, database=database, precomputed_sigs=precomputed_sigs
    )


def apply_blindspot_sketch_cards(
    base_cards: Sequence[float],
    queries: Sequence[Query],
    sketch: BlindspotSketchPatch,
    *,
    database: str = "",
    upper_bounds: Sequence[float] | None = None,
    min_card: float = 1.0,
    precomputed_sigs: Sequence[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, int]:
    """Apply Track-B sketch corrections in cardinality space with exact 0-touch isolation."""
    base_arr = np.asarray(base_cards, dtype=np.float64)
    base_logs = np.log(np.maximum(1.0, base_arr))
    deltas, hits = predict_sketch_log_deltas(
        queries, base_logs, sketch, database=database, precomputed_sigs=precomputed_sigs
    )
    out = np.array(base_arr, copy=True)
    if hits:
        mask = deltas != 0.0
        out[mask] = np.maximum(float(min_card), np.exp(np.maximum(0.0, base_logs[mask] + deltas[mask])))
        if upper_bounds is not None:
            ub = np.asarray(upper_bounds, dtype=np.float64)
            out[mask] = np.minimum(ub[mask], out[mask])
    return out, hits


def enforce_query_plan_bounds(
    cand_map: Mapping[str, float],
    sql_by_key: Mapping[str, str],
    upper_by_key: Mapping[str, float],
    width_by_sql: Mapping[str, int],
    *,
    min_w1_card: float = 1.0,
    min_join_card: float = 1.0,
    empty_w1_threshold: float = 1.8,
    empty_super_join_threshold: float = 5.0,
    base_map: Mapping[str, float] | None = None,
    monotonic_tables: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, float]:
    """Enforce deterministic physical bounds and empty-scan consistency for PG V7 replay.

    1. Clamps every subquery strictly into ``[min_card, upper_bound]``.
    2. When ``monotonic_tables`` maps each key to its table set:
       - When a single-table scan (``w=1``) is suppressed into the near-empty regime
         (``out[k] <= empty_w1_threshold`` and not lifted above ``base_map[k]``),
         that scan snaps to ``1.0`` and any superset join whose own estimate is also
         near-empty (``<= empty_super_join_threshold``) snaps consistently to ``1.0``,
         preventing PG 13.1 ``Inner Unique`` divergence during fixed-plan replay.
       - Any join cannot exceed the product of its disjoint children's estimated cardinalities.
    """
    out: dict[str, float] = {}
    for k, raw in cand_map.items():
        ub = float(upper_by_key.get(k, max(1.0, float(raw))))
        w = int(width_by_sql.get(sql_by_key[k], 2))
        floor = min(ub, float(min_w1_card if w == 1 else min_join_card))
        val = float(raw)
        if not math.isfinite(val):
            val = floor
        out[k] = min(ub, max(floor, val))

    if monotonic_tables is not None:
        # Step A: Identify suppressed near-empty w=1 base scans (purely from candidate/base estimates)
        empty_tables: set[str] = set()
        if empty_w1_threshold > 0.0:
            for k, tset in monotonic_tables.items():
                if len(tset) == 1 and k in out and out[k] <= float(empty_w1_threshold):
                    if base_map is not None and k in base_map and out[k] > float(base_map[k]) + 1e-9:
                        continue
                    out[k] = min(float(upper_by_key.get(k, 1.0)), 1.0)
                    empty_tables.update(tset)
        # Step B: Propagate empty-scan consistency to near-empty superset joins
        if empty_tables and empty_super_join_threshold > 0.0:
            for k, tset in monotonic_tables.items():
                if len(tset) >= 2 and k in out and (tset & empty_tables):
                    if out[k] <= float(empty_super_join_threshold):
                        out[k] = min(float(upper_by_key.get(k, 1.0)), 1.0)
        # Step C: Product upper-bound monotonicity over disjoint children
        ordered = sorted(out.keys(), key=lambda key: (len(monotonic_tables.get(key, frozenset())), key))
        for k in ordered:
            tset = monotonic_tables.get(k)
            if not tset or len(tset) < 2:
                continue
            for k1 in ordered:
                t1 = monotonic_tables.get(k1)
                if not t1 or len(t1) >= len(tset) or not (t1 < tset):
                    continue
                rem = tset - t1
                for k2 in ordered:
                    if monotonic_tables.get(k2) == rem:
                        prod_ub = out[k1] * out[k2]
                        if out[k] > prod_ub:
                            out[k] = max(float(min_join_card), prod_ub)
    return out


def save_blindspot_sketch(path: str | Path, sketch: BlindspotSketchPatch) -> dict[str, Any]:
    raw = sketch.to_bytes()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return {
        "file": dest.name,
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "entries": len(sketch.entries),
    }


def load_blindspot_sketch(path: str | Path) -> BlindspotSketchPatch:
    return BlindspotSketchPatch.from_bytes(Path(path).read_bytes())



# Backward-compatible re-exports of universal factorized Track-B module
from .factorized_sketch import (
    CompiledFactorizedSketch,
    FactorizedSketchConfig,
    FactorizedSoftNullspaceSketch,
    apply_factorized_sketch_cards,
    fit_factorized_soft_nullspace_sketch,
    load_factorized_sketch,
    predict_factorized_sketch_log_deltas,
    save_factorized_sketch,
)

__all__ = [
    "BlindspotSketchPatch",
    "CompiledBlindspotSketch",
    "CompiledFactorizedSketch",
    "FactorizedSketchConfig",
    "FactorizedSoftNullspaceSketch",
    "MAX_SKETCH_ENTRY_BYTES",
    "SketchFitConfig",
    "SubgraphSketchEntry",
    "apply_blindspot_sketch_cards",
    "apply_factorized_sketch_cards",
    "enforce_query_plan_bounds",
    "fit_blindspot_sketch",
    "fit_factorized_soft_nullspace_sketch",
    "load_blindspot_sketch",
    "load_factorized_sketch",
    "predict_factorized_sketch_log_deltas",
    "predict_sketch_log_deltas",
    "save_blindspot_sketch",
    "save_factorized_sketch",
]
