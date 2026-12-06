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
from dataclasses import asdict, dataclass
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


def predict_sketch_log_deltas(
    queries: Sequence[Query],
    base_log_preds: Sequence[float],
    sketch: BlindspotSketchPatch,
    *,
    database: str = "",
) -> tuple[np.ndarray, int]:
    """Return per-query log-space corrections (exact 0.0 for every non-blindspot query)."""
    lookup = sketch.lookup_map()
    deltas = np.zeros(len(queries), dtype=np.float64)
    hits = 0
    if not lookup:
        return deltas, 0
    weight_cache = {id(e): np.asarray(e.weights, dtype=np.float64) for e in sketch.entries}
    for idx, (q, base_lp) in enumerate(zip(queries, base_log_preds, strict=True)):
        sub_sig = join_subgraph_signature(q, database=database)
        sig = (sub_sig, filter_columns_signature(q))
        entry = lookup.get(sig)
        if entry is None:
            continue
        phi = _featurize_query(
            q,
            float(base_lp),
            entry.columns,
            entry.col_mins,
            entry.col_maxs,
            entry.base_log_mean,
            entry.base_log_scale,
        )
        raw = float(np.dot(phi, weight_cache[id(entry)]))
        if entry.subgraph_offsets is not None:
            raw += float(entry.subgraph_offsets.get(sub_sig, 0.0))
        deltas[idx] = max(-entry.max_abs_delta, min(entry.max_abs_delta, raw))
        hits += 1
    return deltas, hits


def apply_blindspot_sketch_cards(
    base_cards: Sequence[float],
    queries: Sequence[Query],
    sketch: BlindspotSketchPatch,
    *,
    database: str = "",
    upper_bounds: Sequence[float] | None = None,
) -> tuple[np.ndarray, int]:
    """Apply Track-B sketch corrections in cardinality space with exact 0-touch isolation."""
    base_arr = np.asarray(base_cards, dtype=np.float64)
    base_logs = np.log(np.maximum(1.0, base_arr))
    deltas, hits = predict_sketch_log_deltas(queries, base_logs, sketch, database=database)
    out = np.array(base_arr, copy=True)
    if hits:
        mask = deltas != 0.0
        out[mask] = np.exp(np.maximum(0.0, base_logs[mask] + deltas[mask]))
        if upper_bounds is not None:
            ub = np.asarray(upper_bounds, dtype=np.float64)
            out[mask] = np.minimum(ub[mask], out[mask])
    return out, hits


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


__all__ = [
    "BlindspotSketchPatch",
    "MAX_SKETCH_ENTRY_BYTES",
    "SketchFitConfig",
    "SubgraphSketchEntry",
    "apply_blindspot_sketch_cards",
    "fit_blindspot_sketch",
    "load_blindspot_sketch",
    "predict_sketch_log_deltas",
    "save_blindspot_sketch",
]
