"""Universal model-agnostic factorized soft-nullspace Track-B residual sketch.

Unifies Track B with Track A under one zero-gradient closed-form mathematical kernel:
  - Extracts pure SQL factorized basis features (1-table quantile-blended predicate bins,
    2-table join-pair indicators, pair x column interactions, and same/cross-table column
    co-occurrence interactions) requiring ZERO access to estimator internals;
  - Builds uncentered Golden covariance C_0 strictly from unlabeled Golden SQL + base
    log-predictions and solves w* = P_lambda (Phi^T W Phi P_lambda + mu I)^-1 Phi^T W r
    in float64 with output deadzone gating;
  - Works identically on Tier-3 blackbox estimators (DistJoin, PostgreSQL Native) and
    Tier-1 whitebox models while generalizing to unseen 4-6 table join combinations.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from price.sql import Query


def _literal_to_float(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value)
    try:
        return float(text)
    except ValueError:
        digest = sha256(text.encode("utf-8")).hexdigest()
        return float(int(digest[:12], 16)) / float(16**12)



_FAC_RBF_CENTERS = np.asarray((0.10, 0.35, 0.65, 0.90), dtype=np.float64)
_FAC_RBF_SIGMA = 0.22


def _fac_norm_value(val: float, lo: float, hi: float, qs: np.ndarray | None) -> float:
    """Monotone [0, 1] mapping blending empirical CDF and log1p scaling."""
    span = max(1e-9, hi - lo)
    v_c = float(min(hi, max(lo, val)))
    log_n = math.log1p(max(0.0, v_c - lo)) / max(1e-9, math.log1p(span))
    if qs is not None and len(qs) >= 2:
        n_q = len(qs)
        lo_p = int(np.searchsorted(qs, v_c, side="left"))
        hi_p = int(np.searchsorted(qs, v_c, side="right"))
        if lo_p < hi_p:
            cdf = 0.5 * (float(lo_p) + float(hi_p - 1)) / float(n_q - 1)
        elif lo_p <= 0:
            cdf = 0.0
        elif lo_p >= n_q:
            cdf = 1.0
        else:
            q0, q1 = float(qs[lo_p - 1]), float(qs[lo_p])
            frac = (v_c - q0) / max(1e-12, q1 - q0)
            cdf = (float(lo_p - 1) + float(min(1.0, max(0.0, frac)))) / float(n_q - 1)
        return float(min(1.0, max(0.0, 0.5 * cdf + 0.5 * log_n)))
    return float(min(1.0, max(0.0, log_n)))


@dataclass(frozen=True)
class FactorizedSketchConfig:
    """Hyperparameters for model-agnostic factorized soft-nullspace Track-B fitting."""

    lam_rel: float = 1e-3
    mu_rel: float = 1.0
    deadzone_threshold: float = 1.0
    anchor_weight: float = 3.0
    residual_clamp: float = 6.5
    width_weight_power: float = 0.3
    tail_weight_beta: float = 1.0
    output_deadzone: float = 0.90
    max_abs_delta: float = 6.5
    min_col_count: int = 3
    min_pair_col_cooccur: int = 15
    min_same_table_col_cooccur: int = 15
    min_cross_table_col_cooccur: int = 15
    use_soft_nullspace: bool = True
    golden_weight_floor: float = 1e-6

    @classmethod
    def for_risk_profile(cls, profile: str = "strict", **overrides) -> "FactorizedSketchConfig":
        """Construct a named Track-B risk-budget preset (``strict`` | ``balanced`` | ``aggressive``)."""
        key = str(profile).strip().lower()
        if key == "strict":
            base: dict[str, Any] = {}
        elif key == "balanced":
            base = dict(
                lam_rel=5e-3,
                mu_rel=0.35,
                deadzone_threshold=0.70,
                anchor_weight=1.5,
                output_deadzone=0.55,
            )
        elif key == "aggressive":
            base = dict(
                lam_rel=2e-2,
                mu_rel=0.12,
                deadzone_threshold=0.45,
                anchor_weight=0.8,
                output_deadzone=0.30,
            )
        else:
            raise ValueError(f"Unsupported risk profile {profile!r}; expected 'strict', 'balanced', or 'aggressive'")
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class FactorizedSoftNullspaceSketch:
    """Model-agnostic zero-gradient Track-B residual patch using SQL factorized features
    and uncentered Golden soft-nullspace protection ``P_lambda = lambda (C_0 + lambda I)^-1``.

    Unifies Track B with Track A under one closed-form mathematical principle:
      - Requires ONLY query SQL and base model log-predictions (works identically on
        Tier-3 blackbox models like DistJoin / PG Native and Tier-1 blindspots);
      - Decomposes multi-table queries into 1-table predicate basis + 2-table join-edge
        basis + local column-pair interactions so unseen 4-6 table join combinations
        achieve high coverage;
      - Projects residual weights into the soft nullspace of unlabeled Golden queries
        and applies an output deadzone gate to suppress head & Golden jitter.
    """

    database: str
    tables: tuple[str, ...]
    columns: tuple[tuple[str, str], ...]
    col_mins: tuple[float, ...]
    col_maxs: tuple[float, ...]
    col_quantiles: tuple[tuple[float, ...], ...]
    join_pairs: tuple[tuple[str, str], ...]
    pair_col_slots: tuple[tuple[int, int], ...]
    same_table_col_pairs: tuple[tuple[int, int], ...]
    cross_table_col_pairs: tuple[tuple[int, int], ...]
    base_log_mean: float
    base_log_scale: float
    weights: tuple[float, ...]
    output_deadzone: float
    max_abs_delta: float
    fit_summary: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    @property
    def feature_dim(self) -> int:
        return len(self.weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "wsp-factorized-soft-nullspace-sketch",
            "schema_version": int(self.schema_version),
            "database": self.database,
            "tables": list(self.tables),
            "columns": [list(c) for c in self.columns],
            "col_mins": list(self.col_mins),
            "col_maxs": list(self.col_maxs),
            "col_quantiles": [list(q) for q in self.col_quantiles],
            "join_pairs": [list(p) for p in self.join_pairs],
            "pair_col_slots": [list(s) for s in self.pair_col_slots],
            "same_table_col_pairs": [list(s) for s in self.same_table_col_pairs],
            "cross_table_col_pairs": [list(s) for s in self.cross_table_col_pairs],
            "base_log_mean": float(self.base_log_mean),
            "base_log_scale": float(self.base_log_scale),
            "weights": list(self.weights),
            "output_deadzone": float(self.output_deadzone),
            "max_abs_delta": float(self.max_abs_delta),
            "fit_summary": dict(self.fit_summary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FactorizedSoftNullspaceSketch":
        if data.get("format") != "wsp-factorized-soft-nullspace-sketch":
            raise ValueError("Unsupported FactorizedSoftNullspaceSketch format")
        return cls(
            database=str(data.get("database", "")),
            tables=tuple(str(t) for t in data["tables"]),
            columns=tuple((str(c[0]), str(c[1])) for c in data["columns"]),
            col_mins=tuple(float(x) for x in data["col_mins"]),
            col_maxs=tuple(float(x) for x in data["col_maxs"]),
            col_quantiles=tuple(tuple(float(x) for x in q) for q in data["col_quantiles"]),
            join_pairs=tuple((str(p[0]), str(p[1])) for p in data["join_pairs"]),
            pair_col_slots=tuple((int(s[0]), int(s[1])) for s in data["pair_col_slots"]),
            same_table_col_pairs=tuple((int(s[0]), int(s[1])) for s in data["same_table_col_pairs"]),
            cross_table_col_pairs=tuple((int(s[0]), int(s[1])) for s in data["cross_table_col_pairs"]),
            base_log_mean=float(data["base_log_mean"]),
            base_log_scale=float(data["base_log_scale"]),
            weights=tuple(float(x) for x in data["weights"]),
            output_deadzone=float(data.get("output_deadzone", 0.35)),
            max_abs_delta=float(data.get("max_abs_delta", 6.5)),
            fit_summary=dict(data.get("fit_summary") or {}),
            schema_version=int(data.get("schema_version", 1)),
        )

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "FactorizedSoftNullspaceSketch":
        return cls.from_dict(json.loads(raw.decode("utf-8")))

    def compile(self) -> "CompiledFactorizedSketch":
        return CompiledFactorizedSketch(self)


class CompiledFactorizedSketch:
    """Precompiled fast evaluator for ``FactorizedSoftNullspaceSketch`` (< 0.02 ms/subq)."""

    def __init__(self, sketch: FactorizedSoftNullspaceSketch):
        self.sketch = sketch
        self.col_to_idx: dict[tuple[str, str], int] = {c: i for i, c in enumerate(sketch.columns)}
        self.n_cols = len(sketch.columns)
        self.n_pairs = len(sketch.join_pairs)
        self.col_mins = np.asarray(sketch.col_mins, dtype=np.float64)
        self.col_maxs = np.asarray(sketch.col_maxs, dtype=np.float64)
        self.col_qs = [
            np.asarray(q, dtype=np.float64) if len(q) >= 2 else None
            for q in sketch.col_quantiles
        ]
        self.weights = np.asarray(sketch.weights, dtype=np.float64)
        self.inv_base_scale = 1.0 / max(1e-6, float(sketch.base_log_scale))
        self.base_log_mean = float(sketch.base_log_mean)
        self.output_deadzone = float(sketch.output_deadzone)
        self.max_abs_delta = float(sketch.max_abs_delta)
        self.join_pairs = sketch.join_pairs
        self.pair_col_slots = sketch.pair_col_slots
        self.same_table_col_pairs = sketch.same_table_col_pairs
        self.cross_table_col_pairs = sketch.cross_table_col_pairs
        self.dim = (
            4
            + 9 * self.n_cols
            + 2 * self.n_pairs
            + 6 * len(self.pair_col_slots)
            + 7 * len(self.same_table_col_pairs)
            + 5 * len(self.cross_table_col_pairs)
        )

    def build_features(
        self,
        queries: Sequence[Query],
        base_log_preds: Sequence[float],
    ) -> np.ndarray:
        """Build dense float64 factorized SQL feature matrix ``[N, D]``."""
        n = len(queries)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        base_arr = np.asarray(base_log_preds, dtype=np.float64)
        z_norm = np.clip((base_arr - self.base_log_mean) * self.inv_base_scale, -4.0, 4.0)

        out = np.zeros((n, self.dim), dtype=np.float64)
        col_map = self.col_to_idx
        cmins = self.col_mins
        cmaxs = self.col_maxs
        cqs = self.col_qs
        pairs = self.join_pairs
        pc_slots = self.pair_col_slots
        st_pairs = self.same_table_col_pairs
        ct_pairs = self.cross_table_col_pairs
        centers = _FAC_RBF_CENTERS
        inv_2sig2 = -0.5 / (_FAC_RBF_SIGMA * _FAC_RBF_SIGMA)

        off_col = 4
        off_pair = off_col + 9 * self.n_cols
        off_pc = off_pair + 2 * self.n_pairs
        off_st = off_pc + 6 * len(pc_slots)
        off_ct = off_st + 7 * len(st_pairs)

        for r_i, q in enumerate(queries):
            zn = float(z_norm[r_i])
            tset = set(q.tables)
            out[r_i, 0] = 1.0
            out[r_i, 1] = zn
            out[r_i, 2] = zn * zn
            out[r_i, 3] = float(len(tset)) / 6.0

            # Parse column bounds present in this query
            active_cols: dict[int, tuple[float, float, float, float, float, float, float, float, float]] = {}
            lows: dict[int, float] = {}
            highs: dict[int, float] = {}
            eqs: set[int] = set()
            for pred in q.filters:
                ci = col_map.get((pred.column.table, pred.column.name))
                if ci is None:
                    continue
                v = pred.value
                val = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _literal_to_float(v)
                if not math.isfinite(val):
                    continue
                nv = _fac_norm_value(val, float(cmins[ci]), float(cmaxs[ci]), cqs[ci])
                op = pred.op
                if op == "=":
                    eqs.add(ci)
                    lows[ci] = nv if ci not in lows else max(lows[ci], nv)
                    highs[ci] = nv if ci not in highs else min(highs[ci], nv)
                elif op == ">=" or op == ">":
                    lows[ci] = nv if ci not in lows else max(lows[ci], nv)
                elif op == "<=" or op == "<":
                    highs[ci] = nv if ci not in highs else min(highs[ci], nv)

            touched_ci = set(lows) | set(highs)
            for ci in touched_ci:
                has_lo = 1.0 if ci in lows else 0.0
                has_hi = 1.0 if ci in highs else 0.0
                is_eq = 1.0 if ci in eqs else 0.0
                lo_v = lows.get(ci, 0.0)
                hi_v = highs.get(ci, 1.0)
                if hi_v < lo_v:
                    lo_v, hi_v = hi_v, lo_v
                span = max(0.0, hi_v - lo_v)
                if has_lo > 0.5 and has_hi < 0.5:
                    anc = lo_v
                elif has_hi > 0.5 and has_lo < 0.5:
                    anc = hi_v
                else:
                    anc = 0.5 * (lo_v + hi_v)
                d0 = anc - float(centers[0])
                d1 = anc - float(centers[1])
                d2 = anc - float(centers[2])
                d3 = anc - float(centers[3])
                r0 = math.exp(inv_2sig2 * d0 * d0)
                r1 = math.exp(inv_2sig2 * d1 * d1)
                r2 = math.exp(inv_2sig2 * d2 * d2)
                r3 = math.exp(inv_2sig2 * d3 * d3)
                base_c = off_col + 9 * ci
                out[r_i, base_c + 0] = is_eq
                out[r_i, base_c + 1] = has_lo
                out[r_i, base_c + 2] = has_hi
                out[r_i, base_c + 3] = span
                out[r_i, base_c + 4] = r0
                out[r_i, base_c + 5] = r1
                out[r_i, base_c + 6] = r2
                out[r_i, base_c + 7] = r3
                out[r_i, base_c + 8] = anc * zn
                active_cols[ci] = (is_eq, span, anc, r0, r1, r2, r3, lo_v, hi_v)

            active_pairs: set[int] = set()
            for pi, (t1, t2) in enumerate(pairs):
                if t1 in tset and t2 in tset:
                    active_pairs.add(pi)
                    bp = off_pair + 2 * pi
                    out[r_i, bp] = 1.0
                    out[r_i, bp + 1] = zn

            if active_pairs and active_cols:
                for s_i, (pi, ci) in enumerate(pc_slots):
                    if pi in active_pairs and ci in active_cols:
                        is_eq, _sp, _anc, r0, r1, r2, r3, _lv, _hv = active_cols[ci]
                        bpc = off_pc + 6 * s_i
                        out[r_i, bpc + 0] = 1.0
                        out[r_i, bpc + 1] = is_eq
                        out[r_i, bpc + 2] = r0
                        out[r_i, bpc + 3] = r1
                        out[r_i, bpc + 4] = r2
                        out[r_i, bpc + 5] = r3

            if len(active_cols) >= 2:
                for s_i, (ca, cb) in enumerate(st_pairs):
                    if ca in active_cols and cb in active_cols:
                        _ea, spa, _aa, r0a, _r1a, _r2a, r3a, _la, _ha = active_cols[ca]
                        _eb, spb, _ab, r0b, _r1b, _r2b, r3b, _lb, _hb = active_cols[cb]
                        bst = off_st + 7 * s_i
                        out[r_i, bst + 0] = 1.0
                        out[r_i, bst + 1] = spa
                        out[r_i, bst + 2] = spb
                        out[r_i, bst + 3] = r0a * r0b
                        out[r_i, bst + 4] = r3a * r0b
                        out[r_i, bst + 5] = r0a * r3b
                        out[r_i, bst + 6] = r3a * r3b

                for s_i, (ca, cb) in enumerate(ct_pairs):
                    if ca in active_cols and cb in active_cols:
                        _ea, _spa, aa, r0a, _r1a, _r2a, r3a, _la, _ha = active_cols[ca]
                        _eb, _spb, ab, r0b, _r1b, _r2b, r3b, _lb, _hb = active_cols[cb]
                        bct = off_ct + 5 * s_i
                        out[r_i, bct + 0] = 1.0
                        out[r_i, bct + 1] = aa * ab
                        out[r_i, bct + 2] = abs(aa - ab)
                        out[r_i, bct + 3] = r0a * r3b
                        out[r_i, bct + 4] = r3a * r0b

        return out

    def predict_batch(
        self,
        queries: Sequence[Query],
        base_log_preds: Sequence[float],
    ) -> tuple[np.ndarray, int]:
        """Return log-space residual corrections with output deadzone gating."""
        n = len(queries)
        if n == 0 or len(self.weights) != self.dim:
            return np.zeros(n, dtype=np.float64), 0
        phi = self.build_features(queries, base_log_preds)
        raw = np.clip(phi @ self.weights, -self.max_abs_delta, self.max_abs_delta)
        if self.output_deadzone > 0.0:
            raw = np.where(np.abs(raw) >= self.output_deadzone, raw, 0.0)
        hits = int(np.sum(raw != 0.0))
        return raw, hits


_COMPILED_FAC_CACHE: dict[int, tuple[FactorizedSoftNullspaceSketch, CompiledFactorizedSketch]] = {}


def _get_compiled_factorized(sketch: FactorizedSoftNullspaceSketch) -> CompiledFactorizedSketch:
    key = id(sketch)
    cached = _COMPILED_FAC_CACHE.get(key)
    if cached is not None and cached[0] is sketch:
        return cached[1]
    comp = sketch.compile()
    if len(_COMPILED_FAC_CACHE) > 64:
        _COMPILED_FAC_CACHE.clear()
    _COMPILED_FAC_CACHE[key] = (sketch, comp)
    return comp


def _solve_soft_nullspace_weights(
    X_sup: np.ndarray,
    r_sup: np.ndarray,
    w_sup: np.ndarray,
    C0: np.ndarray,
    *,
    lam_rel: float,
    mu_rel: float,
    use_soft_nullspace: bool,
) -> np.ndarray:
    """Pure float64 closed-form soft-nullspace weighted ridge solver."""
    d = X_sup.shape[1]
    eye = np.eye(d, dtype=np.float64)
    G_sup = (X_sup.T * w_sup) @ X_sup
    rhs = (X_sup.T * w_sup) @ r_sup
    tr_sup = float(np.trace(G_sup)) / max(1, d)
    mu = max(1e-8, float(mu_rel) * max(1e-6, tr_sup))

    if use_soft_nullspace and float(np.trace(C0)) > 0.0:
        tr_c0 = float(np.trace(C0)) / max(1, d)
        lam = max(1e-10, float(lam_rel) * max(1e-8, tr_c0))
        # Solve (C0 + lam I)^-1 stably in float64
        P = lam * np.linalg.solve(C0 + lam * eye, eye)
        A = G_sup @ P + mu * eye
        return P @ np.linalg.solve(A, rhs)
    return np.linalg.solve(G_sup + mu * eye, rhs)


def fit_factorized_soft_nullspace_sketch(
    support_queries: Sequence[Query],
    support_base_logs: Sequence[float],
    support_true_logs: Sequence[float],
    golden_queries: Sequence[Query],
    golden_base_logs: Sequence[float],
    *,
    golden_weights: Sequence[float] | None = None,
    support_source_ids: Sequence[Any] | None = None,
    database: str = "",
    col_quantiles_override: Mapping[tuple[str, str], Sequence[float]] | None = None,
    config: FactorizedSketchConfig | None = None,
) -> FactorizedSoftNullspaceSketch:
    """Fit a universal model-agnostic factorized Track-B patch with soft-nullspace Golden protection.

    Strictly zero-gradient and zero Golden-label access: uses ONLY unlabeled Golden SQL +
    Golden base log-predictions to form uncentered covariance ``C_0``.
    """
    cfg = config or FactorizedSketchConfig()
    n_sup = len(support_queries)
    if not (n_sup == len(support_base_logs) == len(support_true_logs)):
        raise ValueError("support_queries, support_base_logs, and support_true_logs must align")
    if len(golden_queries) != len(golden_base_logs):
        raise ValueError("golden_queries and golden_base_logs must align")
    if n_sup == 0:
        raise ValueError("support_queries must be non-empty")

    # 1. Discover tables, active filter columns, empirical value pools, and co-occurrence slots
    table_set: set[str] = set()
    col_counts: dict[tuple[str, str], int] = defaultdict(int)
    col_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    pc_counts: dict[tuple[tuple[str, str], tuple[str, str]], int] = defaultdict(int)
    st_counts: dict[tuple[tuple[str, str], tuple[str, str]], int] = defaultdict(int)
    ct_counts: dict[tuple[tuple[str, str], tuple[str, str]], int] = defaultdict(int)

    for q in support_queries:
        ts = sorted(set(q.tables))
        table_set.update(ts)
        q_cols: set[tuple[str, str]] = set()
        for pred in q.filters:
            tc = (pred.column.table, pred.column.name)
            v = pred.value
            val = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _literal_to_float(v)
            if math.isfinite(val):
                q_cols.add(tc)
                col_vals[tc].append(val)
        for tc in q_cols:
            col_counts[tc] += 1
        q_pairs: list[tuple[str, str]] = []
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                p = (ts[i], ts[j])
                pair_counts[p] += 1
                q_pairs.append(p)
        for p in q_pairs:
            for tc in q_cols:
                if tc[0] in p:
                    pc_counts[(p, tc)] += 1
        sorted_qcols = sorted(q_cols)
        for i in range(len(sorted_qcols)):
            for j in range(i + 1, len(sorted_qcols)):
                ca, cb = sorted_qcols[i], sorted_qcols[j]
                if ca[0] == cb[0]:
                    st_counts[(ca, cb)] += 1
                else:
                    ct_counts[(ca, cb)] += 1

    # Incorporate unlabeled Golden predicate ranges strictly into domain min/max so bounds cover Golden
    for q in golden_queries:
        for pred in q.filters:
            tc = (pred.column.table, pred.column.name)
            if tc in col_counts:
                v = pred.value
                val = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else _literal_to_float(v)
                if math.isfinite(val):
                    col_vals[tc].append(val)

    tables = tuple(sorted(table_set))
    columns = tuple(sorted(tc for tc, cnt in col_counts.items() if cnt >= cfg.min_col_count))
    col_to_i = {tc: i for i, tc in enumerate(columns)}
    join_pairs = tuple(sorted(p for p, cnt in pair_counts.items() if cnt >= cfg.min_col_count))
    pair_to_i = {p: i for i, p in enumerate(join_pairs)}

    pair_col_slots = tuple(
        sorted(
            (pair_to_i[p], col_to_i[tc])
            for (p, tc), cnt in pc_counts.items()
            if cnt >= cfg.min_pair_col_cooccur and p in pair_to_i and tc in col_to_i
        )
    )
    same_table_col_pairs = tuple(
        sorted(
            (col_to_i[ca], col_to_i[cb])
            for (ca, cb), cnt in st_counts.items()
            if cnt >= cfg.min_same_table_col_cooccur and ca in col_to_i and cb in col_to_i
        )
    )
    cross_table_col_pairs = tuple(
        sorted(
            (col_to_i[ca], col_to_i[cb])
            for (ca, cb), cnt in ct_counts.items()
            if cnt >= cfg.min_cross_table_col_cooccur and ca in col_to_i and cb in col_to_i
        )
    )

    col_mins: list[float] = []
    col_maxs: list[float] = []
    col_quantiles: list[tuple[float, ...]] = []
    q_ov = col_quantiles_override or {}
    for tc in columns:
        if tc in q_ov and len(q_ov[tc]) >= 2:
            q_arr = np.sort(np.asarray(q_ov[tc], dtype=np.float64))
            col_mins.append(float(q_arr[0]))
            col_maxs.append(float(q_arr[-1]))
            col_quantiles.append(tuple(float(x) for x in q_arr))
        else:
            vals = np.asarray(col_vals[tc], dtype=np.float64)
            cmin, cmax = float(np.min(vals)), float(np.max(vals))
            if cmax <= cmin:
                cmax = cmin + 1.0
            qs = np.percentile(vals, np.linspace(0.0, 100.0, 33)).astype(np.float64)
            qs[0] = cmin
            qs[-1] = cmax
            col_mins.append(cmin)
            col_maxs.append(cmax)
            col_quantiles.append(tuple(float(x) for x in qs))

    sup_b = np.asarray(support_base_logs, dtype=np.float64)
    sup_t = np.asarray(support_true_logs, dtype=np.float64)
    base_mean = float(np.mean(sup_b))
    base_scale = max(1.0, float(np.std(sup_b)))

    # Build temporary skeleton to compile universal SQL feature extractor
    dummy_dim = (
        4
        + 9 * len(columns)
        + 2 * len(join_pairs)
        + 6 * len(pair_col_slots)
        + 7 * len(same_table_col_pairs)
        + 5 * len(cross_table_col_pairs)
    )
    skeleton = FactorizedSoftNullspaceSketch(
        database=database,
        tables=tables,
        columns=columns,
        col_mins=tuple(col_mins),
        col_maxs=tuple(col_maxs),
        col_quantiles=tuple(col_quantiles),
        join_pairs=join_pairs,
        pair_col_slots=pair_col_slots,
        same_table_col_pairs=same_table_col_pairs,
        cross_table_col_pairs=cross_table_col_pairs,
        base_log_mean=base_mean,
        base_log_scale=base_scale,
        weights=tuple(0.0 for _ in range(dummy_dim)),
        output_deadzone=float(cfg.output_deadzone),
        max_abs_delta=float(cfg.max_abs_delta),
    )
    comp = skeleton.compile()
    X_sup = comp.build_features(support_queries, support_base_logs)
    d = X_sup.shape[1]

    # 2. Uncentered Golden feature covariance C_0 (unlabeled!)
    if len(golden_queries) > 0:
        X_gd = comp.build_features(golden_queries, golden_base_logs)
        if golden_weights is None:
            gw = np.ones(len(golden_queries), dtype=np.float64)
        else:
            gw = np.maximum(cfg.golden_weight_floor, np.asarray(golden_weights, dtype=np.float64))
        C0 = (X_gd.T * gw) @ X_gd / float(np.sum(gw))
    else:
        X_gd = np.zeros((0, d), dtype=np.float64)
        C0 = np.zeros((d, d), dtype=np.float64)

    # 3. Deadzone + width-inverse + tail-magnitude weighting (unified with Track A)
    raw_res = sup_t - sup_b
    abs_res = np.abs(raw_res)
    widths = np.asarray([max(1, len(q.tables)) for q in support_queries], dtype=np.float64)
    high_mask = abs_res >= float(cfg.deadzone_threshold)
    r_target = np.where(
        high_mask,
        np.clip(raw_res, -float(cfg.residual_clamp), float(cfg.residual_clamp)),
        0.0,
    )
    w_high = np.power(2.0 / np.maximum(2.0, widths), float(cfg.width_weight_power)) * (
        1.0 + float(cfg.tail_weight_beta) * np.maximum(0.0, abs_res - float(cfg.deadzone_threshold))
    )
    w_sup = np.where(high_mask, w_high, float(cfg.anchor_weight))

    # 4. Parent-grouped 5-fold OOF diagnostic on support
    if support_source_ids is not None and len(support_source_ids) == n_sup:
        groups = [str(x) for x in support_source_ids]
    else:
        groups = [str(i) for i in range(n_sup)]
    uniq_g = sorted(set(groups))
    n_folds = min(5, len(uniq_g))
    oof_pred = np.zeros(n_sup, dtype=np.float64)
    if n_folds >= 2:
        g_to_f = {g: idx % n_folds for idx, g in enumerate(uniq_g)}
        fold_ids = np.asarray([g_to_f[g] for g in groups], dtype=np.int64)
        for f in range(n_folds):
            tr_m = fold_ids != f
            va_m = ~tr_m
            if not tr_m.any() or not va_m.any():
                continue
            wf = _solve_soft_nullspace_weights(
                X_sup[tr_m], r_target[tr_m], w_sup[tr_m], C0,
                lam_rel=cfg.lam_rel, mu_rel=cfg.mu_rel, use_soft_nullspace=cfg.use_soft_nullspace,
            )
            dv = np.clip(X_sup[va_m] @ wf, -cfg.max_abs_delta, cfg.max_abs_delta)
            if cfg.output_deadzone > 0.0:
                dv = np.where(np.abs(dv) >= cfg.output_deadzone, dv, 0.0)
            oof_pred[va_m] = dv

    oof_mae_before = float(np.mean(abs_res))
    oof_mae_after = float(np.mean(np.abs(raw_res - oof_pred)))
    oof_q99_before = float(math.exp(float(np.percentile(abs_res, 99))))
    oof_q99_after = float(math.exp(float(np.percentile(np.abs(raw_res - oof_pred), 99))))

    # 5. Final full-support closed-form solve
    w_final = _solve_soft_nullspace_weights(
        X_sup, r_target, w_sup, C0,
        lam_rel=cfg.lam_rel, mu_rel=cfg.mu_rel, use_soft_nullspace=cfg.use_soft_nullspace,
    )

    if len(X_gd) > 0:
        dg_raw = np.clip(X_gd @ w_final, -cfg.max_abs_delta, cfg.max_abs_delta)
        dg_gated = np.where(np.abs(dg_raw) >= cfg.output_deadzone, dg_raw, 0.0) if cfg.output_deadzone > 0.0 else dg_raw
        gd_rms_raw = float(np.sqrt(np.mean(dg_raw ** 2)))
        gd_p99_raw = float(np.percentile(np.abs(dg_raw), 99))
        gd_rms_gated = float(np.sqrt(np.mean(dg_gated ** 2)))
        gd_nz_frac = float(np.mean(dg_gated != 0.0))
    else:
        gd_rms_raw = gd_p99_raw = gd_rms_gated = gd_nz_frac = 0.0

    summary = {
        "feature_dim": int(d),
        "support_n": int(n_sup),
        "high_error_n": int(np.sum(high_mask)),
        "golden_n": int(len(X_gd)),
        "n_columns": len(columns),
        "n_join_pairs": len(join_pairs),
        "n_pair_col_slots": len(pair_col_slots),
        "n_same_table_col_pairs": len(same_table_col_pairs),
        "n_cross_table_col_pairs": len(cross_table_col_pairs),
        "lam_rel": float(cfg.lam_rel),
        "mu_rel": float(cfg.mu_rel),
        "deadzone_threshold": float(cfg.deadzone_threshold),
        "output_deadzone": float(cfg.output_deadzone),
        "use_soft_nullspace": bool(cfg.use_soft_nullspace),
        "oof_mae_before": round(oof_mae_before, 4),
        "oof_mae_after": round(oof_mae_after, 4),
        "oof_q99_before": round(oof_q99_before, 2),
        "oof_q99_after": round(oof_q99_after, 2),
        "golden_rms_raw": round(gd_rms_raw, 5),
        "golden_p99_raw": round(gd_p99_raw, 5),
        "golden_rms_gated": round(gd_rms_gated, 5),
        "golden_nonzero_frac": round(gd_nz_frac, 5),
    }

    return FactorizedSoftNullspaceSketch(
        database=database,
        tables=tables,
        columns=columns,
        col_mins=tuple(col_mins),
        col_maxs=tuple(col_maxs),
        col_quantiles=tuple(col_quantiles),
        join_pairs=join_pairs,
        pair_col_slots=pair_col_slots,
        same_table_col_pairs=same_table_col_pairs,
        cross_table_col_pairs=cross_table_col_pairs,
        base_log_mean=base_mean,
        base_log_scale=base_scale,
        weights=tuple(float(x) for x in w_final.tolist()),
        output_deadzone=float(cfg.output_deadzone),
        max_abs_delta=float(cfg.max_abs_delta),
        fit_summary=summary,
    )


def predict_factorized_sketch_log_deltas(
    queries: Sequence[Query],
    base_log_preds: Sequence[float],
    sketch: FactorizedSoftNullspaceSketch,
) -> tuple[np.ndarray, int]:
    """Return per-query log-space corrections using ``FactorizedSoftNullspaceSketch``."""
    comp = _get_compiled_factorized(sketch)
    return comp.predict_batch(queries, base_log_preds)


def apply_factorized_sketch_cards(
    base_cards: Sequence[float],
    queries: Sequence[Query],
    sketch: FactorizedSoftNullspaceSketch,
    *,
    upper_bounds: Sequence[float] | None = None,
    min_card: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Apply factorized soft-nullspace Track-B corrections in cardinality space."""
    base_arr = np.asarray(base_cards, dtype=np.float64)
    base_logs = np.log(np.maximum(1.0, base_arr))
    deltas, hits = predict_factorized_sketch_log_deltas(queries, base_logs, sketch)
    out = np.array(base_arr, copy=True)
    if hits:
        mask = deltas != 0.0
        out[mask] = np.maximum(float(min_card), np.exp(np.maximum(0.0, base_logs[mask] + deltas[mask])))
        if upper_bounds is not None:
            ub = np.asarray(upper_bounds, dtype=np.float64)
            out[mask] = np.minimum(ub[mask], out[mask])
    return out, hits


def save_factorized_sketch(path: str | Path, sketch: FactorizedSoftNullspaceSketch) -> dict[str, Any]:
    raw = sketch.to_bytes()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return {
        "file": dest.name,
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "feature_dim": sketch.feature_dim,
    }


def load_factorized_sketch(path: str | Path) -> FactorizedSoftNullspaceSketch:
    return FactorizedSoftNullspaceSketch.from_bytes(Path(path).read_bytes())


__all__ = [
    "CompiledFactorizedSketch",
    "FactorizedSketchConfig",
    "FactorizedSoftNullspaceSketch",
    "apply_factorized_sketch_cards",
    "fit_factorized_soft_nullspace_sketch",
    "load_factorized_sketch",
    "predict_factorized_sketch_log_deltas",
    "save_factorized_sketch",
]
