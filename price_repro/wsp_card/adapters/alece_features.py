"""Featurization for PyTorch ALECE (PVLDB 2023) grounded on ``DatabaseStats``.

Decouples database-state featurization (attribute histograms + table scales ->
``db_states`` matrix for the Data-Encoder) from SPJ SQL query featurization
(table mask, canonical join-edge mask, per-attribute normalized predicate bounds
and 1-D histogram selectivities -> ``query_vec`` for the Query-Analyzer).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any

import numpy as np

from price.sql import Query, parse_sql
from price.stats import ColumnStats, DatabaseStats


@dataclass(frozen=True)
class ALECEExample:
    """One encoded SPJ query for ``ALECE`` and ``ALECEAdapter``."""

    query_vec: np.ndarray        # float32 [d_query]
    attr_mask: np.ndarray        # bool    [n_attrs]
    aligned_feat_vec: np.ndarray # float64 [d_query] in [0, 1] for collision diagnosis
    num_tables: int
    num_joins: int
    num_filters: int


def _canonical_join(left_t: str, left_c: str, right_t: str, right_c: str) -> tuple[tuple[str, str], tuple[str, str]]:
    a = (str(left_t), str(left_c))
    b = (str(right_t), str(right_c))
    return (a, b) if a <= b else (b, a)


def _literal_to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        return v if math.isfinite(v) else None
    try:
        v = float(str(value))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _col_bounds_from_stats(col_stats: ColumnStats) -> tuple[float, float, bool]:
    """Return (min_val, max_val, is_categorical) from ``ColumnStats``."""
    if col_stats.edges and len(col_stats.edges) >= 2:
        lo = float(col_stats.edges[0])
        hi = float(col_stats.edges[-1])
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi, False
    if col_stats.summary is not None and col_stats.summary.keys:
        num_keys = [v for v in (_literal_to_float(k) for k in col_stats.summary.keys) if v is not None]
        if num_keys:
            lo, hi = min(num_keys), max(num_keys)
            if hi <= lo:
                hi = lo + 1.0
            return lo, hi, True
    return 0.0, 1.0, True


def _hist_1d_selectivity(
    col_stats: ColumnStats,
    lo: float | None,
    hi: float | None,
    eq_val: Any | None,
) -> float:
    """Lightweight 1-D histogram/MCV selectivity estimate in [0, 1]."""
    if lo is None and hi is None and eq_val is None:
        return 1.0
    total = float(max(1, col_stats.histogram_rows))
    if eq_val is not None and col_stats.summary is not None:
        keys = col_stats.summary.keys
        counts = col_stats.summary.counts
        for k, cnt in zip(keys, counts, strict=False):
            if k == eq_val or str(k) == str(eq_val):
                return float(min(1.0, max(1.0 / total, float(cnt) / total)))
        # Tail mean frequency for rare discrete value
        if counts:
            return float(min(1.0, max(1.0 / total, float(counts[-1]) / total)))
    if col_stats.edges and col_stats.counts and len(col_stats.edges) == len(col_stats.counts) + 1:
        edges = col_stats.edges
        counts = col_stats.counts
        c_lo = float(edges[0]) if lo is None else float(lo)
        c_hi = float(edges[-1]) if hi is None else float(hi)
        if c_hi < c_lo:
            return float(1.0 / total)
        matched = 0.0
        for i, cnt in enumerate(counts):
            b0, b1 = float(edges[i]), float(edges[i + 1])
            if b1 < c_lo or b0 > c_hi:
                continue
            width = b1 - b0
            if width <= 1e-12:
                matched += float(cnt)
            else:
                ov = max(0.0, min(b1, c_hi) - max(b0, c_lo))
                matched += float(cnt) * (ov / width)
        return float(min(1.0, max(1.0 / total, matched / total)))
    return 0.5


class ALECEFeatures:
    """Deterministic Data-State + SPJ Query featurizer for ALECE."""

    def __init__(
        self,
        stats: DatabaseStats,
        *,
        database: str = "tpcds",
        tables: Sequence[str] | None = None,
        attributes: Sequence[tuple[str, str]] | None = None,
        joins: Sequence[tuple[tuple[str, str], tuple[str, str]]] | None = None,
        bins: int | None = None,
        source_sha256: str = "",
    ):
        self.database = str(database)
        self.stats = stats
        self.bins = int(bins if bins is not None else stats.bins)
        self.tables = tuple(sorted(set(tables) if tables is not None else set(stats.sizes.keys())))
        self.table_to_idx = {t: i for i, t in enumerate(self.tables)}

        if attributes is not None:
            attr_list = sorted(set((str(t), str(c)) for t, c in attributes if t in self.table_to_idx))
        else:
            attr_list = sorted(
                (t, c)
                for t in self.tables
                for c in stats.columns.get(t, {}).keys()
            )
        if not attr_list:
            raise ValueError("ALECEFeatures requires at least one table attribute")
        self.attributes = tuple(attr_list)
        self.attr_to_idx = {a: i for i, a in enumerate(self.attributes)}

        if joins is not None:
            join_set = {_canonical_join(a[0], a[1], b[0], b[1]) for a, b in joins}
        else:
            join_set = {
                _canonical_join(c1.table, c1.name, c2.table, c2.name)
                for (c1, c2) in stats.fanouts.keys()
                if c1.table in self.table_to_idx and c2.table in self.table_to_idx
            }
        self.joins = tuple(sorted(join_set))
        self.join_to_idx = {j: i for i, j in enumerate(self.joins)}

        self._max_log_table = max(1.0, max(math.log1p(max(1, int(stats.sizes.get(t, 1)))) for t in self.tables))
        self._attr_bounds: dict[tuple[str, str], tuple[float, float, bool]] = {}
        self.db_states = self._build_db_states(stats)

        self.d_data = int(self.db_states.shape[1])
        self.n_attrs = int(self.db_states.shape[0])
        self.d_query = len(self.tables) + len(self.joins) + 2 + 5 * self.n_attrs
        self.source_sha256 = str(source_sha256)

        fingerprint_payload = {
            "format": "alece-features-v1",
            "database": self.database,
            "bins": self.bins,
            "tables": list(self.tables),
            "attributes": [list(a) for a in self.attributes],
            "joins": [[list(a), list(b)] for a, b in self.joins],
            "d_data": self.d_data,
            "d_query": self.d_query,
        }
        self.encoding_id = sha256(
            json.dumps(fingerprint_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    @classmethod
    def from_sql_corpus(
        cls,
        stats: DatabaseStats,
        sqls: Iterable[str],
        *,
        database: str = "tpcds",
        source_sha256: str = "",
    ) -> "ALECEFeatures":
        """Build schema-complete ``ALECEFeatures`` covering every table/column/join in ``sqls``."""
        tables: set[str] = set()
        attrs: set[tuple[str, str]] = set()
        joins: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        for sql in sqls:
            q = parse_sql(sql, stats.schema)
            tables.update(q.tables)
            for p in q.filters:
                tables.add(p.column.table)
                attrs.add((p.column.table, p.column.name))
            for j in q.joins:
                tables.add(j.left.table)
                tables.add(j.right.table)
                attrs.add((j.left.table, j.left.name))
                attrs.add((j.right.table, j.right.name))
                joins.add(_canonical_join(j.left.table, j.left.name, j.right.table, j.right.name))
        # Ensure every table has at least one attribute represented in db_states
        for t in sorted(tables):
            if not any(a[0] == t for a in attrs):
                cols = sorted(stats.columns.get(t, {}).keys())
                if cols:
                    attrs.add((t, cols[0]))
        return cls(
            stats,
            database=database,
            tables=sorted(tables),
            attributes=sorted(attrs),
            joins=sorted(joins),
            source_sha256=source_sha256,
        )

    def _build_db_states(self, stats: DatabaseStats) -> np.ndarray:
        """Build database state matrix D [n_attrs, d_data] from ``DatabaseStats``."""
        rows = []
        n_tables = len(self.tables)
        for table, col in self.attributes:
            t_size = max(1, int(stats.sizes.get(table, 1)))
            log_size_norm = math.log1p(t_size) / self._max_log_table
            c_stats = stats.columns.get(table, {}).get(col)
            if c_stats is None:
                c_stats = ColumnStats([], [], t_size, None)
            lo, hi, is_cat = _col_bounds_from_stats(c_stats)
            self._attr_bounds[(table, col)] = (lo, hi, is_cat)

            hist_vec = np.zeros(self.bins, dtype=np.float32)
            if c_stats.counts:
                raw_c = np.asarray(c_stats.counts, dtype=np.float64)
                total = float(max(1.0, raw_c.sum()))
                if len(raw_c) == self.bins:
                    hist_vec[:] = (raw_c / total).astype(np.float32)
                else:
                    # Resample histogram to target bins cleanly
                    src_x = np.linspace(0.0, 1.0, len(raw_c))
                    dst_x = np.linspace(0.0, 1.0, self.bins)
                    interp = np.interp(dst_x, src_x, raw_c)
                    hist_vec[:] = (interp / max(1e-12, interp.sum())).astype(np.float32)
            elif c_stats.summary is not None and c_stats.summary.counts:
                raw_c = np.asarray(c_stats.summary.counts[: self.bins], dtype=np.float64)
                total = float(max(1.0, c_stats.histogram_rows))
                hist_vec[: len(raw_c)] = (raw_c / total).astype(np.float32)
            else:
                hist_vec.fill(1.0 / self.bins)

            cdf = np.cumsum(hist_vec)
            q_idx = np.linspace(0, self.bins - 1, 5).astype(int)
            quantiles = cdf[q_idx]
            non_zero_frac = float(np.mean(hist_vec > 0.0))

            t_onehot = np.zeros(n_tables, dtype=np.float32)
            t_onehot[self.table_to_idx[table]] = 1.0

            row = np.concatenate([
                np.array([log_size_norm, 1.0 if is_cat else 0.0, non_zero_frac], dtype=np.float32),
                hist_vec,
                quantiles.astype(np.float32),
                t_onehot,
            ])
            rows.append(row)
        return np.stack(rows, axis=0).astype(np.float32)

    def encode_query(self, query: Query) -> ALECEExample:
        """Encode a parsed SPJ ``Query`` into an ``ALECEExample``."""
        t_mask = np.zeros(len(self.tables), dtype=np.float32)
        log_size_sum = 0.0
        active_tables = set()
        for t in query.tables:
            idx = self.table_to_idx.get(t)
            if idx is None:
                raise ValueError(f"Unknown table {t!r} outside ALECEFeatures vocabulary")
            t_mask[idx] = 1.0
            active_tables.add(t)
            log_size_sum += math.log1p(max(1, int(self.stats.sizes.get(t, 1))))

        j_mask = np.zeros(len(self.joins), dtype=np.float32)
        for j in query.joins:
            key = _canonical_join(j.left.table, j.left.name, j.right.table, j.right.name)
            j_idx = self.join_to_idx.get(key)
            if j_idx is None:
                raise ValueError(f"Unknown join edge {key!r} outside ALECEFeatures vocabulary")
            j_mask[j_idx] = 1.0

        # Collect per-column bounds & equality literals
        lo_map: dict[tuple[str, str], float] = {}
        hi_map: dict[tuple[str, str], float] = {}
        eq_map: dict[tuple[str, str], Any] = {}
        for pred in query.filters:
            key = (pred.column.table, pred.column.name)
            if key not in self.attr_to_idx:
                raise ValueError(f"Unknown filter column {key!r} outside ALECEFeatures vocabulary")
            op = str(pred.op).strip()
            num = _literal_to_float(pred.value)
            if op == "=":
                eq_map[key] = pred.value
                if num is not None:
                    lo_map[key] = max(lo_map.get(key, -math.inf), num)
                    hi_map[key] = min(hi_map.get(key, math.inf), num)
            elif op in (">", ">=") and num is not None:
                lo_map[key] = max(lo_map.get(key, -math.inf), num)
            elif op in ("<", "<=") and num is not None:
                hi_map[key] = min(hi_map.get(key, math.inf), num)

        attr_feats = np.zeros((self.n_attrs, 5), dtype=np.float32)
        attr_mask = np.zeros(self.n_attrs, dtype=bool)
        for i, (t, c) in enumerate(self.attributes):
            if t in active_tables:
                attr_mask[i] = True
            c_min, c_max, _ = self._attr_bounds[(t, c)]
            span = max(1e-9, c_max - c_min)
            lo = lo_map.get((t, c))
            hi = hi_map.get((t, c))
            eq_val = eq_map.get((t, c))
            has_lo = 1.0 if (lo is not None or eq_val is not None) else 0.0
            has_hi = 1.0 if (hi is not None or eq_val is not None) else 0.0
            n_lo = 0.0 if lo is None else float(np.clip((lo - c_min) / span, 0.0, 1.0))
            n_hi = 1.0 if hi is None else float(np.clip((hi - c_min) / span, 0.0, 1.0))
            if eq_val is not None and lo is None and hi is None:
                # Deterministic hash anchor in [0, 1] for non-numeric equality literal
                h = int(sha256(str(eq_val).encode("utf-8")).hexdigest()[:12], 16) / float(16**12)
                n_lo = h
                n_hi = h
            c_stats = self.stats.columns.get(t, {}).get(c)
            sel = _hist_1d_selectivity(c_stats, lo, hi, eq_val) if c_stats is not None else 1.0
            attr_feats[i, 0] = has_lo
            attr_feats[i, 1] = has_hi
            attr_feats[i, 2] = n_lo
            attr_feats[i, 3] = n_hi
            attr_feats[i, 4] = sel if (t in active_tables) else 0.0

        width_norm = float(min(1.0, len(active_tables) / max(1, len(self.tables))))
        size_norm = float(min(1.0, log_size_sum / (self._max_log_table * max(1, len(self.tables)))))
        query_vec = np.concatenate([
            t_mask,
            j_mask,
            np.array([width_norm, size_norm], dtype=np.float32),
            attr_feats.reshape(-1),
        ]).astype(np.float32)

        return ALECEExample(
            query_vec=query_vec,
            attr_mask=attr_mask,
            aligned_feat_vec=np.clip(query_vec.astype(np.float64), 0.0, 1.0),
            num_tables=len(active_tables),
            num_joins=len(query.joins),
            num_filters=len(query.filters),
        )

    def encode(self, sql: str) -> ALECEExample:
        """Parse and encode one SQL statement."""
        return self.encode_query(parse_sql(sql, self.stats.schema))

    def encode_batch(self, sqls: Sequence[str]) -> list[ALECEExample]:
        """Parse and encode a batch of SQL statements."""
        return [self.encode(s) for s in sqls]


__all__ = ["ALECEExample", "ALECEFeatures"]
