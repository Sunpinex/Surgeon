"""QueryFormer (VLDB 2022) physical plan tree, histogram, and sample bitmap featurizer.

Faithfully implements the plan-based Tree Transformer input representation of
Zhao et al., "QueryFormer: A Tree Transformer Model for Query Plan Representation"
(PVLDB 2022):
  1. Physical execution plan tree topology extracted from read-only PostgreSQL
     ``EXPLAIN (FORMAT JSON)`` (strictly without ``ANALYZE`` — zero runtime truth
     exposure), with compact tree pruning when a plan exceeds ``max_nodes``.
  2. Per-node operator features: physical ``Node Type``, ``Join Type`` / join key,
     table identity, and up to 3 normalized filter predicates ``(column, op, value)``.
  3. Dual data-distribution channels at leaf scan nodes:
       - 50-bin column histogram selectivity slices from ``DatabaseStats``;
       - 1,000-row physical table sample bitmaps (bit-packed via ``np.packbits``
         for compact memory footprint) computed from deterministic read-only table
         samples.
  4. Tree-structured Transformer positional & attention biases:
       - ``heights`` (tree depth from leaves, plus dedicated super-token height);
       - ``rel_pos`` (shortest path distance matrix across tree edges);
       - ``attn_bias`` (ancestor/descendant + super-token attention mask blocking
         unrelated cross-branch leakage).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite, log1p
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from price.sql import Predicate, Query, parse_sql
from price.stats import ColumnStats, DatabaseStats

OP_TO_ID: dict[str, int] = {
    "": 0,
    "=": 1,
    ">": 2,
    ">=": 3,
    "<": 4,
    "<=": 5,
    "!=": 6,
    "<>": 6,
}

DEFAULT_NODE_TYPES: tuple[str, ...] = (
    "<PAD>",
    "<SUPER>",
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Heap Scan",
    "Bitmap Index Scan",
    "Hash Join",
    "Merge Join",
    "Nested Loop",
    "Hash",
    "Sort",
    "Aggregate",
    "Gather",
    "Gather Merge",
    "Materialize",
    "Memoize",
    "Limit",
    "Result",
    "Subquery Scan",
    "<OTHER>",
)

DEFAULT_JOIN_TYPES: tuple[str, ...] = (
    "<NONE>",
    "Inner",
    "Left",
    "Right",
    "Full",
    "Semi",
    "Anti",
    "<OTHER>",
)

SCAN_NODE_TYPES = frozenset({
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Heap Scan",
    "Bitmap Index Scan",
    "Subquery Scan",
})

JOIN_NODE_TYPES = frozenset({
    "Hash Join",
    "Merge Join",
    "Nested Loop",
})


@dataclass(frozen=True)
class QueryFormerExample:
    """Self-contained Tree Transformer input tensors for one SQL query plan."""

    node_type_ids: np.ndarray          # (max_nodes,) int16
    join_ids: np.ndarray               # (max_nodes,) int16
    table_ids: np.ndarray              # (max_nodes,) int16
    filter_col_ids: np.ndarray         # (max_nodes, max_filters) int16
    filter_op_ids: np.ndarray          # (max_nodes, max_filters) int16
    filter_vals: np.ndarray            # (max_nodes, max_filters) float32
    hist_vecs: np.ndarray              # (max_nodes, max_filters * hist_bins) float16
    sample_bitmaps_packed: np.ndarray  # (max_nodes, sample_size // 8) uint8
    node_mask: np.ndarray              # (max_nodes,) bool
    heights: np.ndarray                # (max_nodes,) int16
    rel_pos: np.ndarray                # (max_nodes, max_nodes) int16
    attn_bias: np.ndarray              # (max_nodes, max_nodes) float32
    aligned_feat_vec: np.ndarray       # (d_align,) float64
    sql: str = ""
    plan_source: str = "pg_explain"


def strip_explain_plan(plan_node: Mapping[str, Any]) -> dict[str, Any]:
    """Strip runtime/cost-only fields from a PostgreSQL EXPLAIN JSON node.

    Retains strictly structural planning topology (``Node Type``, ``Join Type``,
    ``Relation Name``, ``Alias``, filter/join condition strings, and ``Plans``).
    Never copies any ``Actual*`` execution statistics.
    """
    keep_keys = (
        "Node Type",
        "Join Type",
        "Relation Name",
        "Alias",
        "Hash Cond",
        "Merge Cond",
        "Join Filter",
        "Filter",
        "Index Cond",
        "Recheck Cond",
    )
    out: dict[str, Any] = {}
    for key in keep_keys:
        if key in plan_node and plan_node[key] is not None:
            out[key] = plan_node[key]
    children = plan_node.get("Plans")
    if isinstance(children, list) and children:
        out["Plans"] = [strip_explain_plan(child) for child in children if isinstance(child, Mapping)]
    return out


def build_logical_fallback_plan(query: Query, stats: DatabaseStats) -> dict[str, Any]:
    """Deterministic left-deep logical plan tree used strictly for offline unit tests."""
    ordered_tables = sorted(query.tables, key=lambda t: (int(stats.sizes.get(t, 1000)), t))
    if not ordered_tables:
        return {"Node Type": "Result"}
    leaf_nodes = [
        {"Node Type": "Seq Scan", "Relation Name": t, "Alias": t}
        for t in ordered_tables
    ]
    cur = leaf_nodes[0]
    for nxt in leaf_nodes[1:]:
        cur = {
            "Node Type": "Hash Join",
            "Join Type": "Inner",
            "Plans": [cur, nxt],
        }
    return cur


def _sql_digest(sql: str) -> str:
    return sha256(sql.strip().encode("utf-8")).hexdigest()[:24]


def extract_or_load_pg_plans(
    sqls: Sequence[str],
    cache_path: Path,
    pg_conn: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Fetch read-only PostgreSQL ``EXPLAIN (FORMAT JSON)`` plans with disk caching.

    Strictly executes ``EXPLAIN (FORMAT JSON)`` without ``ANALYZE`` so zero actual
    cardinalities or runtime timings are exposed during planning extraction.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw_cache, dict):
            cached = raw_cache

    unique_sqls = list(dict.fromkeys(sqls))
    missing = [s for s in unique_sqls if _sql_digest(s) not in cached]
    fetched = 0
    explain_ms_total = 0.0
    if missing:
        if pg_conn is None:
            raise ValueError(
                f"{len(missing)} SQL statements missing from plan cache {cache_path} and no PG connection provided"
            )
        cur = pg_conn.cursor()
        try:
            for sql in missing:
                t0 = perf_counter()
                cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
                payload = cur.fetchone()[0]
                explain_ms_total += (perf_counter() - t0) * 1000.0
                root_plan = payload[0]["Plan"] if isinstance(payload, list) else payload["Plan"]
                cached[_sql_digest(sql)] = strip_explain_plan(root_plan)
                fetched += 1
        finally:
            cur.close()
        cache_path.write_text(json.dumps(cached, separators=(",", ":")), encoding="utf-8")

    plans = {s: cached[_sql_digest(s)] for s in unique_sqls}
    meta = {
        "total_unique": float(len(unique_sqls)),
        "fetched_live": float(fetched),
        "cache_hits": float(len(unique_sqls) - fetched),
        "avg_explain_ms": float(explain_ms_total / max(1, fetched)) if fetched > 0 else 0.0,
    }
    return plans, meta


def _parse_numeric_value(val: Any) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return f if isfinite(f) else float("nan")
    try:
        f = float(val)
        return f if isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def extract_or_load_table_samples(
    tables_and_cols: Mapping[str, Sequence[str]],
    cache_dir: Path,
    pg_conn: Any | None = None,
    *,
    sample_size: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract deterministic read-only physical table samples for QueryFormer bitmaps.

    Reads solely from physical database tables (never touches any query workload or
    ground-truth cardinalities). Uses PostgreSQL ``TABLESAMPLE SYSTEM ... REPEATABLE``
    on large tables followed by deterministic fixed-seed subsampling to ``sample_size``.
    """
    if sample_size <= 0 or sample_size % 8 != 0:
        raise ValueError("sample_size must be a positive multiple of 8 for bit-packing")
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "table_samples_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(meta.get("sample_size", 0)) == sample_size
            and int(meta.get("seed", -1)) == seed
            and set(tables_and_cols.keys()) <= set(meta.get("tables", {}).keys())
        ):
            all_cols_ok = all(
                set(cols) <= set(meta["tables"][t]["columns"])
                for t, cols in tables_and_cols.items()
            )
            if all_cols_ok:
                out: dict[str, dict[str, np.ndarray]] = {}
                for t in tables_and_cols:
                    loaded = np.load(cache_dir / f"sample_{t}.npz", allow_pickle=False)
                    out[t] = {k: loaded[k] for k in loaded.files}
                return out

    if pg_conn is None:
        raise ValueError(f"Table sample cache missing in {cache_dir} and no PG connection provided")

    rng = np.random.default_rng(seed)
    meta_tables: dict[str, dict[str, Any]] = {}
    out_samples: dict[str, dict[str, np.ndarray]] = {}
    cur = pg_conn.cursor()
    try:
        for table in sorted(tables_and_cols):
            cols = sorted(set(tables_and_cols[table]))
            if not cols:
                continue
            cur.execute(f'SELECT COUNT(*) FROM "{table}"')
            n_rows = int(cur.fetchone()[0])
            col_sql = ", ".join(f'"{c}"' for c in cols)
            if n_rows <= 0:
                rows = []
            elif n_rows <= 50_000:
                cur.execute(f'SELECT {col_sql} FROM "{table}"')
                rows = cur.fetchall()
            else:
                # Deterministic repeatable block sample sized to pull ~8x sample_size rows
                pct = min(100.0, max(0.25, (sample_size * 12.0 / float(n_rows)) * 100.0))
                cur.execute(f'SELECT {col_sql} FROM "{table}" TABLESAMPLE SYSTEM ({pct:.4f}) REPEATABLE ({seed})')
                rows = cur.fetchall()
                if len(rows) < sample_size:
                    pct2 = min(100.0, max(pct * 5.0, 5.0))
                    cur.execute(f'SELECT {col_sql} FROM "{table}" TABLESAMPLE SYSTEM ({pct2:.4f}) REPEATABLE ({seed})')
                    rows = cur.fetchall()
                if len(rows) < sample_size:
                    cur.execute(f'SELECT {col_sql} FROM "{table}" LIMIT {sample_size * 4}')
                    rows = cur.fetchall()

            if len(rows) == 0:
                chosen_rows = [tuple(None for _ in cols) for _ in range(sample_size)]
            elif len(rows) >= sample_size:
                idx = rng.choice(len(rows), size=sample_size, replace=False)
                idx.sort()
                chosen_rows = [rows[int(i)] for i in idx]
            else:
                idx = rng.choice(len(rows), size=sample_size, replace=True)
                chosen_rows = [rows[int(i)] for i in idx]

            table_arrs: dict[str, np.ndarray] = {}
            for j, cname in enumerate(cols):
                raw_col = [r[j] for r in chosen_rows]
                # Attempt numeric conversion; fallback to string array for categorical/text columns
                num_vals = np.empty(sample_size, dtype=np.float64)
                non_null_count = 0
                numeric_ok = 0
                for i, v in enumerate(raw_col):
                    if v is None:
                        num_vals[i] = np.nan
                    else:
                        non_null_count += 1
                        fv = _parse_numeric_value(v)
                        num_vals[i] = fv
                        if isfinite(fv):
                            numeric_ok += 1
                if non_null_count == 0 or numeric_ok == non_null_count:
                    table_arrs[cname] = num_vals
                else:
                    # Encode string/date columns as trimmed unicode strings for exact equality/range evaluation
                    str_vals = np.array(
                        ["" if v is None else str(v).strip() for v in raw_col],
                        dtype="U64",
                    )
                    table_arrs[cname] = str_vals

            np.savez(cache_dir / f"sample_{table}.npz", **table_arrs)
            out_samples[table] = table_arrs
            meta_tables[table] = {"row_count": n_rows, "columns": cols}
    finally:
        cur.close()

    meta_payload = {
        "schema": 1,
        "sample_size": sample_size,
        "seed": seed,
        "tables": meta_tables,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return out_samples


def _eval_sample_bitmap(
    table_sample: Mapping[str, np.ndarray] | None,
    filters: Sequence[Predicate],
    sample_size: int,
) -> np.ndarray:
    """Evaluate a leaf node's filters against the 1,000-row table sample -> 0/1 uint8 array."""
    if table_sample is None or not filters:
        return np.ones(sample_size, dtype=np.uint8)
    mask = np.ones(sample_size, dtype=bool)
    for flt in filters:
        cname = flt.column.name
        if cname not in table_sample:
            continue
        arr = table_sample[cname]
        if len(arr) != sample_size:
            continue
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
            val = _parse_numeric_value(flt.value)
            if not isfinite(val):
                continue
            valid = np.isfinite(arr)
            if flt.op == "=":
                mask &= valid & (arr == val)
            elif flt.op == ">":
                mask &= valid & (arr > val)
            elif flt.op == ">=":
                mask &= valid & (arr >= val)
            elif flt.op == "<":
                mask &= valid & (arr < val)
            elif flt.op == "<=":
                mask &= valid & (arr <= val)
            elif flt.op in ("!=", "<>"):
                mask &= valid & (arr != val)
        else:
            sval = str(flt.value).strip()
            valid = arr != ""
            if flt.op == "=":
                mask &= valid & (arr == sval)
            elif flt.op in ("!=", "<>"):
                mask &= valid & (arr != sval)
            elif flt.op == ">":
                mask &= valid & (arr > sval)
            elif flt.op == ">=":
                mask &= valid & (arr >= sval)
            elif flt.op == "<":
                mask &= valid & (arr < sval)
            elif flt.op == "<=":
                mask &= valid & (arr <= sval)
    return mask.astype(np.uint8)


def _column_histogram_slice(
    col_stats: ColumnStats | None,
    op: str,
    raw_val: Any,
    hist_bins: int,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Compute a ``hist_bins``-dim normalized histogram activation vector for one filter predicate."""
    vec = np.zeros(hist_bins, dtype=np.float32)
    val = _parse_numeric_value(raw_val)
    if col_stats is not None and len(col_stats.edges) >= 2 and len(col_stats.counts) >= 1:
        edges = np.asarray(col_stats.edges, dtype=np.float64)
        counts = np.asarray(col_stats.counts, dtype=np.float64)
        total = max(1.0, float(np.sum(counts)))
        probs = counts / total
        # Resample source bins into target ``hist_bins`` grid
        n_src = len(probs)
        src_left = edges[:-1]
        src_right = edges[1:]
        if not isfinite(val):
            # Fallback to normalized marginal histogram distribution
            idx_map = np.linspace(0, n_src - 1, hist_bins).astype(np.int64)
            return probs[idx_map].astype(np.float32)

        selected = np.zeros(n_src, dtype=np.float64)
        for i in range(n_src):
            b_lo, b_hi = float(src_left[i]), float(src_right[i])
            width = max(1e-12, b_hi - b_lo)
            if op == "=":
                if b_lo <= val <= b_hi or (i == n_src - 1 and val == b_hi):
                    selected[i] = probs[i]
            elif op in (">", ">="):
                if val <= b_lo:
                    selected[i] = probs[i]
                elif val < b_hi:
                    selected[i] = probs[i] * ((b_hi - val) / width)
            elif op in ("<", "<="):
                if val >= b_hi:
                    selected[i] = probs[i]
                elif val > b_lo:
                    selected[i] = probs[i] * ((val - b_lo) / width)
            elif op in ("!=", "<>"):
                selected[i] = probs[i]

        if n_src == hist_bins:
            return selected.astype(np.float32)
        grid = np.linspace(0.0, float(n_src - 1), hist_bins)
        return np.interp(grid, np.arange(n_src, dtype=np.float64), selected).astype(np.float32)

    if not isfinite(val):
        return vec
    span = max(1e-12, hi - lo)
    pos = int(np.clip(((val - lo) / span) * (hist_bins - 1), 0, hist_bins - 1))
    if op == "=":
        vec[pos] = 1.0
    elif op in (">", ">="):
        vec[pos:] = 1.0 / max(1, hist_bins - pos)
    elif op in ("<", "<="):
        vec[: pos + 1] = 1.0 / max(1, pos + 1)
    elif op in ("!=", "<>"):
        vec[:] = 1.0 / hist_bins
        vec[pos] = 0.0
    return vec


class QueryFormerFeatures:
    """Schema-bound QueryFormer plan tree, histogram, and sample bitmap featurizer."""

    def __init__(
        self,
        stats: DatabaseStats,
        *,
        database: str,
        node_types: Sequence[str] = DEFAULT_NODE_TYPES,
        join_types: Sequence[str] = DEFAULT_JOIN_TYPES,
        tables: Sequence[str],
        columns: Sequence[str],
        col_bounds: Mapping[str, tuple[float, float]],
        max_nodes: int = 30,
        max_filters: int = 3,
        hist_bins: int = 50,
        sample_size: int = 1000,
        max_rel_dist: int = 20,
        source_sha256: str = "",
    ):
        if max_nodes < 4:
            raise ValueError("max_nodes must be >= 4")
        if sample_size <= 0 or sample_size % 8 != 0:
            raise ValueError("sample_size must be a positive multiple of 8")
        self.stats = stats
        self.database = str(database)
        self.node_types = tuple(node_types)
        self.join_types = tuple(join_types)
        self.tables = tuple(tables)
        self.columns = tuple(columns)
        self.col_bounds = {str(k): (float(v[0]), float(v[1])) for k, v in col_bounds.items()}
        self.max_nodes = int(max_nodes)
        self.max_filters = int(max_filters)
        self.hist_bins = int(hist_bins)
        self.sample_size = int(sample_size)
        self.max_rel_dist = int(max_rel_dist)
        self.source_sha256 = str(source_sha256)

        self.node_type_to_id = {n: i for i, n in enumerate(self.node_types)}
        self.join_type_to_id = {j: i for i, j in enumerate(self.join_types)}
        self.table_to_id = {t: i + 1 for i, t in enumerate(self.tables)}
        self.col_to_id = {c: i + 1 for i, c in enumerate(self.columns)}
        self._other_node_id = self.node_type_to_id.get("<OTHER>", len(self.node_types) - 1)
        self._other_join_id = self.join_type_to_id.get("<OTHER>", len(self.join_types) - 1)

        sig_payload = json.dumps(
            {
                "database": self.database,
                "node_types": self.node_types,
                "join_types": self.join_types,
                "tables": self.tables,
                "columns": self.columns,
                "max_nodes": self.max_nodes,
                "max_filters": self.max_filters,
                "hist_bins": self.hist_bins,
                "sample_size": self.sample_size,
                "max_rel_dist": self.max_rel_dist,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self.encoding_id = f"qf-v1-{sha256(sig_payload.encode('utf-8')).hexdigest()[:16]}"

    @property
    def vocab_sizes(self) -> dict[str, int]:
        return {
            "num_node_types": len(self.node_types),
            "num_join_types": len(self.join_types),
            "num_tables": len(self.tables) + 1,
            "num_columns": len(self.columns) + 1,
            "num_ops": max(OP_TO_ID.values()) + 1,
            "max_nodes": self.max_nodes,
            "max_filters": self.max_filters,
            "hist_bins": self.hist_bins,
            "sample_size": self.sample_size,
            "max_rel_dist": self.max_rel_dist,
        }

    @classmethod
    def from_schema(
        cls,
        stats: DatabaseStats,
        *,
        database: str,
        sql_corpus: Sequence[str] = (),
        max_nodes: int = 30,
        max_filters: int = 3,
        hist_bins: int = 50,
        sample_size: int = 1000,
        source_sha256: str = "",
    ) -> QueryFormerFeatures:
        """Build schema-bound QueryFormer featurizer solely from DB stats + training SQL syntax."""
        tables = sorted(stats.sizes.keys())
        col_set: set[str] = set()
        col_bounds: dict[str, tuple[float, float]] = {}

        for t in tables:
            for c, cstats in stats.columns.get(t, {}).items():
                key = f"{t}.{c}"
                col_set.add(key)
                if cstats.edges and len(cstats.edges) >= 2:
                    col_bounds[key] = (float(cstats.edges[0]), float(cstats.edges[-1]))
                else:
                    col_bounds[key] = (0.0, 1.0)

        # Expand bounds only from syntactic predicate literals in training SQL corpus (no truths)
        for sql in sql_corpus:
            q = parse_sql(sql, stats.schema)
            for flt in q.filters:
                key = f"{flt.column.table}.{flt.column.name}"
                col_set.add(key)
                fv = _parse_numeric_value(flt.value)
                if isfinite(fv):
                    lo, hi = col_bounds.get(key, (fv, fv))
                    col_bounds[key] = (min(lo, fv), max(hi, fv))

        columns = sorted(col_set)
        return cls(
            stats,
            database=database,
            tables=tables,
            columns=columns,
            col_bounds=col_bounds,
            max_nodes=max_nodes,
            max_filters=max_filters,
            hist_bins=hist_bins,
            sample_size=sample_size,
            source_sha256=source_sha256,
        )

    def to_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "database": self.database,
            "node_types": list(self.node_types),
            "join_types": list(self.join_types),
            "tables": list(self.tables),
            "columns": list(self.columns),
            "col_bounds": {k: [v[0], v[1]] for k, v in self.col_bounds.items()},
            "max_nodes": self.max_nodes,
            "max_filters": self.max_filters,
            "hist_bins": self.hist_bins,
            "sample_size": self.sample_size,
            "max_rel_dist": self.max_rel_dist,
            "source_sha256": self.source_sha256,
            "encoding_id": self.encoding_id,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any], stats: DatabaseStats) -> QueryFormerFeatures:
        obj = cls(
            stats,
            database=str(state["database"]),
            node_types=state["node_types"],
            join_types=state["join_types"],
            tables=state["tables"],
            columns=state["columns"],
            col_bounds={k: (float(v[0]), float(v[1])) for k, v in state["col_bounds"].items()},
            max_nodes=int(state["max_nodes"]),
            max_filters=int(state["max_filters"]),
            hist_bins=int(state["hist_bins"]),
            sample_size=int(state["sample_size"]),
            max_rel_dist=int(state["max_rel_dist"]),
            source_sha256=str(state.get("source_sha256", "")),
        )
        if state.get("encoding_id") and obj.encoding_id != state["encoding_id"]:
            raise ValueError("QueryFormerFeatures encoding_id mismatch on state reload")
        return obj

    def _normalize_filter_val(self, col_key: str, raw_val: Any) -> float:
        fv = _parse_numeric_value(raw_val)
        if not isfinite(fv):
            # Deterministic hash into [0, 1] for categorical string predicates
            h = int(sha256(str(raw_val).strip().encode("utf-8")).hexdigest()[:8], 16)
            return float(h / float(0xFFFFFFFF))
        lo, hi = self.col_bounds.get(col_key, (0.0, 1.0))
        if hi <= lo:
            return 0.5
        return float(np.clip((fv - lo) / (hi - lo), 0.0, 1.0))

    def _flatten_plan_tree(
        self,
        plan_node: Mapping[str, Any],
    ) -> tuple[list[dict[str, Any]], list[int], list[list[int]]]:
        """Traverse plan tree in BFS order up to ``max_nodes - 1`` real nodes.

        Returns ``(nodes, parent_idx, children_idx)`` where indices are 0-based within
        real nodes (later shifted by +1 to reserve index 0 for ``<SUPER>``).
        """
        max_real = self.max_nodes - 1
        nodes: list[dict[str, Any]] = []
        parents: list[int] = []
        children: list[list[int]] = []

        # Queue entries: (plan_dict, parent_slot)
        queue: list[tuple[Mapping[str, Any], int]] = [(plan_node, -1)]
        q_pos = 0
        while q_pos < len(queue) and len(nodes) < max_real:
            cur_node, par_idx = queue[q_pos]
            q_pos += 1
            slot = len(nodes)
            nodes.append(dict(cur_node))
            parents.append(par_idx)
            children.append([])
            if par_idx >= 0:
                children[par_idx].append(slot)
            subplans = cur_node.get("Plans")
            if isinstance(subplans, list):
                for child in subplans:
                    if isinstance(child, Mapping):
                        queue.append((child, slot))
        return nodes, parents, children

    def encode(
        self,
        sql: str,
        plan_node: Mapping[str, Any] | None = None,
        *,
        sample_tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        plan_source: str = "pg_explain",
    ) -> QueryFormerExample:
        """Encode one SQL query and its PG physical plan tree into QueryFormer tensors."""
        query = parse_sql(sql, self.stats.schema)
        if plan_node is None:
            plan_node = build_logical_fallback_plan(query, self.stats)
            plan_source = "logical_fallback"

        # Group parsed SQL filters by physical table name
        filters_by_table: dict[str, list[Predicate]] = {}
        for flt in query.filters:
            filters_by_table.setdefault(flt.column.table, []).append(flt)

        real_nodes, parents, children = self._flatten_plan_tree(plan_node)
        n_real = len(real_nodes)
        m = self.max_nodes

        node_type_ids = np.zeros(m, dtype=np.int16)
        join_ids = np.zeros(m, dtype=np.int16)
        table_ids = np.zeros(m, dtype=np.int16)
        filter_col_ids = np.zeros((m, self.max_filters), dtype=np.int16)
        filter_op_ids = np.zeros((m, self.max_filters), dtype=np.int16)
        filter_vals = np.zeros((m, self.max_filters), dtype=np.float32)
        hist_vecs = np.zeros((m, self.max_filters * self.hist_bins), dtype=np.float16)
        sample_packed = np.zeros((m, self.sample_size // 8), dtype=np.uint8)
        node_mask = np.zeros(m, dtype=bool)
        heights = np.zeros(m, dtype=np.int16)

        # Reserve slot 0 for the global <SUPER> aggregation token
        node_type_ids[0] = self.node_type_to_id.get("<SUPER>", 1)
        node_mask[0] = True

        # Compute bottom-up tree heights for real nodes (leaves = 1)
        real_heights = [1] * n_real
        for i in range(n_real - 1, -1, -1):
            if children[i]:
                real_heights[i] = 1 + max(real_heights[c] for c in children[i])
        max_h = max(real_heights) if real_heights else 1
        heights[0] = min(self.max_nodes, max_h + 1)

        # Avoid double-attaching the same table's filters when PG splits Bitmap Heap + Index Scan
        attached_tables: set[str] = set()
        for i, pnode in enumerate(real_nodes):
            slot = i + 1
            node_mask[slot] = True
            heights[slot] = min(self.max_nodes - 1, real_heights[i])

            ntype = str(pnode.get("Node Type", "<OTHER>"))
            node_type_ids[slot] = self.node_type_to_id.get(ntype, self._other_node_id)

            jtype = pnode.get("Join Type")
            if jtype is not None:
                join_ids[slot] = self.join_type_to_id.get(str(jtype), self._other_join_id)

            rel = pnode.get("Relation Name")
            tname = str(rel) if rel is not None else ""
            if tname and tname in self.table_to_id:
                table_ids[slot] = self.table_to_id[tname]

            is_scan = (ntype in SCAN_NODE_TYPES) or (bool(tname) and not children[i])
            if is_scan and tname:
                t_filters = filters_by_table.get(tname, [])
                # Attach filters + histogram + sample bitmap on the primary scan node of this table
                if tname not in attached_tables:
                    attached_tables.add(tname)
                    for f_idx, flt in enumerate(t_filters[: self.max_filters]):
                        col_key = f"{flt.column.table}.{flt.column.name}"
                        filter_col_ids[slot, f_idx] = self.col_to_id.get(col_key, 0)
                        filter_op_ids[slot, f_idx] = OP_TO_ID.get(flt.op, 0)
                        filter_vals[slot, f_idx] = self._normalize_filter_val(col_key, flt.value)
                        lo, hi = self.col_bounds.get(col_key, (0.0, 1.0))
                        cstats = self.stats.columns.get(flt.column.table, {}).get(flt.column.name)
                        h_slice = _column_histogram_slice(cstats, flt.op, flt.value, self.hist_bins, lo, hi)
                        start = f_idx * self.hist_bins
                        hist_vecs[slot, start : start + self.hist_bins] = h_slice.astype(np.float16)
                    tsamp = sample_tables.get(tname) if sample_tables is not None else None
                    bitmap = _eval_sample_bitmap(tsamp, t_filters, self.sample_size)
                    sample_packed[slot] = np.packbits(bitmap)

        # Build QueryFormer shortest-path rel_pos & tree-structured attn_bias matrices
        # Distance encoding:
        #   0: self
        #   1..max_rel_dist: directed ancestor-descendant shortest path
        #   max_rel_dist + 1: virtual distance involving <SUPER> token
        #   max_rel_dist + 2: disconnected / unrelated cross-branch / PAD
        super_dist = self.max_rel_dist + 1
        inf_dist = self.max_rel_dist + 2
        rel_pos = np.full((m, m), inf_dist, dtype=np.int16)
        attn_bias = np.full((m, m), -1e9, dtype=np.float32)

        # Self edges for valid nodes
        n_valid = n_real + 1
        for u in range(n_valid):
            rel_pos[u, u] = 0
            attn_bias[u, u] = 0.0

        # <SUPER> (slot 0) attends to all valid real nodes (and vice versa) via virtual distance
        for u in range(1, n_valid):
            rel_pos[0, u] = super_dist
            rel_pos[u, 0] = super_dist
            attn_bias[0, u] = 0.0
            attn_bias[u, 0] = 0.0

        # Ancestor -> descendant paths (bottom-up information flow in QueryFormer)
        # Walk up each real node's parent chain: ancestor a attends to descendant d with distance dist
        for d in range(n_real):
            cur = parents[d]
            dist = 1
            while cur >= 0:
                d_dist = min(self.max_rel_dist, dist)
                # Ancestor (cur + 1) aggregates information from descendant (d + 1)
                rel_pos[cur + 1, d + 1] = d_dist
                attn_bias[cur + 1, d + 1] = 0.0
                # Also permit parent -> child downward context flow with symmetric distance
                rel_pos[d + 1, cur + 1] = d_dist
                attn_bias[d + 1, cur + 1] = 0.0
                cur = parents[cur]
                dist += 1

        # Compact aligned 1-D feature vector for UniversalCausalRouter Gate-1 non-parametric probe
        aligned_vec = self._build_aligned_vector(query, real_nodes, sample_packed, node_mask)

        return QueryFormerExample(
            node_type_ids=node_type_ids,
            join_ids=join_ids,
            table_ids=table_ids,
            filter_col_ids=filter_col_ids,
            filter_op_ids=filter_op_ids,
            filter_vals=filter_vals,
            hist_vecs=hist_vecs,
            sample_bitmaps_packed=sample_packed,
            node_mask=node_mask,
            heights=heights,
            rel_pos=rel_pos,
            attn_bias=attn_bias,
            aligned_feat_vec=aligned_vec,
            sql=sql,
            plan_source=plan_source,
        )

    def _build_aligned_vector(
        self,
        query: Query,
        real_nodes: Sequence[Mapping[str, Any]],
        sample_packed: np.ndarray,
        node_mask: np.ndarray,
    ) -> np.ndarray:
        """Fixed-dimension canonical feature vector for Gate-1 editability diagnostics."""
        # [table presence (T), per-table sample hit fraction (T), per-column filter summary (2*C), op counts (N)]
        n_t = len(self.tables)
        n_c = len(self.columns)
        n_op = len(self.node_types)
        t_pres = np.zeros(n_t, dtype=np.float64)
        t_sel = np.zeros(n_t, dtype=np.float64)
        for t in query.tables:
            tid = self.table_to_id.get(t, 0)
            if tid > 0:
                t_pres[tid - 1] = 1.0
                t_sel[tid - 1] = 1.0

        # Populate sample selectivity from packed bitmaps of scan nodes
        for i, pnode in enumerate(real_nodes):
            rel = pnode.get("Relation Name")
            if rel and str(rel) in self.table_to_id:
                tid = self.table_to_id[str(rel)] - 1
                bits = np.unpackbits(sample_packed[i + 1])[: self.sample_size]
                if bits.any():
                    t_sel[tid] = float(np.mean(bits))

        c_lo = np.zeros(n_c, dtype=np.float64)
        c_hi = np.ones(n_c, dtype=np.float64)
        c_has = np.zeros(n_c, dtype=np.float64)
        for flt in query.filters:
            key = f"{flt.column.table}.{flt.column.name}"
            cid = self.col_to_id.get(key, 0)
            if cid > 0:
                idx = cid - 1
                nv = self._normalize_filter_val(key, flt.value)
                c_has[idx] = 1.0
                if flt.op == "=":
                    c_lo[idx] = nv
                    c_hi[idx] = nv
                elif flt.op in (">", ">="):
                    c_lo[idx] = max(c_lo[idx], nv)
                elif flt.op in ("<", "<="):
                    c_hi[idx] = min(c_hi[idx], nv)

        op_hist = np.zeros(n_op, dtype=np.float64)
        for pnode in real_nodes:
            nid = self.node_type_to_id.get(str(pnode.get("Node Type", "<OTHER>")), self._other_node_id)
            op_hist[nid] += 1.0 / max(1.0, float(len(real_nodes)))

        scale = np.array(
            [
                min(1.0, len(query.tables) / max(1.0, float(len(self.tables)))),
                min(1.0, len(real_nodes) / max(1.0, float(self.max_nodes))),
                min(1.0, float(np.sum(node_mask)) / max(1.0, float(self.max_nodes))),
            ],
            dtype=np.float64,
        )
        return np.clip(np.concatenate([t_pres, t_sel, c_has, c_lo, c_hi, op_hist, scale]), 0.0, 1.0)


__all__ = [
    "DEFAULT_JOIN_TYPES",
    "DEFAULT_NODE_TYPES",
    "OP_TO_ID",
    "QueryFormerExample",
    "QueryFormerFeatures",
    "build_logical_fallback_plan",
    "extract_or_load_pg_plans",
    "extract_or_load_table_samples",
    "strip_explain_plan",
]
