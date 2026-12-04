"""Encode a parsed equijoin query into PRICE's four variable-length token sets."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from math import log, prod
from operator import eq, ge, gt, le, lt

from .sql import Query
from .stats import ColumnStats, DatabaseStats, build_stats, csv_schema

__all__ = ["DatabaseStats", "build_stats", "csv_schema", "feature_token_keys", "featurize"]


def _distribution(c: ColumnStats):
    if not c.edges:
        raise ValueError("Numeric histogram required; encode range and join columns as numbers")
    return [v / c.histogram_rows if c.histogram_rows else 0.0 for v in c.counts]


def _mass_before(c, value):
    """Histogram count strictly below value, interpolated uniformly within a bin."""
    if value <= c.edges[0]:
        return 0.0
    if value >= c.edges[-1]:
        return sum(c.counts)
    i = bisect_right(c.edges, value) - 1
    fraction = (value - c.edges[i]) / (c.edges[i + 1] - c.edges[i])
    return sum(c.counts[:i]) + fraction * c.counts[i]


def _numeric_filter(c, predicates, size, artifact_compat):
    hist = _distribution(c)
    domain_low, domain_high = c.edges[0], c.edges[-1]
    low, high = domain_low, domain_high
    eps = 1e-5
    filters = predicates
    if artifact_compat:
        # Official SQL encoder applies the first predicate of each type in
        # this order. For user SQL we take the intersection of *all* bounds.
        first = {}
        for p in predicates:
            first.setdefault(p.op, p)
        filters = [first[op] for op in ("=", "<=", "<", ">=", ">") if op in first]

    for p in filters:
        try:
            v = float(p.value)
        except ValueError as e:
            raise ValueError(f"Numeric literal required for {p.column}, got {p.value!r}") from e
        if p.op in ("=", ">", ">="):
            lower = v + eps if p.op == ">" else v
            low = lower if artifact_compat else max(low, lower)
        if p.op in ("=", "<", "<="):
            upper = v if p.op == "<" else v + eps
            high = upper if artifact_compat else min(high, upper)

    # Clip out-of-domain values and assign zero mass to an empty intersection.
    low = max(domain_low, min(domain_high, low))
    high = max(domain_low, min(domain_high, high))
    high = max(low, high)
    width = domain_high - domain_low
    if width <= 0 or size == 0:
        return hist + [0.0, 0.0, 0.0]
    sel = (_mass_before(c, high) - _mass_before(c, low)) / size
    return hist + [(low - domain_low) / width, (high - domain_low) / width, max(0.0, sel)]


_OPS = {"=": eq, "<": lt, "<=": le, ">": gt, ">=": ge}


def _filter_token(stats, column, predicates, artifact_compat):
    c = stats.columns[column.table][column.name]
    size = stats.sizes[column.table]
    equality = next((p for p in predicates if p.op == "="), None)
    if c.summary is None or equality is None:
        return _numeric_filter(c, predicates, size, artifact_compat)
    summary = c.summary
    value = equality.value
    if c.edges and isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    try:
        idx = summary.keys.index(value)
    except ValueError:
        idx = stats.bins - 1
    hist = [count / size if size else 0.0 for count in summary.counts]
    sel = hist[idx]
    if not artifact_compat:
        for p in predicates:
            bound = p.value
            if c.edges and isinstance(bound, str):
                try:
                    bound = float(bound)
                except ValueError:
                    pass
            try:
                matches = _OPS[p.op](value, bound)
            except TypeError as e:
                raise ValueError(f"Incompatible comparison for {column}: {value!r} {p.op} {bound!r}") from e
            if not matches:
                sel = 0.0
                break
    return hist + [idx / stats.bins, (idx + 1) / stats.bins, sel]


def feature_token_keys(query: Query, *, artifact_compat=False):
    """Return the semantic keys of the four native token groups in input order."""
    join_columns = dict.fromkeys(column for join in query.joins for column in (join.left, join.right))
    filter_columns = dict.fromkeys(
        p.column for p in query.filters if not artifact_compat or p.column not in join_columns
    )
    return (
        tuple(column for table in query.tables for column in join_columns if column.table == table),
        tuple(edge for join in query.joins for edge in ((join.left, join.right), (join.right, join.left))),
        query.tables,
        tuple(column for table in query.tables for column in filter_columns if column.table == table),
    )


def featurize(stats: DatabaseStats, query: Query, *, artifact_compat=False):
    """Return join columns, directional fanouts, tables, and predicate tokens.

    artifact_compat=True reproduces the release's omission of predicates on
    columns already used in a join. The default keeps these predicates.
    """
    join_columns, _, tables, filter_columns = feature_token_keys(query, artifact_compat=artifact_compat)
    predicates = defaultdict(list)
    for p in query.filters:
        predicates[p.column].append(p)
    for c in (*join_columns, *filter_columns):
        if c.name not in stats.columns.get(c.table, {}):
            raise ValueError(f"Statistics missing for {c.table}.{c.name}")
    join_tokens = [_distribution(stats.columns[c.table][c.name]) for c in join_columns]
    fanout_tokens = [direction for join in query.joins for direction in stats.fanout(join)]
    table_tokens, filter_tokens = [], []
    for table in tables:
        if table not in stats.sizes:
            raise ValueError(f"Statistics missing for table {table}")
        tokens = [_filter_token(stats, col, predicates[col], artifact_compat)
                  for col in filter_columns if col.table == table]
        filter_tokens.extend(tokens)
        sels = [token[-1] for token in tokens]
        # Match the released code: descending order, up to four factors.
        ebo = prod(s ** (0.5 ** i) for i, s in enumerate(sorted(sels, reverse=True)[:4]))
        table_tokens.append([log(max(1, stats.sizes[table])), prod(sels), min(sels, default=1.0), ebo])
    return join_tokens, fanout_tokens, table_tokens, filter_tokens
