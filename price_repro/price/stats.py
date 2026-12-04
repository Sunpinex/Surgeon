"""Compact PRICE database statistics, with a two-pass CSV builder."""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import tempfile
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .sql import Column, Join


@dataclass
class Summary:
    keys: list
    counts: list[float]


@dataclass
class ColumnStats:
    edges: list[float]
    counts: list[float]
    histogram_rows: int
    summary: Summary | None = None


def _summary(freq, bins):
    # For fewer than B keys, the artifact keeps first-seen order. Otherwise
    # it sorts by decreasing (frequency, key) and uses mean tail frequency.
    if len(freq) < bins:
        return Summary(list(freq), list(freq.values()) + [0] * (bins - len(freq)))
    ranked = sorted(freq, key=lambda key: (freq[key], key), reverse=True)
    head, tail = ranked[:bins - 1], ranked[bins - 1:]
    return Summary(head, [freq[k] for k in head] + [sum(freq[k] for k in tail) / len(tail)])


def _join_key(left, right):
    return tuple(sorted((left, right), key=lambda c: (c.table, c.name)))


@dataclass
class DatabaseStats:
    bins: int
    sizes: dict[str, int]
    columns: dict[str, dict[str, ColumnStats]]
    fanouts: dict[tuple[Column, Column], tuple[list[float], list[float]]]

    @property
    def schema(self):
        return {table: list(cols) for table, cols in self.columns.items()}

    def fanout(self, join):
        key = _join_key(join.left, join.right)
        if key not in self.fanouts:
            raise ValueError(f"Missing fanout for {join.left} = {join.right}; include this join when preparing statistics")
        left, right = self.fanouts[key]
        return (left, right) if join.left == key[0] else (right, left)

    def save(self, path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1, "bins": self.bins, "sizes": self.sizes,
            "columns": {t: {c: asdict(stats) for c, stats in cols.items()}
                        for t, cols in self.columns.items()},
            "fanouts": [[asdict(a), asdict(b), fwd, rev] for (a, b), (fwd, rev) in self.fanouts.items()],
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=dest.parent) as out:
            tmp = Path(out.name)
            try:
                json.dump(data, out, allow_nan=False, separators=(",", ":"))
                out.close()
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8") as src:
            data = json.load(src)
        if data.get("version") != 1:
            raise ValueError("Unsupported statistics format")
        cols = {}
        for table, columns in data["columns"].items():
            cols[table] = {}
            for col, raw in columns.items():
                if raw["summary"] is not None:
                    raw["summary"] = Summary(**raw["summary"])
                cols[table][col] = ColumnStats(**raw)
        fanouts = {(Column(**a), Column(**b)): (fwd, rev) for a, b, fwd, rev in data["fanouts"]}
        return cls(data["bins"], data["sizes"], cols, fanouts)

    @classmethod
    def from_official(cls, directory, bins=40):
        """Read the five trusted pickle files distributed with the PRICE artifact."""
        def read(name):
            with (Path(directory) / f"{name}.pkl").open("rb") as src:
                return pickle.load(src)

        meta = read("abbrev_col_type")
        to_table = {abbrev: t for t, abbrev in meta["abbrev"].items()}
        sizes = {to_table[t]: int(s["size"]) for t, s in read("size").items()}
        hist = read(f"histogram{bins}")
        summary = read(f"summary{bins}")
        tables = {}
        for alias, table in to_table.items():
            tables[table] = {}
            for col in set(hist.get(alias, {})) | set(summary.get(alias, {})):
                h = hist.get(alias, {}).get(col)
                s = summary.get(alias, {}).get(col)
                stats = ColumnStats([], [], sizes[table])
                if h is not None:
                    stats.edges = [float(v) for v in h["bin_edges"]]
                    stats.counts = [float(v) for v in h["hist"]]
                    stats.histogram_rows = int(h["len"])
                if s is not None and col in meta["col_type"][alias]["dsct"]:
                    # Convert numpy scalar keys to native types for JSON I/O.
                    freq = {k.item() if hasattr(k, "item") else k: int(v)
                            for k, v in zip(s["keys"], s["values"])}
                    stats.summary = _summary(freq, bins)
                tables[table][col] = stats
        fanouts = {}
        for (left, right), pair in read(f"fanout{bins}").items():
            def column(name):
                alias, col = name.split(".", 1)
                return Column(to_table[alias], col)
            a, b = column(left), column(right)
            key = _join_key(a, b)
            if key not in fanouts:
                fwd, rev = pair if key[0] == a else reversed(pair)
                fanouts[key] = (list(map(float, fwd)), list(map(float, rev)))
        return cls(bins, sizes, tables, fanouts)


_NULLS = {"", "NULL", "\\N"}


def _csv_files(directory):
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise ValueError(f"No *.csv tables in {directory}")
    return files


def _header(reader, path):
    header = next(reader, [])
    if not header or any(not name for name in header) or len(set(header)) != len(header):
        raise ValueError(f"{path} requires a header with unique nonempty column names")
    return header


def csv_schema(csv_dir, delimiter=",", escapechar=None):
    schema = {}
    for path in _csv_files(csv_dir):
        with path.open(encoding="utf-8-sig", newline="") as src:
            schema[path.stem] = _header(csv.reader(src, delimiter=delimiter, escapechar=escapechar), path)
    return schema


def _rows(path, delimiter, header, escapechar=None):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, delimiter=delimiter, escapechar=escapechar)
        if _header(reader, path) != header:
            raise ValueError(f"CSV header changed: {path}")
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num} has {len(row)} fields, expected {len(header)}")
            yield row


def _number(s):
    # Keep exact integer identities for evaluating equijoins and summaries.
    try:
        return int(s)
    except ValueError:
        value = float(s)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number {s!r}")
        return value


def _edges(low, high, bins):
    if low == math.inf:
        return [i / bins for i in range(bins + 1)]
    if low == high:
        low, high = low - 0.5, high + 0.5
    step = (high - low) / bins
    edges = [low + i * step for i in range(bins)] + [high]
    if not all(a < b for a, b in zip(edges, edges[1:])):
        raise ValueError("Column range exceeds floating-point histogram resolution; rescale the column")
    return edges


def _bucket(edges, value):
    return min(len(edges) - 2, max(0, bisect_right(edges, value) - 1))


def _scan_table(path, names, delimiter, bins, categorical, join_cols, escapechar):
    table = path.stem
    widths = len(names)
    numeric = [True] * widths
    lows, highs = [math.inf] * widths, [-math.inf] * widths
    size = 0
    for row in _rows(path, delimiter, names, escapechar):
        size += 1
        for i, val in enumerate(row):
            if val in _NULLS or not numeric[i]:
                continue
            try:
                n = _number(val)
            except ValueError:
                numeric[i] = False
                continue
            lows[i] = min(lows[i], n)
            highs[i] = max(highs[i], n)

    columns = {}
    counters = {}
    for i, name in enumerate(names):
        col = Column(table, name)
        if col in join_cols and not numeric[i]:
            raise ValueError(f"PRICE requires numeric equijoin keys; encode {table}.{name} consistently on both sides")
        edges = _edges(lows[i], highs[i], bins) if numeric[i] else []
        columns[name] = ColumnStats(edges, [0] * bins if numeric[i] else [], size)
        if not numeric[i] or col in join_cols or f"{table}.{name}" in categorical:
            counters[col] = Counter()
    ordered = [(columns[n], counters.get(Column(table, n))) for n in names]
    for row in _rows(path, delimiter, names, escapechar):
        for raw, (stats, counter) in zip(row, ordered):
            if raw in _NULLS:
                continue
            value = _number(raw) if stats.edges else raw
            if stats.edges:
                stats.counts[_bucket(stats.edges, value)] += 1
            if counter is not None:
                counter[value] += 1

    key_counts = {}
    for col, freq in counters.items():
        stats = columns[col.name]
        if not stats.edges or f"{table}.{col.name}" in categorical:
            stats.summary = _summary(freq, bins)
        if col in join_cols:
            key_counts[col] = freq
    return size, columns, key_counts


def _fanout(source, source_freq, target_freq):
    totals = [0] * len(source.counts)
    for key, n_source in source_freq.items():
        totals[_bucket(source.edges, key)] += n_source * target_freq.get(key, 0)
    return [n / count if count else 0.0 for n, count in zip(totals, source.counts)]


def build_stats(csv_dir, bins=40, *, categorical=(), delimiter=",", joins=(), escapechar=None):
    """Scan one headered CSV per table. Declare workload join edges before fitting.

    Strings get categorical summaries automatically. Mark additional numerical
    columns using qualified names to enable categorical equality summaries.
    Numeric ranges and equijoins use equal-width histograms.
    """
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    pairs = {_join_key(j.left, j.right) for j in joins}
    join_cols = {col for pair in pairs for col in pair}
    schema = csv_schema(csv_dir, delimiter, escapechar)
    cols = {Column(t, c) for t, names in schema.items() for c in names}
    categorical = set(categorical)
    bad_categorical = categorical - {f"{c.table}.{c.name}" for c in cols}
    if bad_categorical:
        raise ValueError(f"Unknown categorical columns: {sorted(bad_categorical)}")
    if join_cols - cols:
        raise ValueError(f"Unknown join columns: {join_cols - cols}")
    sizes, tables, key_counts = {}, {}, {}
    for t, names in schema.items():
        size, table_stats, counts = _scan_table(Path(csv_dir) / (t + ".csv"), names, delimiter,
                                                bins, categorical, join_cols, escapechar)
        sizes[t], tables[t] = size, table_stats
        key_counts.update(counts)
    fanouts = {}
    for a, b in pairs:
        fanouts[(a, b)] = (
            _fanout(tables[a.table][a.name], key_counts[a], key_counts[b]),
            _fanout(tables[b.table][b.name], key_counts[b], key_counts[a]),
        )
    return DatabaseStats(bins, sizes, tables, fanouts)
