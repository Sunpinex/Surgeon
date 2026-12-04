"""Aggregate the structure of the visible IMDB workload."""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

from price.sql import Column, parse_sql

from .factorized import KEYS


_IDENTIFIER = r'(?:[a-z_][a-z0-9_]*|"(?:[^"]|"")+")'
_PRIMARY = re.compile(rf"PRIMARY KEY \(({_IDENTIFIER})\)")
_FOREIGN = re.compile(rf"FOREIGN KEY \(({_IDENTIFIER})\) REFERENCES "
                      rf"(?:(?:public|\"public\")\.)?({_IDENTIFIER})\s*\(({_IDENTIFIER})\)(?:\s+.*)?")


def _identifier(value):
    return value[1:-1].replace('""', '"') if value.startswith('"') else value


def _declared_keys(manifest_path, snapshot_id):
    if manifest_path is None:
        return None
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    if sha256(raw).hexdigest() != snapshot_id:
        raise ValueError("workload profile snapshot manifest differs from its SHA-256 pin")
    manifest = json.loads(raw)
    expected = manifest.get("sha256", {}).get("constraints.csv")
    if not expected:
        raise ValueError("workload profile snapshot lacks a constraint file pin")
    constraints = (manifest_path.parent / "constraints.csv").read_bytes()
    if sha256(constraints).hexdigest() != expected:
        raise ValueError("workload profile constraint file differs from its SHA-256 pin")

    primary, foreign = set(), {}
    for row in csv.DictReader(io.StringIO(constraints.decode("utf-8"))):
        if match := _PRIMARY.fullmatch(row["definition"]):
            primary.add(Column(row["tbl"], _identifier(match[1])))
        elif match := _FOREIGN.fullmatch(row["definition"]):
            source = Column(row["tbl"], _identifier(match[1]))
            target = Column(_identifier(match[2]), _identifier(match[3]))
            foreign.setdefault(source, set()).add(target)
    return primary, foreign


def _declared_join_type(left, right, primary, foreign):
    left_targets, right_targets = foreign.get(left, set()), foreign.get(right, set())
    if (right in primary and right in left_targets) or (left in primary and left in right_targets):
        return "PK-FK"
    if left_targets & right_targets:
        return "FK-FK"
    if left in primary and right in primary:
        return "PK-PK"
    return "unknown"


def _common_movie_key(join):
    left, right = join.left, join.right
    return KEYS.get(left.table) == left.name and KEYS.get(right.table) == right.name


def _join_graph(query):
    neighbors = {table: set() for table in query.tables}
    for join in query.joins:
        left, right = join.left.table, join.right.table
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    return neighbors


def _connected(neighbors):
    stack = [next(iter(neighbors))]
    reached = set()
    while stack:
        table = stack.pop()
        if table not in reached:
            reached.add(table)
            stack.extend(neighbors[table] - reached)
    return len(reached) == len(neighbors)


def describe_imdb_workload(support_sql, *, manifest_path=None, snapshot_id=None):
    """Summarize visible SQL without returning input records, identifiers or literals."""
    declared = _declared_keys(manifest_path, snapshot_id)
    table_counts, join_counts, filter_counts = Counter(), Counter(), Counter()
    measured_roles, movie_roles = Counter(), Counter()
    multi_table = three_plus = stars = common_key = 0
    for sql in support_sql:
        query = parse_sql(sql)
        tables = len(query.tables)
        table_counts[tables] += 1
        join_counts[len(query.joins)] += 1
        filter_counts[len(query.filters)] += 1
        if tables > 1:
            multi_table += 1
            graph = _join_graph(query)
            if tables >= 3:
                three_plus += 1
                degrees = sorted(len(peers) for peers in graph.values())
                stars += degrees == [1] * (tables - 1) + [tables - 1]
            common_key += _connected(graph) and all(_common_movie_key(join) for join in query.joins)
        for join in query.joins:
            if declared is not None:
                measured_roles[_declared_join_type(join.left, join.right, *declared)] += 1
            if _common_movie_key(join):
                movie_roles["PK-FK" if "title" in {join.left.table, join.right.table} else "FK-FK"] += 1
            else:
                movie_roles["unknown"] += 1

    return {
        "database": "IMDB",
        "profile_split": "support",
        "support_queries_by_table_count": {str(k): table_counts[k] for k in sorted(table_counts)},
        "support_queries_by_join_count": {str(k): join_counts[k] for k in sorted(join_counts)},
        "support_queries_by_filter_count": {str(k): filter_counts[k] for k in sorted(filter_counts)},
        "multi_table_queries": multi_table,
        "three_or_more_table_queries": three_plus,
        "star_join_queries": stars,
        "star_join_fraction": stars / three_plus if three_plus else None,
        "common_movie_key_queries": common_key,
        "common_movie_key_fraction": common_key / multi_table if multi_table else None,
        "join_type_counts": dict(movie_roles),
        "join_type_basis": "Conventional JOB movie-key columns. Other joins are recorded as unknown.",
        "declared_join_type_counts": dict(measured_roles) if declared is not None else None,
    }
