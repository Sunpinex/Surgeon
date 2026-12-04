"""Build resumable, executor-private exact truth for the verified WSP sports snapshots."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from time import monotonic, perf_counter

from price.sql import Column, Predicate, Query, QueryError, parse_sql
from price.stats import DatabaseStats
from price.workload import read_records
from wsp_card.core.subquery_data import connected_subqueries, join_subgraph_signature, render_count_sql


REGIONS = {
    'baseball': {'A': 5, 'B': 5, 'golden_structural_upper': 2},
    'hockey': {'region': 5, 'golden_structural_upper': 2},
}


@dataclass(frozen=True)
class Root:
    id: str
    region: str
    sql: str
    query: Query
    truth: int
    pg: float


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ident(name):
    return '"' + name.replace('"', '""') + '"'


def candidate_roots(path, schema, database, layout, seed):
    seen = set()
    regions = {name: set(layout[name]['tables']) for name in REGIONS[database]}
    if any(a & b for a, b in combinations(regions.values(), 2)):
        raise ValueError('candidate regions share base tables')
    roots = []
    for record in read_records(path):
        try:
            query = parse_sql(record.sql, schema)
        except QueryError:
            continue
        for region, table_set in regions.items():
            if REGIONS[database][region] <= len(query.tables) <= 7 and set(query.tables) <= table_set:
                break
        else:
            continue
        signature = join_subgraph_signature(query, database=database), frozenset(query.filters)
        if signature in seen:
            continue
        seen.add(signature)
        truth, pg = record.cardinality, record.pg_estimate
        if (truth is None or not truth.is_integer() or not 0 <= truth < 2**53
                or pg is None or not math.isfinite(pg) or pg < 0):
            raise ValueError('unexpected official workload cardinality')
        roots.append(Root(f'{database}-{record.line}', region, record.sql, query, int(truth), pg))
    return sorted(roots, key=lambda root: sha256(f'{seed}:{root.id}'.encode()).digest())


def _numeric_hint(stats, column):
    feature = stats.columns[column.table][column.name]
    if feature.summary is not None and feature.summary.keys:
        if all(isinstance(value, str) for value in feature.summary.keys):
            return False
        if all(type(value) in (int, float) for value in feature.summary.keys):
            return True
    return bool(feature.edges) or None


def _decimal(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError('unexpected source numeric lexeme') from None
    if not result.is_finite():
        raise ValueError('nonfinite source numeric lexeme')
    return result


def _scale(value):
    return 10 ** max(0, -_decimal(value).normalize().as_tuple().exponent)


def _integer(value, scale):
    scaled = _decimal(value) * scale
    if scaled != scaled.to_integral_value() or not -(2**63) <= scaled < 2**63:
        raise ValueError('source decimal cannot be represented exactly as a scaled SQLite INTEGER')
    return int(scaled)


def source_data(directory, roots, stats, verification):
    links, literals = defaultdict(set), defaultdict(set)
    for root in roots:
        for join in root.query.joins:
            links[join.left].add(join.right)
            links[join.right].add(join.left)
        for predicate in root.query.filters:
            links[predicate.column]
            literals[predicate.column].add(predicate.value)
    used = defaultdict(list)
    for col in sorted(links, key=lambda c: (c.table, c.name)):
        used[col.table].append(col)
    rows = {}
    for table, columns in used.items():
        source = directory / f'{table}.csv'
        expected = verification[table]
        if digest(source) != expected['sha256']:
            raise ValueError('source CSV SHA-256 mismatch')
        if re.search(rb'(?:^|[|\r\n])"NULL"(?:[|\r\n]|$)', source.read_bytes()):
            raise ValueError('source dialect has an ambiguous quoted NULL')
        with source.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, delimiter='|', strict=True)
            header = [name.lower() for name in next(reader)]
            if len(header) != len(set(header)):
                raise ValueError('source header contains duplicate names')
            indices = [header.index(col.name.lower()) for col in columns]
            rows[table] = [tuple(None if row[i] == 'NULL' else row[i] for i in indices) for row in reader]
        if len(rows[table]) != expected['rows']:
            raise ValueError('source CSV row count changed')
    unseen = set(links)
    scales = {}
    while unseen:
        stack = [unseen.pop()]
        component = []
        while stack:
            col = stack.pop()
            component.append(col)
            neighbors = links[col] & unseen
            unseen.difference_update(neighbors)
            stack.extend(neighbors)
        hints = {_numeric_hint(stats, col) for col in component} - {None}
        numeric_predicate = any(type(value) in (int, float) for col in component for value in literals[col])
        if len(hints) > 1 or (numeric_predicate and False in hints):
            raise ValueError(f'inconsistent source numeric domain at {component!r}')
        numeric = numeric_predicate or True in hints
        scale = 1 if numeric else None
        if numeric:
            for col in component:
                index = used[col.table].index(col)
                values = (row[index] for row in rows[col.table] if row[index] is not None)
                scale = max(scale, max(map(_scale, values), default=1),
                            max(map(_scale, literals[col]), default=1))
        scales.update((col, scale) for col in component)
    return used, rows, scales


def load_snapshot(cx, sources):
    used, rows, scales = sources
    for table, columns in used.items():
        fields = ', '.join(f'{ident(c.name)} {"TEXT" if scales[c] is None else "INTEGER"}' for c in columns)
        cx.execute(f'CREATE TABLE {ident(table)} ({fields})')
        markers = ','.join('?' for _ in columns)
        cx.executemany(f'INSERT INTO {ident(table)} VALUES ({markers})', (
            tuple(_integer(value, scales[col]) if value is not None and scales[col] is not None else value
                  for col, value in zip(columns, row, strict=True)) for row in rows[table]))
        for idx, col in enumerate(columns):
            cx.execute(f'CREATE INDEX {ident(table + "_wsp_" + str(idx))} ON {ident(table)} ({ident(col.name)})')
    cx.execute('ANALYZE')
    cx.commit()


def _scalar(cx, sql, timeout):
    deadline = monotonic() + timeout
    cx.set_progress_handler(lambda: int(monotonic() >= deadline), 10_000)
    try:
        value, = cx.execute(sql).fetchone()
    except sqlite3.OperationalError as err:
        if str(err) == 'interrupted':
            return None
        raise
    finally:
        cx.set_progress_handler(None, 0)
    if type(value) is not int or value < 0:
        raise ValueError('offline truth must be an exact nonnegative integer')
    return value


def exact_count(cx, query, scales, timeout):
    normalized = Query(query.tables, query.joins, tuple(
        Predicate(p.column, p.op, p.value if scales[p.column] is None else _integer(p.value, scales[p.column]))
        for p in query.filters))
    value = _scalar(cx, render_count_sql(normalized), timeout)
    if value is not None or not normalized.joins:
        return value
    return _scalar(cx, _grouped_sql(normalized), timeout * 2)


def _grouped_sql(query):
    """Compress equal join-key tuples and preserve their exact bag multiplicity."""
    join_columns, filters = defaultdict(set), defaultdict(list)
    for join in query.joins:
        join_columns[join.left.table].add(join.left.name)
        join_columns[join.right.table].add(join.right.name)
    for predicate in query.filters:
        filters[predicate.column.table].append(predicate)
    multiplicity = '__wsp_count_multiplicity'
    if any(multiplicity in names for names in join_columns.values()):
        raise ValueError('input uses the reserved aggregation column name')
    grouped = []
    for table in query.tables:
        fields = ', '.join(ident(column) for column in sorted(join_columns[table]))
        count = render_count_sql(Query((table,), (), tuple(filters[table])))
        select = count.replace('SELECT COUNT(*)', f'SELECT {fields}, COUNT(*) AS {ident(multiplicity)}', 1)
        grouped.append(f'({select} GROUP BY {fields}) AS {ident(table)}')
    weight = ' * '.join(f'{ident(table)}.{ident(multiplicity)}' for table in query.tables)
    condition = ' AND '.join(
        f'{ident(j.left.table)}.{ident(j.left.name)} = {ident(j.right.table)}.{ident(j.right.name)}'
        for j in query.joins)
    return f'SELECT COALESCE(SUM({weight}), 0) FROM {", ".join(grouped)} WHERE {condition}'


def _journal(journal, binding):
    journal.executescript('''
        CREATE TABLE IF NOT EXISTS binding (value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS queries (sql TEXT PRIMARY KEY, truth INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS roots (
            uid TEXT PRIMARY KEY, region TEXT NOT NULL, sql TEXT NOT NULL,
            published_truth INTEGER NOT NULL, published_pg REAL NOT NULL,
            width INTEGER NOT NULL, status TEXT NOT NULL, expected_subqueries INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS subqueries (
            root_uid TEXT NOT NULL, position INTEGER NOT NULL, sql TEXT NOT NULL REFERENCES queries(sql),
            PRIMARY KEY (root_uid, position), FOREIGN KEY (root_uid) REFERENCES roots(uid));
    ''')
    store = json.dumps(binding, sort_keys=True)
    observed = journal.execute('SELECT value FROM binding').fetchall()
    if observed and observed != [(store,)]:
        raise ValueError('existing truth journal belongs to a different source or extraction configuration')
    if not observed:
        journal.execute('INSERT INTO binding VALUES (?)', (store,))
        journal.commit()


def measure(cx, journal, roots, scales, timeout):
    done = set(key for key, in journal.execute("SELECT uid FROM roots WHERE status IN ('complete', 'root_mismatch')"))
    counts = dict(journal.execute('SELECT sql, truth FROM queries'))
    failures = set()

    def count(query, key):
        if key not in counts and key not in failures:
            value = exact_count(cx, query, scales, timeout)
            if value is None:
                failures.add(key)
            else:
                counts[key] = value
                journal.execute('INSERT INTO queries VALUES (?, ?)', (key, value))
        return counts.get(key)

    for i, root in enumerate(roots, 1):
        if root.id in done:
            continue
        children = connected_subqueries(root.query)
        keys = [render_count_sql(query) for query in children]
        with journal:
            observed_root = count(children[-1], keys[-1])
            available = []
            if observed_root is None:
                status = 'root_timeout'
            elif observed_root != root.truth:
                status = 'root_mismatch'
            else:
                for slot, (query, key) in enumerate(zip(children, keys, strict=True)):
                    if count(query, key) is not None:
                        available.append((root.id, slot, key))
                status = 'complete' if len(available) == len(children) else 'child_timeout'
            journal.execute('INSERT INTO roots VALUES (?, ?, ?, ?, ?, ?, ?, ?) '
                            'ON CONFLICT(uid) DO UPDATE SET status=excluded.status', (
                                root.id, root.region, root.sql, root.truth, root.pg,
                                len(root.query.tables), status, len(children)))
            journal.executemany('INSERT OR IGNORE INTO subqueries VALUES (?, ?, ?)', available)
        if i % 100 == 0:
            print(f'Processed {i}/{len(roots)} roots with {len(counts)} resolved unique queries.', flush=True)


def run(args):
    base = args.day1
    database = args.database
    output = base / 'truth-sports'
    output.mkdir(mode=0o700, exist_ok=True)
    source_receipt = base / 'source-tables-verification.json'
    layout_receipt = base / 'pretrain-structural-capacity.json'
    layout = json.loads(layout_receipt.read_text())
    preflight = json.loads((base / 'pretrain-root-preflight.json').read_text())[database]
    verified = json.loads(source_receipt.read_text())
    workload = base / 'input' / f'{database}.sql'
    stats_path = base / 'input' / database
    workload_hash = digest(workload)
    if not verified['matches_stats'] or workload_hash != preflight['workload_sha256']:
        raise ValueError('verified sports inputs do not match the preflight')
    if any(digest(stats_path / name) != value for name, value in preflight['statistics_sha256'].items()):
        raise ValueError('official statistics SHA-256 mismatch')
    stats = DatabaseStats.from_official(stats_path)
    roots = candidate_roots(workload, stats.schema, database, layout['proposed_layout'][database], args.seed)
    if args.limit:
        roots = [root for region in REGIONS[database] for root in [x for x in roots if x.region == region][:args.limit]]
    if not roots:
        raise ValueError('empty candidate corpus')
    binding = dict(database=database, source_sha256=digest(source_receipt), layout_sha256=digest(layout_receipt),
                   workload_sha256=workload_hash, seed=args.seed, limit=args.limit, truth_method=1)
    started = perf_counter()
    with closing(sqlite3.connect(':memory:')) as cx, closing(sqlite3.connect(output / args.journal)) as journal:
        journal.execute('PRAGMA foreign_keys=ON')
        journal.execute('PRAGMA journal_mode=WAL')
        _journal(journal, binding)
        sources = source_data(base / 'source-tables' / database, roots, stats, verified['datasets'][database])
        load_snapshot(cx, sources)
        scales = sources[2]
        del sources
        print(f'{database}: offline source loaded, processing {len(roots)} candidate roots.', flush=True)
        measure(cx, journal, roots, scales, args.timeout)
        by_region = defaultdict(Counter)
        for region, status, n in journal.execute('SELECT region,status,count(*) FROM roots GROUP BY region,status'):
            by_region[region][status] = n
        summary = dict(binding=binding, timeout_seconds=args.timeout, roots=len(roots), regions=by_region,
                       unique_counts=journal.execute('SELECT count(*) FROM queries').fetchone()[0],
                       subquery_references=journal.execute('SELECT count(*) FROM subqueries').fetchone()[0],
                       elapsed_seconds=perf_counter()-started)
        if journal.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise RuntimeError('offline truth journal failed integrity validation')
    receipt = output / (Path(args.journal).stem + '.json')
    temporary = receipt.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    temporary.replace(receipt)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', choices=tuple(REGIONS))
    parser.add_argument('--day1', type=Path, default=Path('../.runtime/wsp-card/day1'))
    parser.add_argument('--timeout', type=float, default=0.35)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, default=0, help='maximum roots per region for an engineering smoke run')
    parser.add_argument('--journal')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.limit < 0:
        parser.error('timeout must be positive and limit nonnegative')
    args.journal = args.journal or f'{args.database}.sqlite'
    if Path(args.journal).name != args.journal:
        parser.error('journal must be a file name within the private output directory')
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
