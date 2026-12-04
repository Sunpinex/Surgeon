"""Bind offline WSP truth to live planner estimates without executing the workload."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import cached_property
import json
from math import isfinite, prod
import os
from pathlib import Path
import sqlite3
from time import perf_counter

import torch

from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.audit_inputs import _select, _semantic_key, parse_subquery
from cardest_doctor.integration.live_audit import local_live_inputs
from price.data import Example
from price.features import featurize
from price.sql import QueryError, parse_sql
from price.stats import DatabaseStats
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.subquery_data import render_count_sql
from tools.wsp_truth import candidate_roots, digest, exact_count, load_snapshot, source_data


class OfflineTruth:
    def __init__(self, base, database, stats, journal, binding):
        self.base, self.database, self.stats, self.binding = base, database, stats, binding
        self.exact = dict(journal.execute('SELECT sql, truth FROM queries'))
        self.source = sqlite3.connect(':memory:')
        self.supplemental = 0

    def close(self):
        self.source.close()

    @cached_property
    def by_semantic_key(self):
        result = {}
        for sql, truth in self.exact.items():
            key = _semantic_key(parse_sql(sql, self.stats.schema))
            if result.setdefault(key, truth) != truth:
                raise ValueError('equivalent offline queries have conflicting truth')
        return result

    @cached_property
    def scales(self):
        receipt = json.loads((self.base / 'pretrain-structural-capacity.json').read_text())
        verified = json.loads((self.base / 'source-tables-verification.json').read_text())
        roots = candidate_roots(self.base / 'input' / f'{self.database}.sql', self.stats.schema,
                                self.database, receipt['proposed_layout'][self.database], self.binding['seed'])
        sources = source_data(self.base / 'source-tables' / self.database, roots, self.stats,
                              verified['datasets'][self.database])
        load_snapshot(self.source, sources)
        return sources[2]

    def get(self, sql, query):
        if sql in self.exact:
            return self.exact[sql]
        key = _semantic_key(query)
        if key not in self.by_semantic_key:
            value = exact_count(self.source, query, self.scales, 1.0)
            if value is None:
                raise TimeoutError('offline native-key truth timed out')
            self.by_semantic_key[key] = value
            self.supplemental += 1
        return self.by_semantic_key[key]


def estimate(cx, query):
    cx.execute('EXPLAIN (FORMAT JSON) ' + _select(query, False))
    plan, = cx.fetchone()
    if isinstance(plan, str):
        plan = json.loads(plan)
    value = plan[0]['Plan']['Plan Rows']
    if type(value) is not int or value < 0:
        raise ValueError('unexpected PostgreSQL plan rows')
    return value


def _store(output, source_binding, args, stats):
    snapshot = args.day1 / 'pg' / f'{args.database}-manifest.json'
    binding = {'source': source_binding, 'planner_snapshot_sha256': digest(snapshot),
               'checkpoint_sha256': digest(args.checkpoint), 'artifact_compat': True, 'bins': stats.bins}
    output.executescript('''
        CREATE TABLE IF NOT EXISTS binding (value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS roots (
            uid TEXT PRIMARY KEY, region TEXT NOT NULL, sql TEXT NOT NULL, status TEXT NOT NULL,
            root_key TEXT, native_json TEXT, logical_json TEXT);
        CREATE TABLE IF NOT EXISTS predictions (
            sql TEXT PRIMARY KEY, truth INTEGER NOT NULL, pg_rows INTEGER NOT NULL,
            prediction REAL NOT NULL, upper_bound TEXT NOT NULL, numeric_ok INTEGER NOT NULL);
    ''')
    encoded = json.dumps(binding, sort_keys=True)
    old = output.execute('SELECT value FROM binding').fetchall()
    if old and old != [(encoded,)]:
        raise ValueError('prepared journal was bound to a different snapshot or model')
    if not old:
        output.execute('INSERT INTO binding VALUES (?)', (encoded,))
    output.commit()
    return binding


def prepare(args, source, output, stats, adapter, truth):
    cache = dict(output.execute('SELECT sql,numeric_ok FROM predictions'))
    parser_schema = stats.schema
    invalid = set()
    pending = {}
    writes = []
    completed = {key for key, in output.execute('SELECT uid FROM roots')}
    results = Counter()

    def add(planner, sql, query):
        if sql in cache or sql in pending:
            return
        if sql in invalid:
            raise QueryError('cached input feature rejection')
        try:
            features = featurize(stats, query, artifact_compat=True)
        except (ValueError, KeyError):
            invalid.add(sql)
            raise QueryError('input statistics do not encode the subquery') from None
        exact = truth.get(sql, query)
        pg = estimate(planner, query)
        bound = prod(stats.sizes[table] for table in query.tables)
        pending[sql] = (exact, Example(features, pg), bound)

    def flush():
        with output:
            tokens = list(pending.items())
            for start in range(0, len(tokens), 96):
                batch = tokens[start:start + 96]
                for (sql, (exact, example, bound)), cardinality in zip(batch, adapter.predict_cardinalities(
                    [entry[1][1] for entry in batch]), strict=True):
                    card = float(cardinality)
                    ok = int(isfinite(card) and 0 <= card <= bound and 0 <= exact <= bound)
                    output.execute('INSERT INTO predictions VALUES (?,?,?,?,?,?)',
                                   (sql, exact, int(example.pg_estimate), card, str(bound), ok))
                    cache[sql] = ok
            for uid, region, sql, status, root_key, native, logical in writes:
                if status == 'prepared' and not all(cache[key] for key in native.values()):
                    status = 'native_numeric_rejected'
                if status == 'prepared' and not all(cache[key] for key in logical):
                    status = 'logical_numeric_rejected'
                results[status] += 1
                native_text = json.dumps(native, separators=(',', ':')) if native is not None else None
                logical_text = json.dumps(logical, separators=(',', ':')) if logical is not None else None
                output.execute('INSERT INTO roots VALUES (?,?,?,?,?,?,?)', (
                    uid, region, sql, status, root_key, native_text, logical_text))
        pending.clear()
        writes.clear()

    region_to_count = Counter()
    rows = source.execute("SELECT uid,region,sql,published_truth FROM roots WHERE status='complete' ORDER BY rowid")
    with local_live_inputs(timeout_ms=4500) as (config, backend), closing(PilotClient(config)) as client:
        with backend.planner.cursor() as planner:
            planner.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            planner.execute("SELECT current_setting('data_directory'), current_setting('default_transaction_read_only')")
            cluster, read_only = planner.fetchone()
            if Path(cluster).resolve() != (args.day1 / 'pg' / 'data').resolve() or read_only != 'on':
                raise ValueError('planner must use the read-only day 1 snapshot cluster')
            planner.execute("SET LOCAL statement_timeout='4500ms'")
            for i, (uid, region, sql, published_truth) in enumerate(rows, 1):
                if uid in completed or (args.region and region not in args.region):
                    continue
                if args.limit and region_to_count[region] >= args.limit:
                    continue
                region_to_count[region] += 1
                root_key = native = logical = None
                status = 'prepared'
                try:
                    root = parse_sql(sql, parser_schema)
                    original_root = _semantic_key(root)
                    native = {}
                    for key in client.discover(sql):
                        native_query = parse_subquery(key, parser_schema)
                        if _semantic_key(native_query) == original_root:
                            if root_key is not None:
                                raise QueryError('ambiguous native root identity')
                            root_key = key
                            native[key] = sql
                            add(planner, sql, root)
                            if truth.get(sql, root) != published_truth:
                                raise ValueError('native root count disagrees with the pinned label')
                        else:
                            normalized = render_count_sql(native_query)
                            native[key] = normalized
                            add(planner, normalized, native_query)
                    if root_key is None:
                        raise QueryError('native planner did not identify the root')
                    logical = [child for child, in source.execute(
                        'SELECT sql FROM subqueries WHERE root_uid=? ORDER BY position', (uid,))]
                    if not logical:
                        raise ValueError('complete truth journal lacks logical subqueries')
                    for child in logical:
                        add(planner, child, parse_sql(child, parser_schema))
                except QueryError:
                    status = 'native_parse_or_encoding_rejected'
                except TimeoutError:
                    status = 'offline_native_key_timed_out'
                writes.append((uid, region, sql, status, root_key, native, logical))
                if len(writes) >= 8:
                    flush()
                if i % 100 == 0:
                    print(f'{args.database}: visited {i} complete offline roots, {sum(results.values())} new planner records.', flush=True)
            flush()
    return results


def run(args):
    base = args.day1.resolve()
    args.day1 = base
    stats_location = base / 'input' / args.database
    preflight = json.loads((base / 'pretrain-root-preflight.json').read_text())
    if digest(args.checkpoint) != preflight['checkpoint_sha256'] or any(
            digest(stats_location / name) != value for name, value in preflight[args.database]['statistics_sha256'].items()):
        raise ValueError('planner input checkpoint or feature statistics changed')
    stats = DatabaseStats.from_official(stats_location)
    torch.set_num_threads(args.threads)
    adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
    root = base / 'truth-sports'
    src = root / args.truth_journal
    target = root / args.prepared_journal
    if not src.is_file() or src == target or src.resolve() == target.resolve():
        raise FileNotFoundError('an existing separate offline truth journal is required')
    started = perf_counter()
    with closing(sqlite3.connect(src.as_uri() + '?mode=ro', uri=True)) as source, closing(sqlite3.connect(target)) as output:
        source_binding = json.loads(source.execute('SELECT value FROM binding').fetchone()[0])
        if (source_binding['database'] != args.database
                or source_binding['workload_sha256'] != preflight[args.database]['workload_sha256']
                or source_binding['source_sha256'] != digest(base / 'source-tables-verification.json')
                or source_binding['layout_sha256'] != digest(base / 'pretrain-structural-capacity.json')):
            raise ValueError('offline truth journal source hashes do not match')
        output.execute('PRAGMA journal_mode=WAL')
        binding = _store(output, source_binding, args, stats)
        with closing(OfflineTruth(base, args.database, stats, source, source_binding)) as truth:
            prepare(args, source, output, stats, adapter, truth)
            tallies = defaultdict(dict)
            for region, status, n in output.execute('SELECT region,status,count(*) FROM roots GROUP BY region,status'):
                tallies[region][status] = n
            receipt = {'binding': binding, 'regions': tallies, 'supplemental_offline_truth_in_run': truth.supplemental,
                       'feature_predictions': output.execute('SELECT count(*) FROM predictions').fetchone()[0],
                       'invalid_feature_predictions': output.execute('SELECT count(*) FROM predictions WHERE NOT numeric_ok').fetchone()[0],
                       'elapsed_seconds': perf_counter() - started}
    path = target.with_suffix('.json')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)
    print(json.dumps(receipt, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', choices=['baseball','hockey'])
    parser.add_argument('--day1', type=Path, default=Path('../.runtime/wsp-card/day1'))
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/official/results/model_params.pth'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--truth-journal')
    parser.add_argument('--prepared-journal')
    parser.add_argument('--region', action='append')
    parser.add_argument('--limit', type=int, default=0, help='new roots per region in this execution, 0 means all')
    args = parser.parse_args()
    if args.threads < 1 or args.limit < 0:
        parser.error('threads must be positive and limit nonnegative')
    if os.environ.get('PGDATABASE') != args.database:
        parser.error('PGDATABASE must identify the requested verified local snapshot')
    args.truth_journal = args.truth_journal or f'{args.database}.sqlite'
    args.prepared_journal = args.prepared_journal or f'{args.database}-prepared.sqlite'
    if any(Path(name).name != name for name in (args.truth_journal, args.prepared_journal)):
        parser.error('journal paths must be names within the private output directory')
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
