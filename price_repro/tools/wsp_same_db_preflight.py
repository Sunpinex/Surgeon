"""Check same-database split capacity and register a label-free TPC-DS V7 preflight."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import torch

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import Column, Join, Predicate, Query, QueryError, parse_sql
from price.stats import DatabaseStats
from tools import wsp_day6_holdout as holdout
from wsp_card.core.subquery_data import render_count_sql
from wsp_card.runs import gate1_data

PROJECT = Path(__file__).resolve().parents[2]
QUOTAS = {'support': 600, 'val_judge': 600, 'new_frozen_test': 600, 'golden': 500}
CHECKPOINT = PROJECT / 'price_repro/artifacts/official/results/model_params.pth'
WEIGHT_SHA = '4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92'
DAY6_SHA = 'c287bc76b9f39d941494816968f32630b8180d85e34076a55f826218e0cd1454'
PREVIOUS_REGISTRATION = '83c64deb5a7acb7e7c100c1b05779c095fb29b17ac028546cc4768e4e45e3570'
RUNTIME = PROJECT / '.runtime/wsp-card'
# Choose tables from the physical FK schema before drawing queries. The last edge
# in each deep role is included on alternate draws (five or six base tables).
ROLE_DESIGN = {
    'support': ('catalog_returns', 'cr_order_number', 'cr_return_quantity',
                ('call_center', 'catalog_page', 'ship_mode', 'warehouse', 'reason')),
    'val_judge': ('store_returns', 'sr_ticket_number', 'sr_return_quantity',
                  ('store', 'customer', 'customer_address', 'household_demographics', 'income_band')),
    'new_frozen_test': ('web_returns', 'wr_order_number', 'wr_return_quantity',
                        ('web_page', 'item', 'date_dim', 'time_dim', 'customer_demographics')),
    'golden': ('store_sales', 'ss_ticket_number', 'ss_quantity', ('promotion',)),
}


def scan_workload(path):
    counts, seen = Counter(), set()
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            try:
                query = parse_sql(line.partition('||')[0].strip())
            except QueryError:
                continue
            key = _semantic_key(query)
            if key not in seen:
                seen.add(key)
                counts[tuple(sorted(query.tables))] += 1
    return counts


def _width(role, tables):
    return len(tables) >= 2 if role == 'golden' else 5 <= len(tables) <= 7


def allocate_regions(counts, forbidden, quotas, *, frozen_exclusions=()):
    """Find a feasible assignment with exclusive base tables (including singleton subgraphs)."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    if set(quotas) != set(QUOTAS) or any(type(v) is not int or v < 1 for v in quotas.values()):
        raise ValueError('four positive integer role quotas are required')
    if any(type(n) is not int or n < 0 or len(set(t)) != len(t) for t, n in counts.items()):
        raise ValueError('invalid table set or root multiplicity')
    candidates = {}
    for role in quotas:
        excluded = set(forbidden) | (set(frozen_exclusions) if role == 'new_frozen_test' else set())
        candidates[role] = {t: n for t, n in counts.items() if n and _width(role, t) and excluded.isdisjoint(t)}
        if sum(candidates[role].values()) < quotas[role]:
            return None
    tables = sorted({t for group in candidates.values() for root in group for t in root})
    if len(tables) < 17:  # three five-table roles, plus a multitable Golden
        return None
    # x(r,t) grants one role exclusive use of table t. y(r,s) counts roots
    # on table-set s only if every table in s was granted to that same role.
    x = {(r, t): i for i, (r, t) in enumerate(itertools.product(quotas, tables))}
    y = {(r, s): i for i, (r, s) in enumerate(((r, s) for r in quotas for s in candidates[r]), len(x))}
    rows, cols, values, lower, upper = [], [], [], [], []

    def constraint(coefficients, low, high):
        for column, value in coefficients:
            rows.append(len(lower))
            cols.append(column)
            values.append(value)
        lower.append(low)
        upper.append(high)

    for t in tables:
        constraint(((x[r, t], 1) for r in quotas), 0, 1)
    for (r, s), index in y.items():
        constraint([(index, len(s)), *((x[r, t], -1) for t in s)], -np.inf, 0)
    for r in quotas:
        constraint(((y[r, s], n) for s, n in candidates[r].items()), quotas[r], np.inf)
    width = len(x) + len(y)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), width)).tocsc()
    result = milp(np.zeros(width), integrality=np.ones(width), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper))
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError('table allocation solver did not return a capacity verdict')
    regions = {r: tuple(t for t in tables if result.x[x[r, t]] > .5) for r in quotas}
    for role, region in regions.items():
        if sum(n for t, n in candidates[role].items() if set(t) <= set(region)) < quotas[role]:
            raise RuntimeError('solver witness failed exact integer quota verification')
    if any(set(a) & set(b) for a, b in itertools.combinations(regions.values(), 2)):
        raise RuntimeError('solver witness reuses a singleton')
    return regions


def _json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=gate1_data._object)


def _save(path, result):
    """Publish a complete JSON receipt exclusively, including under concurrent retries."""
    from tempfile import NamedTemporaryFile
    path = Path(path)
    payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with NamedTemporaryFile(dir=path.parent, prefix='.preflight-') as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    return sha256(payload).hexdigest()


def inventory():
    day1 = RUNTIME / 'day1'
    gate1_data._check(CHECKPOINT, WEIGHT_SHA)
    formal, signed, day1_pin, cert = gate1_data._manifest(day1, CHECKPOINT, None)
    capacity_path = day1 / 'pg/shared-pg-singleton-capacity.json'
    gate1_data._check(capacity_path, signed['input_receipts']['sports_capacity_sha256'])
    structural = day1 / 'pretrain-structural-capacity.json'
    gate1_data._check(structural, _json(capacity_path)['structural_layout_sha256'])
    source = _json(structural)
    five, _ = holdout._verified(RUNTIME / 'day6/baseball-five-holdout-r1', 'preregistration', cert, PREVIOUS_REGISTRATION)
    gate1_data._check(RUNTIME / 'day6/balanced-v7-five-r1/precommit.json', DAY6_SHA)
    if five['bindings']['original_roles_manifest_sha256'] != day1_pin or five['sampling']['database'] != 'baseball':
        raise ValueError('historical registration does not bind the signed Day 1 roles')
    retired = set(source['proposed_layout']['baseball']['B']['tables']) | set(five['sampling']['tables'])
    development = defaultdict(set)
    for role in ('support', 'val_judge', 'golden'):
        with gate1_data._role_db(formal, signed, role) as connection:
            sql = """SELECT DISTINCT database, json_extract(join_subgraph_sig,'$[1][0]') FROM members
                     WHERE json_array_length(join_subgraph_sig,'$[1]')=1"""
            for database, table in connection.execute(sql):
                development[database].add(table)
    stats = gate1_data._stats(day1, signed, ('baseball', 'hockey', 'imdb'))
    entries = {}
    for db, db_stats in stats.items():
        if db == 'imdb':
            published = _json(day1 / 'source-capacity.json')
            path = PROJECT / 'price_repro' / published['source']
            imdb_audit = day1 / 'truth-imdb/shared-pg-native-capacity.json'
            gate1_data._check(imdb_audit, signed['input_receipts']['imdb_finetune_candidate_capacity_sha256'])
            imdb_binding = _json(imdb_audit)
            physical_file = PROJECT / '.runtime/imdb_csv/manifest.json'
            gate1_data._check(physical_file, imdb_binding['offline_truth_snapshot_sha256'])
            physical = set(_json(physical_file)['table_counts'])
            source_pin = imdb_binding['source_workload_sha256']
        else:
            path = day1 / 'input' / (db + '.sql')
            physical = {p.stem for p in (day1 / 'source-tables' / db).glob('*.csv')}
            source_pin = source['sources'][db]['sha256']
        gate1_data._check(path, source_pin)
        counts = scan_workload(path)
        blocked = retired if db == 'baseball' else set()
        freshtables = physical - blocked - development[db]
        entries[db] = {'physical_tables': sorted(physical), 'historical_frozen_exclusion': sorted(blocked),
                       'historical_development_tables': sorted(development[db]),
                       'eligible_new_frozen_tables': sorted(freshtables), 'public_workload_sha256': source_pin,
                       'public_unique_5_to_7': sum(n for t, n in counts.items() if 5 <= len(t) <= 7),
                       'price_fanout_edges_in_new_frozen_tables': sum(a.table in freshtables and b.table in freshtables
                                                                     for a, b in db_stats.fanouts),
                       'public_workload_allocation': allocate_regions(counts, blocked | ({t for root in counts for t in root} - physical),
                                                                     QUOTAS, frozen_exclusions=development[db])}
    return {'day1_manifest_sha256': day1_pin, 'five_table_registration_sha256': PREVIOUS_REGISTRATION,
            'day6_precommit_sha256': DAY6_SHA, 'same_db_quotas': QUOTAS, 'snapshots': entries,
            'baseball_policy': 'The public reservation of all nine historical B tables is excluded in full.'}


def register(inventory_path, stats_dir, runtime):
    """Pin structural evidence and the sampling rule before any candidate inference."""
    stats_dir, runtime = Path(stats_dir).resolve(), Path(runtime).resolve()
    stats = _json(stats_dir / 'receipt.json')
    provision = _json(runtime / 'provision_receipt.json')
    if (stats['database'] != 'TPC-DS SF1' or provision['database'] != 'tpcds' or provision['sf'] != 1
            or stats['bins'] != 40 or provision['benchmark_tables'] != 24
            or provision['engine_manifest_sha256'] != holdout.ENGINE):
        raise ValueError('expected independently provisioned SF1 tables and PRICE 40-bin statistics on V7')
    gate1_data._check(CHECKPOINT, WEIGHT_SHA)
    gate1_data._check(stats_dir / 'stats.json', stats['stats_sha256'])
    gate1_data._check(stats_dir / 'build_stats.py', stats['generator_sha256'])
    for file, pin in {**provision['source_pins'], **provision['binary_sha256']}.items():
        gate1_data._check(Path(file), pin)
    for table, entry in provision['files'].items():
        other = stats['source_file_manifest'][table]
        if any(entry[k] != other[k] for k in ('sha256', 'rows', 'bytes')):
            raise ValueError('statistics and PG were built from different source bytes')
        gate1_data._check(Path(stats['source_directory']) / 'data' / (table + '.dat'), entry['sha256'])
    regions, roles = set(), {}
    for role, (fact, anchor, amount, targets) in ROLE_DESIGN.items():
        edges = stats['role_joins'][role]
        names = {fact, *targets}
        if (regions & names or sorted(e['to'][0] for e in edges) != sorted(targets)
                or {t for e in edges for t, _ in (e['from'], e['to'])} != names):
            raise ValueError('planned FK roles overlap or differ from the source statistics')
        regions.update(names)
        by_target = {e['to'][0]: e for e in edges}
        roles[role] = {'tables': sorted(names), 'fact': fact, 'edges': [by_target[t] for t in targets],
                       'anchor': anchor, 'quantity': amount, 'ranges': {col: stats['column_ranges'][fact][col]
                                                                       for col in (anchor, amount)},
                       'quota': QUOTAS[role], 'maximum_draws': QUOTAS[role] * 3 // 2}
    source_files = [Path(__file__)]
    previous = _json(RUNTIME / 'day6/balanced-v7-five-r1/precommit.json')
    for relative, pin in previous['sources'].items():
        gate1_data._check(PROJECT / 'price_repro' / relative, pin)
    old = _json(inventory_path)
    if (old != inventory() or set(old['snapshots']) != {'baseball', 'imdb', 'hockey'} or old['day6_precommit_sha256'] != DAY6_SHA
            or any(db['public_workload_allocation'] is not None for db in old['snapshots'].values())):
        raise ValueError('local inventory does not establish the prior eligibility check')
    files = [Path(inventory_path), stats_dir / 'receipt.json', stats_dir / 'stats.json',
             runtime / 'provision_receipt.json', Path(provision['engine_manifest']), *source_files]
    return {'schema': 1, 'scope': 'prospective infrastructure qualification without truth or model editing',
            'roles': roles, 'database': 'tpcds', 'quota_counts_only_both_root_and_distinct_child': True,
            'seed': 20261204, 'batch': 16, 'selection': 'first qualifying pairs in draw order; Golden root only',
            'predicates': 'odd integer fact ticket/order threshold sampled without replacement and fact quantity threshold; alternate 5/6 tables for deep roles',
            'formal_exclusion': 'reserve even ticket/order thresholds or separate structures for a later preregistered experiment',
            'golden_scope': '500 same-database roots; baseline-normal band and 200 cross-domain controls belong to the later experiment',
            'protocol': 'PRICE chooses the plan; standalone PG estimates are the recost vector; no true-cost or Q/P-error measured',
            'engine_sha256': holdout.ENGINE, 'checkpoint_sha256': WEIGHT_SHA, 'prior_sources_manifest_sha256': DAY6_SHA,
            'inputs': {str(p.resolve()): gate1_data._digest(p) for p in files}, 'runtime': str(runtime),
            'statistics': str(stats_dir / 'stats.json')}


def draws(plan, role):
    spec = plan['roles'][role]
    rng = random.Random(int.from_bytes(sha256(f"same-db-preflight:{plan['seed']}:{role}".encode()).digest(), 'big'))
    fact = spec['fact']
    anchor = spec['ranges'][spec['anchor']]
    amount = spec['ranges'][spec['quantity']]
    anchors = rng.sample(range(int(anchor['min']) | 1, int(anchor['max']) + 1, 2), spec['maximum_draws'])
    for i, threshold in enumerate(anchors):
        edges = spec['edges'] if role == 'golden' or i % 2 else spec['edges'][:-1]
        joins = tuple(Join(Column(*e['from']), Column(*e['to'])) for e in edges)
        tables = tuple(sorted({c.table for j in joins for c in (j.left, j.right)}))
        if not _width(role, tables):
            raise ValueError('generated root width outside registration')
        predicates = (Predicate(Column(fact, spec['anchor']), rng.choice(('<=', '>=')), threshold),
                      Predicate(Column(fact, spec['quantity']), rng.choice(('<=', '>=')),
                                rng.randint(int(amount['min']), int(amount['max']))))
        yield f'{role}-{i:04d}', render_count_sql(Query(tables, joins, predicates))

@torch.no_grad()
def qualify_native_protocol(client, stats, adapter, roots, *, database, engine_sha256, data_directory, golden=False):
    """Privately test fixed-plan V7 replay on one preregistered role, without labels.

    The caller authenticates the database snapshot, statistics and original checkpoint
    and supplies (parent ID, SQL) in registered order. PG standalone estimates are the
    common recost vector. This check never measures true-cost, Q-error or P-error.
    Only aggregate counts may leave the trusted caller.
    """
    from functools import lru_cache
    from math import isfinite, prod
    from pathlib import Path

    from cardest_doctor.framework.pg_audit import AuditError, METHOD_V7, _audit_row, digest, native_replay_method
    from cardest_doctor.framework.pilot_client import PilotClient
    from cardest_doctor.integration.audit_inputs import _semantic_key
    from price.data import Example
    from price.features import featurize
    from price.sql import QueryError, parse_sql
    from price.stats import DatabaseStats
    from tools.wsp_day6_holdout import _native
    from tools.wsp_prepare import estimate
    from wsp_card.adapters import PRICEAdapter, aligned_price_features
    from wsp_card.core.subquery_data import connected_subqueries, render_count_sql

    if type(client) is not PilotClient or type(stats) is not DatabaseStats or type(adapter) is not PRICEAdapter:
        raise ValueError('the prospective protocol requires native PostgreSQL and PRICE inputs')
    if (native_replay_method(client.deployment) != METHOD_V7
            or client.deployment.get('deployment_manifest_sha256') != engine_sha256
            or client.deployment.get('preserve_hash_mem') is not True):
        raise ValueError('native PostgreSQL build differs from the registered V7 engine')
    client.cursor.execute("SELECT current_database(), current_setting('data_directory'), "
                          "current_setting('server_version_num'), current_setting('transaction_read_only'), "
                          "current_setting('transaction_isolation'), current_setting('standard_conforming_strings')")
    db, cluster, version, readonly, isolation, strings = client.cursor.fetchone()
    if ((db, version, readonly, isolation, strings) != (database, '130001', 'on', 'repeatable read', 'on')
            or Path(cluster).resolve(strict=True) != Path(data_directory).resolve(strict=True)):
        raise ValueError('native endpoint differs from its registered read-only V7 route')

    roots = tuple(roots)
    if (not roots or any(not isinstance(uid, str) or not uid for uid, _ in roots)
            or len({uid for uid, _ in roots}) != len(roots)):
        raise ValueError('registered cohort requires unique parent identifiers')
    queries = [parse_sql(sql, stats.schema) for _, sql in roots]
    if len({_semantic_key(query) for query in queries}) != len(queries):
        raise ValueError('duplicate logical roots in registered cohort')
    children, seen = [], set()
    for query in queries:
        child_sql = None
        if not golden:
            proper = (q for q in connected_subqueries(query) if 2 <= len(q.tables) < len(query.tables))
            for child in sorted(proper, key=lambda q: (-len(q.tables), render_count_sql(q))):
                key = _semantic_key(child)
                if key not in seen:
                    seen.add(key)
                    child_sql = render_count_sql(child)
                    break
        children.append(child_sql)

    @lru_cache(maxsize=16384)
    def features_for(sql):
        query = parse_sql(sql, stats.schema)
        if len(query.tables) == 1:
            return None  # Shared PG singleton policy
        features = featurize(stats, query, artifact_compat=True)
        # Verify finite float32 tokens and native group widths before counting a row.
        aligned_price_features(query, Example(features, 0), bins=stats.bins, artifact_compat=True)
        return features

    vector_entries = {}

    def replay(query):
        sql = render_count_sql(query)  # SQL sent to the server is reconstructed from the supported AST.
        try:
            for logical in connected_subqueries(query):
                features_for(render_count_sql(logical))
        except (ValueError, KeyError):
            return 'unsupported_price_features'
        try:
            root_key, descriptors = _native(client, sql, query, stats.schema)
        except QueryError:
            return 'unsupported_native'
        missing = sorted(set(descriptors.values()) - vector_entries.keys())
        examples, pending = [], []
        for member_sql in missing:
            member = parse_sql(member_sql, stats.schema)
            try:
                features = features_for(member_sql)
            except (ValueError, KeyError):
                return 'unsupported_price_features'
            pg_rows = estimate(client.cursor, member)
            upper = prod(stats.sizes[t] for t in member.tables)
            if features is None:
                vector_entries[member_sql] = (pg_rows, pg_rows, upper)
            else:
                examples.append(Example(features, pg_rows))
                pending.append((member_sql, pg_rows, upper))
        if examples:
            try:
                predictions = adapter.predict_cardinalities(examples)
            except ValueError as exc:
                if str(exc) != 'PRICE produced a nonfinite cardinality':
                    raise
                # The decoder refuses the entire batch. Isolate just the nonfinite
                # member so cached healthy keys are not counted as failures.
                predictions = []
                for example in examples:
                    try:
                        value, = adapter.predict_cardinalities([example])
                    except ValueError as single_error:
                        if str(single_error) != 'PRICE produced a nonfinite cardinality':
                            raise
                        value = float('nan')
                    predictions.append(value)
            for (member_sql, pg_rows, upper), predicted in zip(pending, predictions, strict=True):
                vector_entries[member_sql] = (float(predicted), pg_rows, upper)
        selected, recost = {}, {}
        for raw_key, member_sql in descriptors.items():
            price, pg, upper = vector_entries[member_sql]
            if not isfinite(price) or not 0 <= price <= upper:
                return 'unbounded_baseline'
            selected[raw_key], recost[raw_key] = price, pg

        # The low-level validator names the common recost vector "truth". Here it
        # is expressly a PG-estimate probe, and no error metric is computed.
        cards = {'root_key': root_key, 'baseline': selected, 'candidate': selected, 'truth': recost}
        row = {label: cards[label][root_key] for label in ('baseline', 'candidate', 'truth')}
        try:
            chosen = client.measure(sql, selected, recost)
            reference = chosen if digest(selected) == digest(recost) else client.measure(sql, recost, recost)
            _audit_row(row, {'subqueries': list(descriptors), 'cards': cards, 'plans': {
                'baseline': chosen, 'candidate': chosen, 'truth': reference}}, method=METHOD_V7)
        except AuditError as exc:
            if str(exc) == 'all fixed-plan attempts changed the selected physical plan':
                return 'native_replay_refused'
            raise
        except ValueError as exc:
            if str(exc).startswith('cannot fix physical operator '):
                return 'unsupported_native_operator'
            raise
        return 'replayed'

    results = []
    for (uid, _), query, child_sql in zip(roots, queries, children, strict=True):
        root = replay(query)
        if child_sql is None:
            child = 'not_required' if golden else 'no_distinct_proper_child'
        else:
            child = replay(parse_sql(child_sql, stats.schema))
        results.append(dict(uid=uid, root=root, child=child, child_sql=child_sql))
    return results


def _load_registration(path, pin):
    gate1_data._check(Path(path), pin)
    plan = _json(path)
    if (plan['schema'] != 1 or set(plan['roles']) != set(QUOTAS) or plan['engine_sha256'] != holdout.ENGINE
            or plan['checkpoint_sha256'] != WEIGHT_SHA or plan['prior_sources_manifest_sha256'] != DAY6_SHA):
        raise ValueError('unexpected preflight registration')
    for file, digest in plan['inputs'].items():
        gate1_data._check(Path(file), digest)
    gate1_data._check(CHECKPOINT, WEIGHT_SHA)
    manifest_path = RUNTIME / 'day6/balanced-v7-five-r1/precommit.json'
    gate1_data._check(manifest_path, DAY6_SHA)
    for relative, digest in _json(manifest_path)['sources'].items():
        gate1_data._check(PROJECT / 'price_repro' / relative, digest)
    return plan


def _check_live(client, provision, runtime):
    from psycopg2 import sql
    with (runtime / 'data/global/pg_control').open('rb') as stream:
        system_identifier = int.from_bytes(stream.read(8), sys.byteorder)
    if str(system_identifier) != str(provision['system_identifier']):
        raise ValueError('registered PostgreSQL system identifier differs')
    for filename, digest in provision['configuration'].items():
        gate1_data._check(runtime / 'data' / filename, digest)
    client.cursor.execute("SELECT current_user, current_setting('default_transaction_read_only'), "
                          "current_setting('transaction_read_only'), current_setting('listen_addresses')")
    if client.cursor.fetchone() != (provision['config']['db_user'], 'on', 'on', ''):
        raise ValueError('reader role or read-only local deployment mismatch')
    for table, info in provision['files'].items():
        client.cursor.execute(sql.SQL('SELECT count(*) FROM public.{}').format(sql.Identifier(table)))
        if client.cursor.fetchone()[0] != info['rows']:
            raise ValueError('live physical table count differs from registered source')


def _counts(rows, golden):
    return {'rows': len(rows), 'root': dict(Counter(r['root'] for r in rows)),
            'child': dict(Counter(r['child'] for r in rows)),
            'qualified': sum(r['root'] == 'replayed' and (golden or r['child'] == 'replayed') for r in rows)}


def _combine(parts):
    return {'rows': sum(p['rows'] for p in parts), 'qualified': sum(p['qualified'] for p in parts),
            **{k: dict(sum((Counter(p[k]) for p in parts), Counter())) for k in ('root', 'child')}}



def _outcomes(rows):
    joint = Counter((row['root'], row['child']) for row in rows)
    return [[root, child, count] for (root, child), count in sorted(joint.items())]


def _validate_batch(payload, *, golden, expected_rows, remaining):
    """Recompute paired success from joint statuses without retaining any query details."""
    statuses = {'replayed', 'unsupported_native', 'unsupported_price_features', 'unbounded_baseline',
                'unsupported_native_operator', 'native_replay_refused'}
    child_statuses = {'not_required'} if golden else statuses | {'no_distinct_proper_child'}
    if remaining < 1 or set(payload['outcomes']) != {'selected', 'tail'}:
        raise ValueError('unexpected batch after quota or missing paired outcomes')
    segments = {}
    for name, outcomes in payload['outcomes'].items():
        roots, children = Counter(), Counter()
        qualified = 0
        seen = set()
        for root, child, count in outcomes:
            if (root not in statuses or child not in child_statuses or (root, child) in seen or
                    type(count) is not int or not 1 <= count <= expected_rows):
                raise ValueError('invalid paired outcome')
            seen.add((root, child))
            roots[root] += count
            children[child] += count
            if root == 'replayed' and (golden or child == 'replayed'):
                qualified += count
        segments[name] = {'rows': sum(roots.values()), 'root': dict(roots), 'child': dict(children),
                          'qualified': qualified}
    selected = segments['selected']
    measured = _combine(segments.values())
    if (selected != payload['selected'] or measured != payload['measured'] or measured['rows'] != expected_rows
            or selected['rows'] < 1 or selected['qualified'] > remaining
            or (segments['tail']['rows'] and selected['qualified'] != remaining)):
        raise ValueError('paired evidence does not reproduce the selected prefix, measured totals or quota')

def run_role(path, pin, role, output):
    """Use only aggregate, registration-bound progress; each completed batch is atomic."""
    from cardest_doctor.framework.pilot_client import PilotClient
    from wsp_card.adapters import PRICEAdapter
    import fcntl

    plan = _load_registration(path, pin)
    runtime = Path(plan['runtime'])
    provision = _json(runtime / 'provision_receipt.json')
    os.environ['DOCTOR_PG_ENGINE_MANIFEST'] = provision['engine_manifest']
    os.environ['PGPASSFILE'] = str(runtime / 'unused-password-file')
    stats = DatabaseStats.load(plan['statistics'])
    torch.set_num_threads(1)
    adapter = PRICEAdapter.from_checkpoint(CHECKPOINT, device='cpu')
    config = SimpleNamespace(**provision['config'], db_user_pwd='', timeout_ms=120000)
    output.mkdir(mode=0o700, exist_ok=True)
    spec = plan['roles'][role]
    roots = list(draws(plan, role))
    parts, pins = [], {}
    batch = plan['batch']
    with (output / (role+'.lock')).open('a') as lock, closing(PilotClient(config)) as client:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_live(client, provision, runtime)
        for start in range(0, len(roots), batch):
            part = output / f'{role}-{start:04d}.json'
            group = roots[start:start+batch]
            draw_pin = sha256(json.dumps(group, separators=(',', ':')).encode()).hexdigest()
            binding = {'registration_sha256': pin, 'role': role, 'first_index': start, 'draws_sha256': draw_pin}
            needed = spec['quota'] - sum(p['selected']['qualified'] for p in parts)
            if part.exists():
                payload = _json(part)
                if payload['binding'] != binding:
                    raise ValueError('earlier batch has a different registration or draw order')
            else:
                rows = qualify_native_protocol(client, stats, adapter, group, database=plan['database'],
                                               engine_sha256=plan['engine_sha256'], data_directory=runtime/'data',
                                               golden=role == 'golden')
                if [r['uid'] for r in rows] != [uid for uid, _ in group]:
                    raise ValueError('native results lost their registered order')
                for (_, root_sql), result in zip(group, rows, strict=True):
                    if result['child_sql']:
                        root, child = parse_sql(root_sql), parse_sql(result['child_sql'])
                        anchor = Column(spec['fact'], spec['anchor'])
                        if not (set(child.tables) < set(root.tables) and len(child.tables) >= 2 and
                                any(p.column == anchor and p in child.filters for p in root.filters)):
                            raise ValueError('a standalone child lost its unique registered fact predicate')
                # Record all queries actually run, even in the final partially used batch.
                end, accepted = 0, 0
                for row in rows:
                    end += 1
                    accepted += row['root'] == 'replayed' and (role == 'golden' or row['child'] == 'replayed')
                    if accepted == needed:
                        break
                payload = {'binding': binding, 'measured': _counts(rows, role == 'golden'),
                           'selected': _counts(rows[:end], role == 'golden'),
                           'outcomes': {'selected': _outcomes(rows[:end]), 'tail': _outcomes(rows[end:])}}
            _validate_batch(payload, golden=role == 'golden', expected_rows=len(group), remaining=needed)
            if not part.exists():
                _save(part, payload)
            parts.append(payload)
            pins[part.name] = gate1_data._digest(part)
            if sum(p['selected']['qualified'] for p in parts) >= spec['quota']:
                break
    selected = _combine([p['selected'] for p in parts])
    measured = _combine([p['measured'] for p in parts])
    receipt = {'registration_sha256': pin, 'role': role, 'quota': spec['quota'], 'quota_met': selected['qualified'] == spec['quota'],
               'selected_in_registration_order': selected, 'measured_including_batch_tail': measured, 'batches': pins}
    final = output / (role+'.json')
    if final.exists():
        if _json(final) != receipt:
            raise ValueError('persisted role receipt differs from batch evidence')
    else:
        _save(final, receipt)
    return receipt['quota_met']


def summarize(path, pin, output):
    plan = _load_registration(path, pin)
    summaries = {}
    for role in QUOTAS:
        record = _json(output / (role + '.json'))
        if record['registration_sha256'] != pin or record['role'] != role:
            raise ValueError('role receipt differs from registration')
        parts = []
        generated = list(draws(plan, role))
        for i, (filename, digest) in enumerate(sorted(record['batches'].items())):
            first = i * plan['batch']
            group = generated[first:first + plan['batch']]
            if filename != f'{role}-{first:04d}.json' or not group:
                raise ValueError('missing or unexpected registered batch')
            gate1_data._check(output / filename, digest)
            part = _json(output / filename)
            expected = sha256(json.dumps(group, separators=(',', ':')).encode()).hexdigest()
            if part['binding'] != {'registration_sha256': pin, 'role': role, 'first_index': first, 'draws_sha256': expected}:
                raise ValueError('batch does not bind to the registered role and draws')
            remaining = QUOTAS[role] - sum(p['selected']['qualified'] for p in parts)
            _validate_batch(part, golden=role == 'golden', expected_rows=len(group), remaining=remaining)
            parts.append(part)
        for mode, key in (('measured', 'measured_including_batch_tail'), ('selected', 'selected_in_registration_order')):
            if _combine([p[mode] for p in parts]) != record[key]:
                raise ValueError('batch counts do not reproduce the role total')
        qualified = record['selected_in_registration_order']['qualified']
        if (record['quota'] != QUOTAS[role] or record['quota_met'] != (qualified == QUOTAS[role])
                or qualified > QUOTAS[role] or (not record['quota_met'] and
                   record['selected_in_registration_order']['rows'] != len(generated))):
            raise ValueError('incomplete or inconsistent quota decision')
        summaries[role] = {k: v for k, v in record.items() if k != 'batches'}
    return {'scope': plan['scope'], 'registration_sha256': pin, 'engine_sha256': plan['engine_sha256'],
            'checkpoint_sha256': WEIGHT_SHA, 'quota_met': all(r['quota_met'] for r in summaries.values()),
            'protocol': plan['protocol'], 'golden_scope': plan['golden_scope'], 'roles': summaries}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    check = sub.add_parser('inventory')
    check.add_argument('--output', type=Path, required=True)
    reg = sub.add_parser('register')
    for name in ('inventory', 'stats-dir', 'runtime', 'output'):
        reg.add_argument('--'+name, type=Path, required=True)
    for action in ('run-role', 'summarize'):
        cmd = sub.add_parser(action)
        cmd.add_argument('--registration', type=Path, required=True)
        cmd.add_argument('--sha256', required=True)
        cmd.add_argument('--directory', type=Path, required=True)
        if action == 'run-role':
            cmd.add_argument('--role', choices=QUOTAS, required=True)
        else:
            cmd.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'inventory':
        print(_save(args.output, inventory()))
    elif args.action == 'register':
        print(_save(args.output, register(args.inventory, args.stats_dir, args.runtime)))
    elif args.action == 'run-role':
        print('quota_met', run_role(args.registration, args.sha256, args.role, args.directory))
    else:
        print(_save(args.output, summarize(args.registration, args.sha256, args.directory)))


if __name__ == '__main__':
    main()
