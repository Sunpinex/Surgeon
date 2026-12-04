"""Prepare TPC-DS development evidence and compare static PRICE edits using true-cost V7 replay."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from math import exp, isfinite, log, prod
import json
import os
from pathlib import Path
import shutil
import sqlite3
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.audit_inputs import _semantic_key
from price.data import Example
from price.features import featurize
from price.sql import Column, Join, Predicate, Query, parse_sql
from price.stats import DatabaseStats
from tools import wsp_same_db_preflight as preflight
from tools.wsp_day6_holdout import _native
from tools.wsp_prepare import estimate
from wsp_card.adapters import PRICEAdapter, aligned_price_features
from wsp_card.agent.judge_session import NativeJudgeRoute, _engine_environment
from wsp_card.runs.gate1_manual_verify import _check_judge_deployment
from wsp_card.runs.gate1_data import Gate1DataError, JudgeData, _digest, _evidence, _manifest, _role_db, _roots, _stats
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary
from wsp_card.core.subquery_data import connected_subqueries, make_subquery_record, render_count_sql
from wsp_card.runs import dev_fdkv_surgery, gate1_data
from wsp_card.runs.gate3_judge import _native_metrics, _native_rows, _root_source

ROLES = ('support', 'val_judge', 'golden')
RUNTIME = preflight.RUNTIME
PRE = RUNTIME / 'same-db-preflight-r2'
PREREG_SHA = 'eb9748ab62f2e23aa499f75ccc086a41a4dbf31bb4e00031236373882a713021'
PRE_SUMMARY = '3e2c78e30180584dbf8c732d9e018874b685b54cd799678868d742cde05e858f'
REPRO_SHA = '49b91ebef4f3610ef06dbe8a624f1cb0d83b7c98787da68317317a9fa1f932d9'
GOLDEN_MAX_Q = exp(.3)
GOLDEN_POOL = 18000
ISOLATED_REFERENCE_SHA = '87404b7f9949ef7ff7c407d47b1d4aed52651f130303a3781a579d732af51cb2'
ISOLATED_DESIGN_SHA = '3397d10138c64abf557220c6a0a54b05dc12d7a904ea5e875a582220713dc9f4'
ISOLATED_ROLE_RECEIPTS = {
    'support': '1bccc211ae02f597ef2c94cd833919555587f2280f87fb9a26148a3a688ac8c1',
    'val_judge': '79655f82d8d2a87a77a54cc6cefa9ac1fd52d3328ffdad468aa7663795295627',
    'golden': 'f411b27631d2bb3f32d963b237fb8d5cfe7ea64e476def6441fe2af5f856fe44',
}


def _business_grid():
    # Percentages are shared across tables. No support or validation labels enter the grid.
    centers = (.015, .035, .065, .10, .16, .23, .32, .42, .52, .62, .72, .82, .9, .965)
    widths = (.001, .003, .008, .02, .04, .09, .18)
    offsets = (-1.7, -1.12, -.99, -.83, -.5, 0., .5, .83, .99, 1.12, 1.7)
    for c in centers:
        for w in widths:
            for offset in offsets:
                second = c + w * offset
                bounds = (c-w/2, c+w/2, second-w/2, second+w/2)
                if min(bounds) >= 0 and max(bounds) <= 1:
                    yield tuple(round(v * 1_000_000) for v in bounds)


def _business_marginals(plan, enriched):
    # Each column is independently sorted, retaining no cross-column counts.
    from itertools import chain
    import csv
    requested = sorted(set(chain.from_iterable(_business_grid())))
    source = Path(preflight._json(Path(plan['runtime']) / 'provision_receipt.json')['source_directory']) / 'data'
    tables = {}
    for role in ('support', 'val_judge'):
        fact = plan['roles'][role]['fact']
        raw = source / (fact + '.dat')
        gate1_data._check(raw, enriched['source_table_sha256'][fact])
        marginal = {}
        for field in ('amount', 'amount_including_tax'):
            spec = enriched['equivalent_fields'][field][fact]
            scale = spec['integer_units_per_sql_unit']
            with raw.open(encoding='utf-8') as stream:
                index = spec['source_index_zero_based']
                values = sorted(int(Decimal(row[index]) * scale) for row in csv.reader(stream, delimiter='|') if row[index])
            if len(values) != spec['non_null'] or scale != 100:
                raise ValueError('business-field marginal differs from bound source statistics')
            marginal[field] = {'name':spec['column'], 'scale':scale, 'quantiles': {
                str(q): values[round((len(values)-1)*q/1_000_000)] for q in requested}}
        tables[role] = marginal
    return tables


def register(profile='ticket-quantity'):
    """Fix sources, roles, draw order, controls and estimands before accessing development counts."""
    check = gate1_data._check
    for filename, pin in [('registration.json', PREREG_SHA), ('summary.json', PRE_SUMMARY),
                          ('reproducibility.json', REPRO_SHA)]:
        check(PRE / filename, pin)
    measured = preflight._json(PRE / 'summary.json')
    if not measured['quota_met'] or measured['registration_sha256'] != PREREG_SHA:
        raise ValueError('preflight did not establish all structural and protocol quotas')
    old = preflight._json(PRE / 'registration.json')
    for filename, pin in old['inputs'].items():
        check(Path(filename), pin)
    check(preflight.CHECKPOINT, preflight.WEIGHT_SHA)
    formal, signed, day1_pin, _ = gate1_data._manifest(RUNTIME / 'day1', preflight.CHECKPOINT, None)
    check(formal / 'golden.sqlite', signed['selected_artifact_sha256']['golden.sqlite'])
    historical = RUNTIME / 'day6/balanced-v7-five-r1/precommit.json'
    check(historical, preflight.DAY6_SHA)
    root = preflight.PROJECT / 'price_repro'
    sources = {root / name for name in preflight._json(historical)['sources']}
    sources.update((Path(__file__).resolve(), Path(preflight.__file__).resolve()))
    policy = {'schema': 1, 'scope': 'development only; true cardinalities for support, val_judge and golden',
            'roles': list(ROLES), 'quotas': {'support': 600, 'val_judge': 600, 'golden': 500, 'golden_imdb': 200},
            'preflight_registration_sha256': PREREG_SHA, 'preflight_summary_sha256': PRE_SUMMARY,
            'preflight_reproducibility_sha256': REPRO_SHA, 'day1_manifest_sha256': day1_pin,
            'official_checkpoint_sha256': preflight.WEIGHT_SHA, 'engine_sha256': preflight.holdout.ENGINE,
            'development_sampling': 'first 600 support/val roots in the preflight order; same unique proper child',
            'golden_sampling': 'separate deterministic pool; first 500 roots with absolute log residual at most 0.3',
            'golden_seed': 20261205, 'golden_pool_limit': GOLDEN_POOL, 'max_golden_q': GOLDEN_MAX_Q,
            'support': 'signed residual log(max(estimate,1)/max(truth,1)), high magnitude >2, clean <0.3',
            'cross_domain': '200 previously signed IMDB Golden roots; occurrence-weighted multitable examples',
            'methods': 'original PRICE, two existing sequential FD-KV specifications; matched balanced support variants when diagnoses permit',
            'evaluation': 'all fixed arms, val root and independent child Q/P P50/P90/P95/P99, native root regression count (>5% true cost), Golden median Q ratio and native regressions',
            'selection': 'no ranking or parameter search on validation; an incomplete quota or replay denominator prevents an acceptance claim',
            'inputs': dict(old['inputs']), 'sources': {str(p.relative_to(root)): gate1_data._digest(p) for p in sorted(sources)}}
    policy['profile'] = profile
    if profile == 'business-ranges':
        stat_dir = RUNTIME / 'same-db-economics-stats-r1'
        receipt = stat_dir/'receipt.json'
        check(receipt, 'b330dea2a1f218c89a7d02b7f543236872acbd535eaebc573f27e2c67a4b0bad')
        enriched = preflight._json(receipt)
        supplied = stat_dir/'stats.json'
        check(supplied, enriched['stats_sha256'])
        check(Path(old['statistics']), enriched['base_stats_sha256'])
        policy['inputs'].update({str(p):gate1_data._digest(p) for p in (receipt,supplied)})
        policy['statistics'] = str(supplied)
        policy['marginals'] = _business_marginals(old, enriched)
        policy['development_sampling'] = ('Same prespecified full marginal grid for net and tax-inclusive return amounts, '
            'shuffled independently per role; first 600 valid distinct roots, no error-based selection; '
            'one unique even central ticket threshold per draw, alternate four/five joins. Golden is the original normal cohort.')
        policy['design_data'] = 'support-only predicate feasibility; validation and formal test errors not used in design'
    elif profile != 'ticket-quantity':
        raise ValueError('unknown development workload')
    return policy


def register_isolated(directory, reference):
    """Bind a subsequent offline-only arm to an already measured cohort, without reading its outcomes."""
    directory = directory.resolve(strict=True)
    reference = reference.resolve(strict=True)
    if directory == reference:
        raise ValueError('isolated destination must be distinct from its reference')
    ref_pin = ISOLATED_REFERENCE_SHA
    design_pin = ISOLATED_DESIGN_SHA
    gate1_data._check(reference/'registration.json', ref_pin)
    gate1_data._check(directory/'experiment-design.json', design_pin)
    policy = preflight._json(reference/'registration.json')
    if policy['roles'] != list(ROLES) or policy.get('profile') != 'business-ranges':
        raise ValueError('unexpected reference workload')
    root = preflight.PROJECT / 'price_repro'
    allowed = {'tools/wsp_same_db_export.py','wsp_card/runs/dev_fdkv_surgery.py'}
    for name, previous in policy['sources'].items():
        if name not in allowed:
            gate1_data._check(root/name, previous)
    policy['sources'] = {name:gate1_data._digest(root/name) for name in policy['sources']}
    for f, previous in policy['inputs'].items():
        gate1_data._check(Path(f),previous)
    policy.update(isolated_offline=True, source_registration_sha256=ref_pin,
                  source_data_directory=str(reference), locked_comparison_sha256=design_pin,
                  methods='original PRICE and two isolated exact-input development controls; no deployment eligible')
    policy['inputs'].update({str(reference/'registration.json'):ref_pin,
                             str(directory/'experiment-design.json'):design_pin})
    records = {}
    for role in ROLES:
        source = reference/role
        gate1_data._check(source / 'receipt.json', ISOLATED_ROLE_RECEIPTS[role])
        item = preflight._json(source/'receipt.json')
        if item['role'] != role or item['development_registration_sha256'] != ref_pin or not item['quota_met']:
            raise ValueError('reference cohort receipt or quota differs')
        gate1_data._check(source/'evidence.sqlite',item['sqlite_sha256'])
        records[role] = item
        policy['inputs'][str(source/'receipt.json')] = gate1_data._digest(source/'receipt.json')
    policy['paired_input_sha256'] = {role:item['sqlite_sha256'] for role,item in records.items()}
    # All three copies are verified before the registration becomes visible.
    with TemporaryDirectory(dir=directory,prefix='paired-data-') as tmp:
        stage = Path(tmp)
        pin = preflight._save(stage/'registration.json',policy)
        for role,item in records.items():
            dst = stage/role
            dst.mkdir(mode=0o700)
            shutil.copyfile(reference/role/'evidence.sqlite',dst/'evidence.sqlite')
            os.chmod(dst/'evidence.sqlite',0o600)
            gate1_data._check(dst/'evidence.sqlite',item['sqlite_sha256'])
            preflight._save(dst/'receipt.json',dict(item, development_registration_sha256=pin,
                          reference_registration_sha256=ref_pin, reference_sqlite_sha256=item['sqlite_sha256']))
        for role in ROLES:
            final = directory/role
            if final.exists():
                gate1_data._check(final/'evidence.sqlite',records[role]['sqlite_sha256'])
                gate1_data._check(final/'receipt.json',gate1_data._digest(stage/role/'receipt.json'))
            else:
                (stage/role).rename(final)
        reg = directory/'registration.json'
        if reg.exists():
            gate1_data._check(reg,pin)
        else:
            os.link(stage/'registration.json',reg)
    return pin


def _load(directory, pin):
    path = directory / 'registration.json'
    gate1_data._check(path, pin)
    policy = preflight._json(path)
    if policy['roles'] != list(ROLES) or policy['preflight_registration_sha256'] != PREREG_SHA:
        raise ValueError('incorrect development scope')
    gate1_data._check(PRE / 'registration.json', PREREG_SHA)
    gate1_data._check(preflight.CHECKPOINT, preflight.WEIGHT_SHA)
    for file, digest in policy['inputs'].items():
        gate1_data._check(Path(file), digest)
    for file, digest in policy['sources'].items():
        gate1_data._check(preflight.PROJECT / 'price_repro' / file, digest)
    plan = preflight._json(PRE / 'registration.json')
    if policy.get('profile') == 'business-ranges':
        plan['statistics'] = policy['statistics']
        for role, fields in policy['marginals'].items():
            plan['roles'][role]['money_columns'] = {v['name']:v['scale'] for v in fields.values()}
    return policy, plan


@contextmanager
def _tpcds(plan):
    runtime = Path(plan['runtime'])
    provision = preflight._json(runtime / 'provision_receipt.json')
    os.environ['DOCTOR_PG_ENGINE_MANIFEST'] = provision['engine_manifest']
    os.environ['PGPASSFILE'] = str(runtime / 'unused-password-file')
    config = SimpleNamespace(**provision['config'], db_user_pwd='', timeout_ms=120000)
    with closing(PilotClient(config)) as client:
        preflight._check_live(client, provision, runtime)
        if client.deployment.get('deployment_manifest_sha256') != preflight.holdout.ENGINE:
            raise ValueError('live development evaluator differs from registered V7')
        yield client


def _root_draws(plan, policy, role):
    if role not in ROLES:
        raise ValueError('development role required')
    if role == 'golden':
        spec = dict(plan['roles'][role], maximum_draws=policy['golden_pool_limit'])
        plan = dict(plan, seed=policy['golden_seed'], roles={role: spec})
    if role in ('support','val_judge') and policy.get('profile') == 'business-ranges':
        return _business_draws(plan, policy, role)
    return preflight.draws(plan, role)


def _business_draws(plan, policy, role):
    spec = plan['roles'][role]
    fields = policy['marginals'][role]
    seed = int.from_bytes(sha256(f'same-db-amount-windows-v1:{role}'.encode()).digest(),'big')
    rng = random.Random(seed)
    grid = list(_business_grid())
    rng.shuffle(grid)
    qty = policy['quotas'][role]
    if len(grid) < qty:
        raise ValueError('insufficient distinct registered quantile windows')
    domain = spec['ranges'][spec['anchor']]
    lower, upper = domain['min'], domain['max']
    lo = int(lower+(upper-lower)*.25)
    hi = int(lower+(upper-lower)*.75)
    anchors = rng.sample(range(lo+(lo%2),hi+1,2),qty)
    for i, (bounds, anchor) in enumerate(zip(grid[:qty], anchors, strict=True)):
        edges = spec['edges'] if i%2 else spec['edges'][:-1]
        joins = tuple(Join(Column(*e['from']), Column(*e['to'])) for e in edges)
        tables = tuple(sorted({c.table for join in joins for c in (join.left,join.right)}))
        predicates = [Predicate(Column(spec['fact'],spec['anchor']),rng.choice(('<=','>=')),anchor)]
        for field, (left, right) in zip(('amount','amount_including_tax'),(bounds[:2],bounds[2:]),strict=True):
            info = fields[field]
            col = Column(spec['fact'],info['name'])
            for op, q in (('>=',left),('<=',right)):
                predicates.append(Predicate(col, op, info['quantiles'][str(q)]/info['scale']))
        yield f'{role}-business-{i:04d}', render_count_sql(Query(tables,joins,tuple(predicates)))


def _parts(sql):
    root = parse_sql(sql)
    logical = connected_subqueries(root)
    only = [q for q in logical if 2 <= len(q.tables) < len(root.tables)]
    child = min(only, key=lambda q: (-len(q.tables), render_count_sql(q))) if only else None
    return tuple(render_count_sql(q) for q in logical), render_count_sql(child) if child else None


@dataclass(frozen=True)
class Statement:
    pg: int
    truth: int
    baseline: float
    upper: int
    width: int


@torch.no_grad()
def _add_statements(statements, texts, client, counter, stats, adapter):
    missing = sorted(set(texts) - statements.keys())
    for start in range(0, len(missing), 96):
        batch = missing[start:start + 96]
        work, examples = [], []
        for sql in batch:
            q = parse_sql(sql, stats.schema)
            pg = estimate(client.cursor, q)
            exact = counter.count(q)
            upper = prod(stats.sizes[t] for t in q.tables)
            if not 0 <= exact <= upper:
                raise ValueError('exact count exceeds the product of the physical table sizes')
            if len(q.tables) == 1:
                statements[sql] = Statement(pg, exact, float(pg), upper, 1)
            else:
                examples.append(Example(featurize(stats, q, artifact_compat=True), pg))
                work.append((sql, pg, exact, upper, len(q.tables)))
        guesses = adapter.predict_cardinalities(examples) if examples else ()
        for (sql, pg, exact, upper, width), value in zip(work, guesses, strict=True):
            if not isfinite(value) or not 0 <= value <= upper:
                raise ValueError('registered development source contains an out-of-bounds PRICE estimate')
            statements[sql] = Statement(pg, exact, float(value), upper, width)


def _private_db(directory, role, pin):
    if role not in ROLES:
        raise ValueError('development role required')
    receipt = preflight._json(directory / role / 'receipt.json')
    if receipt['development_registration_sha256'] != pin or receipt['role'] != role:
        raise ValueError('role source differs from registered scope')
    registered = preflight._json(directory / 'registration.json')
    if registered.get('isolated_offline') and receipt['sqlite_sha256'] != registered['paired_input_sha256'][role]:
        raise ValueError('isolated role differs from reference data')
    path = directory / role / 'evidence.sqlite'
    gate1_data._check(path, receipt['sqlite_sha256'])
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)


def _schema(db):
    db.executescript('''CREATE TABLE statements (sql TEXT PRIMARY KEY, pg INTEGER, truth INTEGER, baseline REAL, upper_decimal TEXT, width INTEGER);
    CREATE TABLE roots (ordinal INTEGER PRIMARY KEY, uid TEXT UNIQUE, sql TEXT UNIQUE, child TEXT UNIQUE, descriptor TEXT, child_descriptor TEXT);''')


@torch.no_grad()
def export_role(directory, pin, role):
    policy, plan = _load(directory, pin)
    if policy.get('isolated_offline'):
        raise ValueError('isolated runs reuse the registered paired data')
    if role not in ROLES:
        raise ValueError('development role required')
    final = directory / role
    if final.exists():
        with closing(_private_db(directory, role, pin)):
            return preflight._json(final / 'receipt.json')
    stats = DatabaseStats.load(plan['statistics'])
    torch.set_num_threads(1)
    adapter = PRICEAdapter.from_checkpoint(preflight.CHECKPOINT, device='cpu')
    spec = plan['roles'][role]
    selected, scanned, checked = 0, 0, 0
    statements, anchors = {}, []
    filtered = Counter()
    with TemporaryDirectory(dir=directory, prefix='dev-export-') as tmp, _tpcds(plan) as client:
        stage = Path(tmp) / role
        stage.mkdir(mode=0o700)
        path = stage / 'evidence.sqlite'
        with closing(sqlite3.connect(path)) as db:
            _schema(db)
            os.chmod(path, 0o600)
            counter = ExactCounts(client, stats, spec, role=role)
            draws = iter(_root_draws(plan, policy, role))
            from itertools import islice
            while selected < policy['quotas'][role]:
                group = list(islice(draws, min(96, policy['quotas'][role]-selected) if role != 'golden' else 96))
                if not group:
                    break
                _add_statements(statements, (sql for _, sql in group), client, counter, stats, adapter)
                for uid, sql in group:
                    scanned += 1
                    baseline = statements[sql]
                    if role == 'golden' and _q_error(baseline.baseline, baseline.truth) > policy['max_golden_q']:
                        filtered['outside_normal_band'] += 1
                        continue
                    logical, child = _parts(sql)
                    descriptor = child_descriptor = None
                    needed = set(logical)
                    if role != 'support':
                        descriptor = _native(client, sql, parse_sql(sql), stats.schema)
                        needed.update(descriptor[1].values())
                    if role == 'val_judge':
                        if not child:
                            raise ValueError('registered validation root has no proper child')
                        child_descriptor = _native(client, child, parse_sql(child), stats.schema)
                        needed.update(child_descriptor[1].values())
                    _add_statements(statements, needed, client, counter, stats, adapter)
                    # Deterministic cross-checks span the role and include proper subqueries.
                    if selected % 100 == 0:
                        counter.check(parse_sql(sql))
                        counter.check(parse_sql(child or logical[0]))
                        checked += 2
                    db.execute('INSERT INTO roots VALUES(?,?,?,?,?,?)', (selected, uid, sql, child,
                               json.dumps(descriptor) if descriptor else None, json.dumps(child_descriptor) if child_descriptor else None))
                    if role == 'golden':
                        anchors.append(_q_error(baseline.baseline, baseline.truth))
                    selected += 1
                    if selected == policy['quotas'][role]:
                        break
                if scanned and (scanned // 500 != (scanned - len(group)) // 500):
                    print(f'{role}: considered {scanned}, selected {selected}', flush=True)
            # Store only the selected Golden statements and their actual replay dependencies.
            if role == 'golden':
                keep = set()
                for sql, desc in db.execute('SELECT sql, descriptor FROM roots'):
                    keep.update(_parts(sql)[0])
                    keep.update(json.loads(desc)[1].values())
                statements = {sql: statements[sql] for sql in keep}
            db.executemany('INSERT INTO statements VALUES(?,?,?,?,?,?)',
                           ((sql, v.pg, v.truth, v.baseline, str(v.upper), v.width) for sql, v in statements.items()))
            db.commit()
            if db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
                raise ValueError('development SQLite integrity check failed')
        receipt = {'role': role, 'development_registration_sha256': pin, 'quota': policy['quotas'][role],
                   'selected': selected, 'considered_in_order': scanned, 'quota_met': selected == policy['quotas'][role],
                   'rejected': dict(filtered), 'unique_statements': len(statements), 'direct_pg_count_checks': checked,
                   'exact_count_metrics': counter.metrics, 'sqlite_sha256': gate1_data._digest(path),
                   'selected_golden_q_range': [min(anchors), max(anchors)] if anchors else None}
        preflight._save(stage / 'receipt.json', receipt)
        stage.rename(final)
    return receipt


_IMDB_QUOTA = 200
_ENGINE_PIN = '6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4'
_PREFLIGHT_PIN = '3b65b7a1fbb1524052311fa1c69cbfd53d394a8e5a377b899d1eb9387d192bc6'


@contextmanager
def imdb_verified_client(day1, imdb_runtime):
    """Open the sole required route with the same static and live checks as the three-domain judge."""
    runtime = Path(imdb_runtime).resolve(strict=True)
    config = SimpleNamespace(db_host=str(runtime / 'socket'), db_port=55448, db_user='price_audit', db_user_pwd=None,
                             db='imdb', timeout_ms=120000)
    route = NativeJudgeRoute.from_runtime(config, runtime)
    if (_digest(route.engine_manifest), _digest(route.engine_preflight)) != (_ENGINE_PIN, _PREFLIGHT_PIN):
        raise Gate1DataError('IMDB V7 runtime differs from its pinned engine or snapshot receipt')
    _check_judge_deployment(Path(day1), 'imdb', route.engine_manifest, config, route.engine_preflight)
    with _engine_environment(route.engine_manifest, route.passfile), closing(PilotClient(config)) as client:
        if client.deployment.get('deployment_manifest_sha256') != _ENGINE_PIN or not route.verify_snapshot(client):
            raise Gate1DataError('live IMDB V7 identity differs from the signed route')
        yield client


def _role_counts(db):
    by_space = dict(db.execute('SELECT space,count(*) FROM members GROUP BY space'))
    return {'roots': db.execute('SELECT count(*) FROM roots').fetchone()[0],
            'unique_statements': db.execute('SELECT count(*) FROM estimates').fetchone()[0],
            'logical_member_occurrences': by_space['logical'], 'native_member_occurrences': by_space['native']}


def imdb_development_golden(day1, checkpoint, imdb_runtime, *, proper_only=False):
    """Return feature-only Examples, positive per-parent occurrence weights and an evaluate callback.

    The default includes multitable roots. proper_only=True restricts protection inputs to strict
    multitable intermediates. Either selection always evaluates all 200 signed Golden parents.
    """
    day1 = Path(day1)
    formal, manifest, fingerprint, _ = _manifest(day1, Path(checkpoint), None)
    stats = _stats(day1, manifest, ('imdb',))
    if manifest['golden_quota_counts']['cross_domain'] != _IMDB_QUOTA:
        raise Gate1DataError('unexpected signed IMDB Golden quota')
    with _role_db(formal, manifest, 'golden') as full, closing(sqlite3.connect(':memory:', uri=True)) as db:
        if any(manifest['role_counts']['golden'][k] != v for k,v in _role_counts(full).items()):
            raise Gate1DataError('inconsistent signed Golden aggregate counts')
        db.execute('ATTACH DATABASE ? AS signed', ((formal/'golden.sqlite').resolve().as_uri() + '?mode=ro&immutable=1',))
        for table in ('estimates','roots','members'):
            db.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM signed.{table} WHERE database='imdb'")
        db.execute('CREATE TEMP VIEW exact_truth AS SELECT t.* FROM signed.exact_truth t JOIN estimates USING(statement_id)')
        db.execute('PRAGMA query_only=ON')
        expected = _role_counts(db)
        if expected['roots'] != _IMDB_QUOTA:
            raise Gate1DataError('incomplete signed Golden IMDB cohort')
        evidence = _evidence(db, stats, 'golden')
        roots = _roots(db, evidence, {'role_counts': {'golden': expected}}, 'golden')
    counts = Counter()
    for root in roots:
        parent_width = evidence[root.sid].width
        counts.update(sid for sid in set(root.logical) | set(root.native.values()) if evidence[sid].width >= 2
                      and (not proper_only or evidence[sid].width < parent_width))
    ids = tuple(sorted(counts))
    features = {sid: row.example(stats['imdb']) for sid, row in evidence.items() if row.width >= 2}
    sources = tuple(_root_source('golden', root, evidence) for root in roots)
    data = JudgeData({('golden','imdb'): sources}, features, fingerprint)
    if not ids or any(example.cardinality is not None for example in features.values()):
        raise Gate1DataError('Golden protection requires nonempty, unlabeled features')

    @torch.no_grad()
    def evaluate(predict_cardinalities=None, *, batch_size=96, pool_root_q_errors=None):
        """Return IMDB metrics; optionally pool with trusted 500-root in-domain Q vectors."""
        items = (data.baseline_items('golden','imdb') if predict_cardinalities is None
                 else data.candidate_items('golden','imdb',predict_cardinalities,batch_size=batch_size))
        with imdb_verified_client(day1, imdb_runtime) as client:
            rows, refused, reasons = _native_rows(client, items, allow_frozen=False)
        metrics = _native_metrics(items, rows, _IMDB_QUOTA, refused, reasons)
        metrics.update(status='verified' if metrics['native_coverage']['verified'] == _IMDB_QUOTA else 'incomplete',
                       database='imdb', day1_manifest_sha256=fingerprint, engine_manifest_sha256=_ENGINE_PIN,
                       golden_sqlite_sha256=manifest['selected_artifact_sha256']['golden.sqlite'])
        q = metrics['q_error']
        metrics['q_error_p50_ratio'] = q['candidate']['p50'] / q['baseline']['p50']
        if pool_root_q_errors is not None:
            if set(pool_root_q_errors) != {'baseline','candidate'}:
                raise ValueError('pooled Q-error needs baseline and candidate vectors')
            combined = {}
            for arm in ('baseline','candidate'):
                other = np.asarray(pool_root_q_errors[arm],dtype=float)
                if other.shape != (500,) or not np.isfinite(other).all() or np.min(other) < 1:
                    raise ValueError('pooled Golden Q-error requires 500 finite in-domain Q-errors per arm')
                local = [_q_error(getattr(item,arm)[item.root_key],item.truth[item.root_key]) for item in items]
                combined[arm] = _summary(np.concatenate((other,local)))
            metrics['pooled_700_q_error'] = combined
            metrics['pooled_700_q_error_p50_ratio'] = combined['candidate']['p50'] / combined['baseline']['p50']
        return metrics

    return tuple(features[sid] for sid in ids), tuple(counts[sid] for sid in ids), evaluate


class ExactCounts:
    """Exact COUNT(*) over one registered development role on the caller's read-only snapshot."""

    # The registered TPC-DS keys, order numbers and quantities are PostgreSQL INTEGER.
    _NULL = -2147483649
    _BLOCK = 256

    def __init__(self, client, stats, spec, *, role):
        import numpy as np
        from cardest_doctor.integration.audit_inputs import _name
        from tools.wsp_same_db_preflight import ROLE_DESIGN

        if role not in ("support", "val_judge", "golden"):
            raise ValueError("exact count access is limited to registered development roles")
        fact, anchor, quantity, dimensions = ROLE_DESIGN[role]
        self.tables = {fact, *dimensions}
        if ((spec["fact"], spec["anchor"], spec["quantity"]) != (fact, anchor, quantity)
                or set(spec["tables"]) != self.tables):
            raise ValueError("development role physical table or fact predicate mismatch")
        self.client = client
        self.fact, self.anchor, self.quantity = fact, anchor, quantity
        self.cache, self.prefixes = {}, {}
        self.metrics = {"fast": 0, "fallback": 0, "cache": 0, "checks": 0}
        self.edge_bits = {}
        columns = {t: set() for t in self.tables}
        columns[fact].update((anchor, quantity))
        self.scales = dict(spec.get('money_columns', {}))
        columns[fact].update(self.scales)
        edges = [(tuple(e["from"]), tuple(e["to"])) for e in spec["edges"]]
        if sorted(t for _, (t, _) in edges) != sorted(dimensions):
            raise ValueError("registered edges do not cover the authorized dimensions")
        reached = {fact}
        ordered = []
        while len(ordered) < len(edges):
            frontier = [(a, b) for a, b in edges if a[0] in reached and b[0] not in reached]
            if not frontier:
                raise ValueError("registered development edges do not form a rooted tree")
            for (source, fk), (target, pk) in frontier:
                columns[source].add(fk)
                columns[target].add(pk)
                self.edge_bits[frozenset(((source, fk), (target, pk)))] = 1 << len(ordered)
                ordered.append(((source, fk), (target, pk)))
                reached.add(target)

        client.cursor.execute("SELECT current_setting('transaction_read_only'), "
                              "current_setting('transaction_isolation')")
        if tuple(client.cursor.fetchone()) != ("on", "repeatable read"):
            raise ValueError("exact counts require the registered read-only repeatable-read snapshot")
        projected = {}
        for table in sorted(self.tables):
            names = sorted(columns[table])
            if not set(names) <= set(stats.schema[table]):
                raise ValueError("registered integer projection differs from the bound statistics")
            fields = ', '.join(f'COALESCE(({_name(c)} * {self.scales[c]})::bigint, {self._NULL})'
                               if table == fact and c in self.scales else f'COALESCE({_name(c)}, {self._NULL})'
                               for c in names)
            expected = stats.sizes[table]
            values = np.empty((expected, len(names)), dtype=np.int64)
            # A named cursor streams rows inside the existing transaction. Never commit here.
            with client.connection.cursor(name="wsp_exact_project") as cursor:
                cursor.execute(f"SELECT {fields} FROM public.{_name(table)}")
                n = 0
                while batch := cursor.fetchmany(32768):
                    if n + len(batch) > expected:
                        raise ValueError("exact projection exceeds the bound table row count")
                    values[n:n + len(batch)] = batch
                    n += len(batch)
            if n != expected:
                raise ValueError("exact projection differs from the bound table row count")
            projected[table] = dict(zip(names, values.T, strict=True))
        self.sizes = {t: len(next(iter(cols.values()))) for t, cols in projected.items()}

        rows = {fact: np.arange(self.sizes[fact])}
        matched_edges = np.zeros(self.sizes[fact], dtype=np.uint8)
        for (source, fk), (target, pk) in ordered:
            keys = projected[target][pk]
            order = np.argsort(keys)
            sorted_keys = keys[order]
            if np.any(sorted_keys == self._NULL) or np.any(sorted_keys[1:] == sorted_keys[:-1]):
                raise ValueError("registered target primary key contains NULLs or duplicates")
            parent = rows[source]
            valid = parent >= 0
            mapped = np.full(len(parent), -1, dtype=np.int64)
            if len(keys) and valid.any():
                fact_ids = np.flatnonzero(valid)
                foreign = projected[source][fk][parent[valid]]
                pos = np.searchsorted(sorted_keys, foreign)
                found = (pos < len(keys)) & (sorted_keys[np.minimum(pos, len(keys) - 1)] == foreign)
                mapped[fact_ids[found]] = order[pos[found]]
            bit = self.edge_bits[frozenset(((source, fk), (target, pk)))]
            matched_edges[mapped >= 0] |= bit
            rows[target] = mapped

        anchor_order = np.argsort(projected[fact][anchor], kind="stable")
        self.anchors = projected[fact][anchor][anchor_order]
        self.quantities, self.qty_codes = np.unique(projected[fact][quantity][anchor_order], return_inverse=True)
        self.matches = matched_edges[anchor_order]
        self.monetary = {c: projected[fact][c][anchor_order] for c in self.scales}
        self.business_histograms = {}

    def _bounds(self, coordinates, predicates):
        import numpy as np

        low, high = 0, len(coordinates)
        for predicate in predicates:
            # SQL comparisons never admit a NULL. Unfiltered axes include NULLs.
            low = max(low, int(np.searchsorted(coordinates, self._NULL, side="right")))
            if predicate.op in ("=", ">", ">="):
                side = "right" if predicate.op == ">" else "left"
                low = max(low, int(np.searchsorted(coordinates, predicate.value, side=side)))
            if predicate.op in ("=", "<", "<="):
                side = "left" if predicate.op == "<" else "right"
                high = min(high, int(np.searchsorted(coordinates, predicate.value, side=side)))
        return low, high

    def _rectangle(self, mask, anchor_range, qty_range):
        import numpy as np

        lo, hi = anchor_range
        qlo, qhi = qty_range
        if lo >= hi or qlo >= qhi:
            return 0
        block = self._BLOCK
        first, end = (lo + block - 1) // block, hi // block

        def fringe(start, stop):
            matches = self.matches[start:stop]
            qty = self.qty_codes[start:stop]
            return int(np.count_nonzero(((matches & mask) == mask) & (qty >= qlo) & (qty < qhi)))

        if first >= end:
            return fringe(lo, hi)
        if mask not in self.prefixes:
            # Prefix over anchor blocks and actual discrete quantities. The two
            # partially covered blocks are counted directly at original row granularity.
            nblocks = (len(self.anchors) + block - 1) // block
            nquantities = len(self.quantities)
            indices = np.flatnonzero((self.matches & mask) == mask)
            cells = (indices // block) * nquantities + self.qty_codes[indices]
            hist = np.bincount(cells, minlength=nblocks * nquantities).reshape(nblocks, nquantities)
            self.prefixes[mask] = np.pad(hist.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        prefix = self.prefixes[mask]
        middle = int(prefix[end, qhi] - prefix[first, qhi] - prefix[end, qlo] + prefix[first, qlo])
        return middle + fringe(lo, first * block) + fringe(end * block, hi)

    def _business_count(self, mask, filters):
        # Every connected fact subquery for one parent uses the same monetary bounds.
        # Count its selected fact rows by the FK-match mask once for all those subqueries.
        import operator
        comparisons = {'<':operator.lt, '>':operator.gt, '=':operator.eq, '<=':operator.le, '>=':operator.ge}
        key = []
        for p in filters:
            if p.column.table != self.fact or p.op not in comparisons or not isinstance(p.value,(int,float)):
                return None
            name = p.column.name
            if name not in self.monetary and name != self.anchor:
                return None
            scaled = Decimal(str(p.value)) * self.scales.get(name,1)
            if scaled != scaled.to_integral_value():
                return None
            key.append((name,p.op,int(scaled)))
        key = tuple(sorted(key))
        if key not in self.business_histograms:
            selected = np.ones(len(self.matches),dtype=bool)
            for name, op, value in key:
                axis = self.anchors if name == self.anchor else self.monetary[name]
                selected &= (axis != self._NULL) & comparisons[op](axis,value)
            self.business_histograms[key] = np.bincount(self.matches[selected],minlength=1<<len(self.edge_bits))
        bins = self.business_histograms[key]
        return int(bins[(np.arange(len(bins)) & mask) == mask].sum())

    def _fast(self, query):
        if self.fact not in query.tables:
            if len(query.tables) == 1 and not query.joins and not query.filters:
                return self.sizes[query.tables[0]]
            return None
        mask = 0
        for join in query.joins:
            edge = frozenset(((join.left.table, join.left.name), (join.right.table, join.right.name)))
            bit = self.edge_bits.get(edge)
            if bit is None:
                return None
            mask |= bit
        # The registered graph is a tree; these known edges must span all retained tables.
        if mask.bit_count() != len(query.tables) - 1:
            return None
        if any(p.column.name in self.monetary for p in query.filters):
            return self._business_count(mask,query.filters)
        anchor_filters, qty_filters = [], []
        for predicate in query.filters:
            if (predicate.column.table != self.fact or type(predicate.value) is not int
                    or predicate.op not in ("=", "<", ">", "<=", ">=")):
                return None
            if predicate.column.name == self.anchor:
                anchor_filters.append(predicate)
            elif predicate.column.name == self.quantity:
                qty_filters.append(predicate)
            else:
                return None
        return self._rectangle(mask, self._bounds(self.anchors, anchor_filters),
                               self._bounds(self.quantities, qty_filters))

    def _direct(self, query):
        from cardest_doctor.integration.audit_inputs import _select
        self.client.cursor.execute(_select(query, True))
        value, = self.client.cursor.fetchone()
        if type(value) is not int or value < 0:
            raise ValueError("PostgreSQL returned an invalid exact count")
        return value

    def count(self, query):
        from cardest_doctor.integration.audit_inputs import _semantic_key

        if (not query.tables or len(query.tables) != len(set(query.tables))
                or not set(query.tables) <= self.tables
                or any(c.table not in query.tables for j in query.joins for c in (j.left, j.right))
                or any(p.column.table not in query.tables for p in query.filters)):
            raise ValueError("exact count query escapes its development role")
        key = _semantic_key(query)
        if key in self.cache:
            self.metrics["cache"] += 1
            return self.cache[key]
        value = self._fast(query)
        if value is None:
            self.metrics["fallback"] += 1
            value = self._direct(query)
        else:
            self.metrics["fast"] += 1
        self.cache[key] = value
        return value

    def check(self, query):
        value = self.count(query)
        if self._direct(query) != value:
            raise ValueError("exact count does not agree with PostgreSQL COUNT(*)")
        self.metrics["checks"] += 1
        return value


def _example(sql, pg, stats):
    q = parse_sql(sql, stats.schema)
    groups = featurize(stats, q, artifact_compat=True)
    return Example(tuple(np.asarray(g, dtype=np.float32) for g in groups), pg)


@torch.no_grad()
def fit(directory, pin):
    policy, plan = _load(directory, pin)
    stats = DatabaseStats.load(plan['statistics'])
    final = directory / 'fit'
    if final.exists():
        previous = preflight._json(final / 'report.json')
        if (previous['development_registration_sha256'] != pin or
                any(gate1_data._digest(directory/r/'evidence.sqlite') != previous['fit_inputs'][r] for r in ('support','golden'))):
            raise ValueError('fit belongs to a different registration')
        for arm in previous['patches'].values():
            gate1_data._check(final / arm['file'], arm['sha256'])
        return previous
    with closing(_private_db(directory, 'support', pin)) as db:
        rows = []
        for sql, pg, truth, baseline, upper, width in db.execute('SELECT * FROM statements WHERE width>=2 ORDER BY sql'):
            q = parse_sql(sql, stats.schema)
            ex = _example(sql, pg, stats)
            layout, vector = aligned_price_features(q, ex, bins=stats.bins, artifact_compat=True)
            sid = sha256(sql.encode()).hexdigest()
            record = make_subquery_record(sid, 0, q, true_cardinality=truth, aligned_feat_vec=vector, model_input=ex, database='tpcds')
            rows.append(gate1_data.SupportRow(sid, 'tpcds', record, ex, layout, truth, baseline, baseline, int(upper), width))
    with closing(_private_db(directory, 'golden', pin)) as db:
        golden = [_example(s, pg, stats) for s, pg in db.execute('SELECT r.sql, s.pg FROM roots r JOIN statements s ON s.sql=r.sql ORDER BY r.ordinal')]
    imdb, weights, _ = imdb_development_golden(RUNTIME/'day1', preflight.CHECKPOINT, RUNTIME/'day2/imdb-replay-r2')
    torch.set_num_threads(1)
    adapter = PRICEAdapter.from_checkpoint(preflight.CHECKPOINT, device='cpu')
    with TemporaryDirectory(dir=directory, prefix='fit-') as tmp:
        stage = Path(tmp) / 'fit'
        stage.mkdir(mode=0o700)
        fit_method = (dev_fdkv_surgery.fit_isolated_exact_input_control if policy.get('isolated_offline')
                      else dev_fdkv_surgery.fit_same_db_development)
        result = fit_method(adapter, rows, tuple(golden)+imdb, (1,)*len(golden)+weights, output=stage, batch_size=96)
        result.update(development_registration_sha256=pin,
                      fit_inputs={r: gate1_data._digest(directory/r/'evidence.sqlite') for r in ('support','golden')},
                      support_join_statements=len(rows),
                      tpcds_normal_golden_roots=len(golden), imdb_golden_unique_joins=len(imdb),
                      imdb_golden_join_occurrences=sum(weights), fit_domain='support and Golden only')
        preflight._save(stage / 'report.json', result)
        stage.rename(final)
    return result


def _role_scores(client, db, role, stats, predictor, quota):
    evidence = {sql: Statement(pg, truth, baseline, int(upper), width)
                for sql, pg, truth, baseline, upper, width in db.execute('SELECT * FROM statements')}
    predictions = {}
    if predictor is not None:
        keys = [s for s, v in evidence.items() if v.width >= 2]
        for start in range(0, len(keys), 96):
            batch = keys[start:start+96]
            values = predictor([_example(s, evidence[s].pg, stats) for s in batch])
            predictions.update(zip(batch, map(float, values), strict=True))
    by_kind = {'root': []}
    if role == 'val_judge':
        by_kind['subquery'] = []
    for uid, root, child, desc, child_desc in db.execute('SELECT uid, sql, child, descriptor, child_descriptor FROM roots ORDER BY ordinal'):
        for kind, sql, raw in [('root', root, desc), ('subquery', child, child_desc)]:
            if raw is None:
                continue
            root_key, mapping = json.loads(raw)
            truth = {k:evidence[s].truth for k,s in mapping.items()}
            base = {k:evidence[s].baseline for k,s in mapping.items()}
            cand = {k:predictions.get(s, evidence[s].baseline) for k,s in mapping.items()}
            upper = {k:evidence[s].upper for k,s in mapping.items()}
            by_kind[kind].append(AuditItem(uid, role, kind, sql, root_key, truth, base, cand, upper))
    metrics = {}
    golden_q = None
    for kind, items in by_kind.items():
        valid = [i for i in items if all(isfinite(v) and 0<=v<=i.upper_bounds[k] for k,v in i.candidate.items())]
        rows, refused, reasons = _native_rows(client, valid, allow_frozen=False)
        outcome = _native_metrics(valid, rows, quota, refused, reasons)
        outcome['invalid_cardinality_items'] = len(items)-len(valid)
        root_vectors = {arm: [_q_error(getattr(i,arm)[i.root_key], i.truth[i.root_key]) for i in items]
                        for arm in ('baseline','candidate')}
        if items and all(isfinite(v) for values in root_vectors.values() for v in values):
            outcome['q_error'] = {arm:_summary(values) for arm,values in root_vectors.items()}
        outcome['selected_root_q_count'] = len(items)
        metrics[kind] = outcome
        if role == 'golden':
            golden_q = root_vectors
    return metrics, golden_q


@torch.no_grad()
def score(directory, pin, arm):
    policy, plan = _load(directory, pin)
    trained = preflight._json(directory/'fit/report.json')
    if trained['development_registration_sha256'] != pin or (arm != 'price' and arm not in trained['patches']):
        raise ValueError('candidate is not part of the locked development fit')
    stats = DatabaseStats.load(plan['statistics'])
    torch.set_num_threads(1)
    adapter = PRICEAdapter.from_checkpoint(preflight.CHECKPOINT, device='cpu')
    patch_sha = None
    if arm != 'price':
        spec = trained['patches'][arm]
        patch = directory / 'fit' / spec['file']
        gate1_data._check(patch, spec['sha256'])
        patch_sha = spec['sha256']
    output = directory / (arm+'.json')
    if output.exists():
        record = preflight._json(output)
        if record['development_registration_sha256'] != pin or record['patch_sha256'] != patch_sha:
            raise ValueError('different arm receipt already exists')
        return record
    try:
        predict = None
        if arm != 'price':
            for name, delta in dev_fdkv_surgery.load_lowrank_patch(patch).items():
                adapter.apply_delta(name, delta)
            predict = adapter.predict_cardinalities
        with _tpcds(plan) as client:
            with closing(_private_db(directory, 'val_judge', pin)) as db:
                val, _ = _role_scores(client, db, 'val_judge', stats, predict, policy['quotas']['val_judge'])
            with closing(_private_db(directory, 'golden', pin)) as db:
                native, q = _role_scores(client, db, 'golden', stats, predict, policy['quotas']['golden'])
        _, _, imdb_evaluate = imdb_development_golden(RUNTIME/'day1', preflight.CHECKPOINT, RUNTIME/'day2/imdb-replay-r2')
        imdb = imdb_evaluate(predict, pool_root_q_errors=q if len(q['baseline']) == 500 else None)
    finally:
        adapter.rollback()
    gate1_data._check(preflight.CHECKPOINT, preflight.WEIGHT_SHA)
    gold = native['root']
    regressions = None if None in (imdb['plan_regressions'],gold['plan_regressions']) else imdb['plan_regressions']+gold['plan_regressions']
    ratio = imdb.get('pooled_700_q_error_p50_ratio')
    record = {'development_registration_sha256': pin, 'arm': arm, 'patch_sha256': patch_sha, 'val_judge': val,
              'golden_tpcds': gold, 'golden_imdb': imdb, 'golden_700': {'plan_regressions': regressions,
              'q_error_p50_ratio':ratio,'zero_regressions':None if regressions is None else regressions==0},
              'evaluation_inputs':{r:gate1_data._digest(directory/r/'evidence.sqlite') for r in ('val_judge','golden')},
              'fit_receipt_sha256':gate1_data._digest(directory/'fit/report.json'),
              'official_checkpoint_sha256':preflight.WEIGHT_SHA, 'rollback_called':True}
    if policy.get('isolated_offline'):
        record.update(scope='isolated offline comparison', deployment_eligible=False,
                      source_registration_sha256=policy['source_registration_sha256'])
    preflight._save(output, record)
    return record


def summarize(directory, pin):
    policy, _ = _load(directory, pin)
    roles = {r:preflight._json(directory/r/'receipt.json') for r in ROLES}
    trained = fit(directory, pin)
    results = {arm:preflight._json(directory/(arm+'.json')) for arm in ['price', *trained['patches']]}
    if any(r['development_registration_sha256'] != pin for r in [*roles.values(),*results.values()]):
        raise ValueError('mixture of experimental registrations')
    report = {'scope':'same-database development only', 'development_registration_sha256':pin,
            'exports':roles, 'fit':trained, 'arms':results, 'all_export_quotas_met':all(v['quota_met'] for v in roles.values()),
            'full_native_coverage':all(all(group['p_error'] is not None for group in [r['val_judge']['root'],
             r['val_judge']['subquery'],r['golden_imdb'],r['golden_tpcds']]) for r in results.values())}
    if policy.get('isolated_offline'):
        paired = policy['paired_input_sha256']
        if (any(roles[role]['sqlite_sha256'] != paired[role] for role in ROLES)
                or any(r['evaluation_inputs'] != {k:paired[k] for k in ('val_judge','golden')} for r in results.values())
                or trained['fit_inputs'] != {k:paired[k] for k in ('support','golden')}):
            raise ValueError('isolated evidence does not match the registered comparison')
        report.update(scope='isolated offline comparison', deployment_eligible=False, production_merges=0,
                      source_registration_sha256=policy['source_registration_sha256'])
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('register','register-isolated','export','fit','score','summarize'))
    cli.add_argument('--directory',type=Path,required=True)
    cli.add_argument('--reference', type=Path)
    cli.add_argument('--sha256')
    cli.add_argument('--role',choices=ROLES)
    cli.add_argument('--arm')
    cli.add_argument('--profile', choices=('ticket-quantity','business-ranges'), default='ticket-quantity')
    args = cli.parse_args()
    args.directory = args.directory.resolve()
    if args.command == 'register':
        print(preflight._save(args.directory/'registration.json',register(args.profile)))
        return
    if args.command == 'register-isolated':
        if args.reference is None:
            cli.error('register-isolated needs --reference')
        print(register_isolated(args.directory, args.reference))
        return
    if not args.sha256:
        cli.error('--sha256 is required for a registered run')
    if args.command == 'export' and args.role:
        result = export_role(args.directory,args.sha256,args.role)
        print(args.role,result['selected'],result['quota_met'])
    elif args.command == 'fit':
        result = fit(args.directory,args.sha256)
        print('produced',list(result['patches']),'skipped',list(result['skipped']))
    elif args.command == 'score' and args.arm:
        print(score(args.directory,args.sha256,args.arm)['arm'])
    elif args.command == 'summarize':
        print(preflight._save(args.directory/'report.json',summarize(args.directory,args.sha256)))
    else:
        cli.error('export needs --role and score needs --arm')


if __name__ == '__main__':
    main()
