"""Build a registered support-only five-table panel and audit joint plan sensitivity."""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from cardest_doctor.framework.pg_audit import _audit_row, digest, native_replay_method
from cardest_doctor.integration.audit_inputs import _select, _semantic_key, parse_subquery
from price.sql import Column, Join, Query, parse_sql
from price.stats import DatabaseStats
from tools import wsp_joint_oracle_probe as common
from tools import wsp_p1_same_db as sales
from tools import wsp_same_db_export as export
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.core.subquery_data import render_count_sql
from wsp_card.runs.gate3_judge import _ReplayCache, _native_rows

PROJECT, RUNTIME = common.PROJECT, common.RUNTIME
DEFAULT_OUTPUT = RUNTIME / 'sales-five-plan-r1/measurement'
SELECTION = RUNTIME / 'p1-sales-nonzero-high-r1/selected-queries.json'
SELECTION_SHA = 'db9b6dc8b43b9a29ca3339dca2ce744869c22855518ce1f5022ddd95b97684ef'
LINEAGE = {
    RUNTIME / 'p1-sales-local-r1/draw-manifest.json': '8bd467276db8ff717bff129c7d47136d8eb18ec76d930ebe94ce003960a23a68',
    RUNTIME / 'p1-sales-targeted-r1/targeted-manifest.json': '52e311211da451ea5f1c8ae0aceb6cca37c583f3bd1d9de2e5dd2d7cab1f7c7c',
    RUNTIME / 'p1-sales-nonzero-high-r1/targeted-manifest.json': 'f90092389b0611a28bcddbf996ccb3b537c612b4eed965f9a2da3b442f39e104',
}
STATS = RUNTIME / 'p1-catalog-sales-r1/support-stats'
STATS_RECEIPT_SHA = '6ecfbfc74e930e86deb5ddad08a96751bd259f9ae194400dc3e50fccc7712c2a'
CHECKPOINT = PROJECT / 'price_repro/artifacts/official/results/model_params.pth'
WEIGHT_SHA = '4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92'
ROLE_PLAN = RUNTIME / 'p1-catalog-sales-r1/registration.json'
ROLE_PLAN_SHA = 'cb240fb60207786e0c386616466d2685a684b66bbf2c8371f42da9d29516f4b8'
ENGINE_SHA256 = common.ENGINE_SHA256
SALES_FACT, SALES_EDGES, SALES_NULL = sales._SALES_FACT, sales._SALES_EDGES, sales._SALES_NULL
SUPPORT = {'call_center', 'catalog_page', 'catalog_returns', 'catalog_sales', 'reason', 'ship_mode', 'warehouse'}
FORBIDDEN = {'customer', 'customer_address', 'household_demographics', 'income_band', 'store', 'store_returns',
             'promotion', 'web_sales', 'web_site', 'customer_demographics', 'date_dim', 'item', 'time_dim', 'web_page', 'web_returns'}
ARMS = ('baseline', 'joint_high_error', 'full_truth')
POLICY = {
    'original_rows': 512, 'original_triplets': 192, 'legacy_sources': 349,
    'panel': 'retain all original five-table SQL; extend three-table SQL with missing registered FK joins and no predicates; semantic deduplication retains every original mapping',
    'isolation': 'merge complete parent identity and all overlapping legacy source sets; support roles only',
    'joint': 'abs(ln(max(base,10))-ln(max(truth,10)))>2; every native key with at least two tables and a strict root-table subset',
    'full_truth': 'replace every certified native key, including root and singleton; PostgreSQL full-truth reference, not a global optimum claim',
    'sensitive': 'baseline root P-error strictly above 1.05 and joint candidate cost strictly below 0.95 times baseline',
    'spotchecks': 'after native discovery and before counts/predictions: two lowest SHA256 canonical SQL per width 1..5, at most ten; missing strata reported',
    'prediction': 'singleton baseline=PG; multitable original PRICE; invalid predictions retained and not clamped',
    'operations': 'existing read-only live snapshot checks including 24 physical table counts; certify support native truth with authenticated exact arrays and fixed native COUNT spotchecks; no API or training',
}


def build_parent_panel(selected, lineage, *, expected_rows=512, expected_triplets=192, expected_sources=349):
    queries, triplets = selected['queries'], selected['triplets']
    if len(queries) != expected_rows or len(triplets) != expected_triplets:
        raise ValueError('original panel denominator differs')
    if any(target not in queries or len(peers) != 2 or len(set(peers)) != 2
           or target in peers or any(peer not in queries for peer in peers) for target, peers in triplets.items()):
        raise ValueError('original triplet membership differs')
    fact, edges = SALES_FACT, SALES_EDGES
    domain = {fact, *(dim for dim, _, _ in edges)}
    by_semantic, mapping, sources = {}, {}, set()
    for ordinal, (sid, row) in enumerate(queries.items()):
        sql = row['sql']
        if sha256(sql.encode()).hexdigest() != sid:
            raise ValueError('original SQL fingerprint differs')
        query = parse_sql(sql)
        tables = set(query.tables)
        if fact not in tables or not tables <= domain or len(tables) not in (3, 5):
            raise ValueError('support panel contains an unregistered table structure')
        expected = {frozenset((Column(fact, fk), Column(dim, pk))) for dim, fk, pk in edges if dim in tables}
        if {frozenset((join.left, join.right)) for join in query.joins} != expected:
            raise ValueError('panel join differs from the registered FK star')
        own = set(lineage.get(sid, ()))
        if not own or any(not isinstance(value, str) or not value for value in own):
            raise ValueError('original source lineage is missing')
        sources.update(own)
        extended = len(tables) == 3
        joined = tuple(query.joins) + tuple(Join(Column(fact, fk), Column(dim, pk))
                                            for dim, fk, pk in edges if dim not in tables)
        parent = Query(tuple(sorted(domain)), joined, query.filters)
        parent_sql = render_count_sql(parent) if extended else sql
        semantic = _semantic_key(parent)
        uid = sha256(semantic.encode()).hexdigest()
        mapping[sid] = uid
        entry = by_semantic.setdefault(semantic, {'uid': uid, 'sql': parent_sql, 'original_ids': [],
                                                  'legacy_sources': set(), '_priority': (extended, ordinal)})
        if (extended, ordinal) < entry['_priority']:
            entry['sql'], entry['_priority'] = parent_sql, (extended, ordinal)
        entry['original_ids'].append(sid)
        entry['legacy_sources'].update(own)
    if len(sources) != expected_sources:
        raise ValueError('original legacy source denominator differs')
    roots = sorted(by_semantic.values(), key=lambda row: row['uid'])
    parents = {}

    def find(value):
        parents.setdefault(value, value)
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    for root in roots:
        labels = ['root:' + root['uid'], *('source:' + source for source in sorted(root['legacy_sources']))]
        anchor = find(labels[0])
        for label in labels[1:]:
            parents[find(label)] = find(anchor)
        root.pop('_priority')
        root['legacy_sources'] = sorted(root['legacy_sources'])
    components = {}
    for label in parents:
        components.setdefault(find(label), []).append(label)
    group_ids = {leader: digest(sorted(labels)) for leader, labels in components.items()}
    for root in roots:
        root['source_group'] = group_ids[find('root:' + root['uid'])]
    return {'original_order': list(queries), 'original_to_parent': mapping, 'triplets': triplets,
            'original_rows': expected_rows, 'legacy_source_count': len(sources),
            'source_group_count': len(components), 'root_count': len(roots), 'roots': roots}


class SalesCounts:
    """Exact FK-star counts over authenticated integer/cents source projections."""
    def __init__(self, tables, *, fact=SALES_FACT, edges=SALES_EDGES, money_columns=(), null_sentinel=SALES_NULL):
        self.tables, self.fact, self.edges, self.null = tables, fact, tuple(edges), null_sentinel
        self.money = set(money_columns)
        self.sizes, self.lookup, self.valid, self.memo = {}, {}, {}, OrderedDict()
        for table, columns in tables.items():
            lengths = set()
            for values in columns.values():
                if np.asarray(values).ndim != 1 or np.asarray(values).dtype.kind not in 'iu':
                    raise ValueError('exact source columns must be one-dimensional integer arrays')
                lengths.add(len(values))
            if len(lengths) != 1:
                raise ValueError('source column lengths differ')
            self.sizes[table] = lengths.pop()
        if fact not in tables or set(tables) != {fact, *(dim for dim, _, _ in self.edges)}:
            raise ValueError('counter tables differ from the registered star')
        for dim, fk, pk in self.edges:
            primary = self.column(dim, pk)
            if np.any(primary == self.null) or np.unique(primary).size != primary.size:
                raise ValueError('dimension primary keys must be unique and non-null')
            foreign = self.column(fact, fk)
            order = np.argsort(primary)
            if len(order):
                positions = np.minimum(np.searchsorted(primary[order], foreign), len(order) - 1)
                self.lookup[dim] = order[positions]
                matched = (foreign != self.null) & (primary[order][positions] == foreign)
            else:
                self.lookup[dim] = np.zeros(len(foreign), dtype=np.int64)
                matched = np.zeros(len(foreign), dtype=bool)
            self.valid[dim] = self.packed(matched)

    def column(self, table, name):
        try:
            return np.asarray(self.tables[table][name])
        except KeyError as error:
            raise ValueError('query column is outside the authenticated projection') from error

    @staticmethod
    def packed(mask):
        return int.from_bytes(np.packbits(mask, bitorder='little').tobytes(), 'little')

    def predicate(self, predicate):
        table, name, op = predicate.column.table, predicate.column.name, predicate.op
        if op not in ('=', '!=', '<>', '<', '<=', '>', '>='):
            raise ValueError('unsupported exact predicate operator')
        value = Decimal(str(predicate.value)) * (100 if name in self.money or (table, name) in self.money else 1)
        vector = self.column(table, name)
        if not value.is_finite():
            raise ValueError('predicate bound must be finite')
        lower, upper = int(value.to_integral_value(rounding=ROUND_FLOOR)), int(value.to_integral_value(rounding=ROUND_CEILING))
        if op in ('=', '!=', '<>'):
            mask = vector == lower if lower == upper else np.zeros(len(vector), dtype=bool)
            if op != '=':
                mask = ~mask
        elif op == '<':
            mask = vector < upper
        elif op == '<=':
            mask = vector <= lower
        elif op == '>':
            mask = vector > lower
        else:
            mask = vector >= upper
        return mask & (vector != self.null)

    @torch.no_grad()
    def count(self, query):
        tables = set(query.tables)
        if not tables or not tables <= self.tables.keys():
            raise ValueError('query tables are outside the support star')
        if len(tables) == 1 and self.fact not in tables:
            if query.joins:
                raise ValueError('singleton query has joins')
            table, = tables
            mask = np.ones(self.sizes[table], dtype=bool)
            for predicate in query.filters:
                if predicate.column.table != table:
                    raise ValueError('predicate refers to an absent table')
                mask &= self.predicate(predicate)
            return int(mask.sum())
        if self.fact not in tables:
            raise ValueError('multitable queries must contain the registered fact')
        expected = {frozenset((Column(self.fact, fk), Column(dim, pk))) for dim, fk, pk in self.edges if dim in tables}
        if {frozenset((join.left, join.right)) for join in query.joins} != expected:
            raise ValueError('query joins differ from the registered FK edges')
        mask = (1 << self.sizes[self.fact]) - 1
        for dim, _, _ in self.edges:
            if dim in tables:
                mask &= self.valid[dim]
        for predicate in query.filters:
            table = predicate.column.table
            if table not in tables:
                raise ValueError('predicate refers to an absent table')
            key = table, predicate.column.name, predicate.op, str(predicate.value)
            if key not in self.memo:
                values = self.predicate(predicate)
                if table != self.fact:
                    values = values[self.lookup[table]] if self.sizes[table] else np.zeros(self.sizes[self.fact], dtype=bool)
                self.memo[key] = self.packed(values)
                if len(self.memo) > 128:
                    self.memo.popitem(last=False)
            self.memo.move_to_end(key)
            mask &= self.memo[key]
        return mask.bit_count()


def _bindings():
    common._check(SELECTION, SELECTION_SHA)
    common._check(ROLE_PLAN, ROLE_PLAN_SHA)
    roles = {name: set(tables) for name, tables in json.loads(ROLE_PLAN.read_bytes())['roles'].items()}
    if (set(roles) != {'support', 'val_judge', 'golden', 'new_frozen_test'} or roles['support'] != SUPPORT
            or set.union(*(tables for name, tables in roles.items() if name != 'support')) != FORBIDDEN
            or any(left & right for name, left in roles.items() for other, right in roles.items() if name != other)):
        raise ValueError('registered physical table roles differ or intersect')
    common._check(STATS / 'receipt.json', STATS_RECEIPT_SHA)
    receipt = json.loads((STATS / 'receipt.json').read_bytes())
    files = {str(SELECTION): SELECTION_SHA, str(ROLE_PLAN): ROLE_PLAN_SHA, str(STATS / 'receipt.json'): STATS_RECEIPT_SHA,
             str(STATS / 'stats.json'): receipt['stats_sha256'], str(CHECKPOINT): WEIGHT_SHA}
    files.update({str(path): value for path, value in LINEAGE.items()})
    files.update({str(STATS / (table + '.npy')): value for table, value in receipt['array_sha256'].items()})
    common._check(common.PROVISION, common.PROVISION_SHA256)
    common._check(common.ENGINE, common.ENGINE_SHA256)
    files.update({str(common.PROVISION): common.PROVISION_SHA256, str(common.ENGINE): common.ENGINE_SHA256})
    provision = json.loads(common.PROVISION.read_bytes())
    files.update(provision['binary_sha256'])
    files.update({str(common.ENGINE.parent / 'pg13-replay' / name): value
                  for name, value in json.loads(common.ENGINE.read_bytes())['sha256'].items()})
    for path, value in files.items():
        common._check(path, value)
    source_names = set(common.SOURCE_FILES) | {'tools/wsp_plan_sensitive_workload.py', 'tools/wsp_p1_same_db.py',
        'tools/wsp_prepare.py', 'price/features.py', 'price/stats.py', 'price/data.py', 'price/model.py',
        'price/engine.py', 'wsp_card/adapters/__init__.py', 'wsp_card/adapters/price_adapter.py',
        'wsp_card/adapters/base.py', 'wsp_card/core/subquery_data.py'}
    sources = {str(PROJECT / 'price_repro' / name): common._hash(PROJECT / 'price_repro' / name) for name in source_names}
    return {'files': files, 'sources': sources, 'runtime': str(common.PROVISION.parent),
            'stats': str(STATS), 'checkpoint': str(CHECKPOINT), 'selection': str(SELECTION)}


@torch.no_grad()
def register(directory, *, device='cpu'):
    if device not in ('cpu', 'cuda'):
        raise ValueError('device must be registered as cpu or cuda')
    bindings = _bindings()
    directory = Path(directory).resolve()
    directory.mkdir(mode=0o700, exist_ok=False)
    return common._write(directory / 'registration.json', {'schema': 1, 'policy': POLICY, 'device': device,
        'support_tables': sorted(SUPPORT), 'forbidden_tables': sorted(FORBIDDEN), 'bindings': bindings})


def load_registration(directory, fingerprint):
    directory = Path(directory)
    common._check(directory / 'registration.json', fingerprint)
    registered = common._read_private(directory / 'registration.json')
    if (registered['schema'] != 1 or registered['policy'] != POLICY or registered['support_tables'] != sorted(SUPPORT)
            or registered['forbidden_tables'] != sorted(FORBIDDEN) or registered['device'] not in ('cpu', 'cuda')):
        raise ValueError('registered workload policy differs')
    for group in ('files', 'sources'):
        for path, expected in registered['bindings'][group].items():
            common._check(path, expected)
    return registered


def _stage(directory, name, fingerprint, registration):
    path = Path(directory) / name
    common._check(path, fingerprint)
    value = common._read_private(path)
    if value['registration_sha256'] != registration:
        raise ValueError('stage belongs to another registration')
    return value


@torch.no_grad()
def panel(directory, registration_sha256):
    registered = load_registration(directory, registration_sha256)
    selected = json.loads(Path(registered['bindings']['selection']).read_bytes())
    lineage = {}
    for path in LINEAGE:
        for sid, row in json.loads(path.read_bytes())['queries'].items():
            if sid in selected['queries']:
                if row['sql'] != selected['queries'][sid]['sql']:
                    raise ValueError('source manifest SQL differs')
                lineage.setdefault(sid, set()).update(row['parents'])
    value = build_parent_panel(selected, lineage)
    return common._write(Path(directory) / 'panel.json', {'registration_sha256': registration_sha256, **value})


def _counter(stats_directory):
    receipt = json.loads((Path(stats_directory) / 'receipt.json').read_bytes())
    tables = {}
    for table, names in receipt['columns'].items():
        path = Path(stats_directory) / (table + '.npy')
        common._check(path, receipt['array_sha256'][table])
        matrix = np.load(path, mmap_mode='r', allow_pickle=False)
        tables[table] = {name: matrix[index] for index, name in enumerate(names)}
    return SalesCounts(tables, money_columns=sales._SALES_MONEY, null_sentinel=receipt['missing_sentinel'])


def spotchecks(statements):
    groups = {width: [] for width in range(1, 6)}
    for sql in statements:
        groups[len(parse_sql(sql).tables)].append(sql)
    return {'sql': [sql for width in groups for sql in sorted(groups[width], key=lambda text: sha256(text.encode()).hexdigest())[:2]],
            'missing_widths': [width for width in groups if not groups[width]]}


@torch.no_grad()
def complete_native_evidence(directory, registration_sha256, panel_sha256):
    assert not torch.is_grad_enabled()
    directory = Path(directory)
    registered = load_registration(directory, registration_sha256)
    parents = _stage(directory, 'panel.json', panel_sha256, registration_sha256)
    stats = DatabaseStats.load(Path(registered['bindings']['stats']) / 'stats.json')
    counter = _counter(registered['bindings']['stats'])
    adapter = PRICEAdapter.from_checkpoint(registered['bindings']['checkpoint'], device=registered['device'])
    native, statements = {}, {}
    with export._tpcds({'runtime': registered['bindings']['runtime']}) as client:
        for index, root in enumerate(parents['roots'], 1):
            root_key, mapping = export._native(client, root['sql'], parse_sql(root['sql'], stats.schema), stats.schema)
            for sql in mapping.values():
                if not set(parse_sql(sql).tables) <= set(sales._SALES_FIELDS):
                    raise ValueError('native discovery escaped the registered support star')
                statements.setdefault(sql, None)
            native[root['uid']] = {'root_key': root_key, 'native': mapping}
            print(json.dumps({'phase': 'native', 'completed': index, 'expected': parents['root_count']}), flush=True)
        checks = spotchecks(statements)
        native_pin = common._write(directory / 'native-panel.json', {'registration_sha256': registration_sha256,
            'panel_sha256': panel_sha256, 'native': native, 'spotchecks': checks, 'statement_order': sorted(statements)})
        ordered = sorted(statements)
        for offset in range(0, len(ordered), 96):
            batch = ordered[offset:offset + 96]
            multi, examples = [], []
            for sql in batch:
                query = parse_sql(sql, stats.schema)
                pg, truth = export.estimate(client.cursor, query), counter.count(query)
                upper = math.prod(stats.sizes[table] for table in query.tables)
                if not 0 <= truth <= upper:
                    raise ValueError('exact count exceeds physical bounds')
                checked = sql in checks['sql']
                actual_count = None
                if checked:
                    client.cursor.execute(_select(query, True))
                    actual_row = tuple(client.cursor.fetchone())
                    if actual_row != (truth,):
                        raise ValueError('independent native COUNT differs from exact projection')
                    actual_count = int(actual_row[0])
                obs = {'pg': pg, 'truth': truth, 'upper': upper, 'width': len(query.tables),
                       'baseline': float(pg) if len(query.tables) == 1 else None, 'direct_count_checked': checked,
                       'direct_count_actual': actual_count}
                statements[sql] = obs
                if len(query.tables) > 1:
                    multi.append(sql)
                    examples.append(export._example(sql, pg, stats))
            predictions = adapter.predict_cardinalities(examples) if examples else ()
            for sql, prediction in zip(multi, predictions, strict=True):
                valid = common._number(float(prediction)) and prediction <= statements[sql]['upper']
                statements[sql]['baseline'] = float(prediction) if valid else None
                statements[sql]['status'] = 'verified' if valid else 'invalid_prediction'
            print(json.dumps({'phase': 'evidence', 'completed': min(offset + 96, len(ordered)), 'expected': len(ordered)}), flush=True)
    return common._write(directory / 'evidence.json', {'registration_sha256': registration_sha256,
        'panel_sha256': panel_sha256, 'native_panel_sha256': native_pin, 'native': native,
        'statements': statements, 'spotchecks': checks, 'device': registered['device']})


def build_vectors(panel_roots, native_by_root, statements):
    if set(native_by_root) != {root['uid'] for root in panel_roots}:
        raise ValueError('native root set differs from the locked panel')
    if set(statements) != {sql for descriptor in native_by_root.values() for sql in descriptor['native'].values()}:
        raise ValueError('statement set differs from complete native discovery')
    roots = []
    for panel_root in panel_roots:
        uid, sql = panel_root['uid'], panel_root['sql']
        descriptor = native_by_root[uid]
        root_key, native = descriptor['root_key'], descriptor['native']
        parent_tables = set(parse_sql(sql).tables)
        baseline, truth, upper, qualifying, invalid, aliases = {}, {}, {}, [], [], {}
        for key, canonical in sorted(native.items()):
            query = parse_sql(canonical)
            if not set(query.tables) <= parent_tables:
                raise ValueError('native query contains tables outside its parent')
            if _semantic_key(parse_subquery(key, None)) != _semantic_key(query):
                raise ValueError('native mapping semantics differ')
            obs = statements[canonical]
            if not common._number(obs['truth'], integer=True) or not common._number(obs['upper'], integer=True) or obs['truth'] > obs['upper']:
                raise ValueError('certified truth or bound is invalid')
            if not common._number(obs['pg']) or obs.get('width', len(query.tables)) != len(query.tables):
                raise ValueError('native PG input or width is invalid')
            valid = common._number(obs['baseline']) and obs['baseline'] <= obs['upper']
            baseline[key], truth[key], upper[key] = float(obs['baseline']) if valid else None, obs['truth'], obs['upper']
            identity = _semantic_key(query)
            comparable = baseline[key], obs['pg'], truth[key], upper[key]
            if aliases.setdefault(identity, comparable) != comparable:
                raise ValueError('same-semantic native aliases have inconsistent observations')
            if not valid:
                invalid.append(key)
            elif key != root_key and len(query.tables) >= 2 and set(query.tables) < parent_tables and common.high_error(baseline[key], truth[key]):
                qualifying.append(key)
        status = 'invalid' if invalid else 'verified'
        _prepare(AuditItem(uid, 'support', 'root', sql, root_key, truth,
                          {key: 0. for key in truth}, {key: 0. for key in truth}, upper))
        joint = None if invalid else dict(baseline)
        if joint is not None:
            joint.update({key: float(truth[key]) for key in qualifying})
            _prepare(AuditItem(uid, 'support', 'root', sql, root_key, truth, baseline, baseline, upper))
        cases = [{'arm': arm, 'candidate': candidate, 'candidate_sha256': digest(candidate) if candidate is not None else None}
                 for arm, candidate in (('baseline', None if invalid else baseline), ('joint_high_error', joint),
                     ('full_truth', None if invalid else {key: float(value) for key, value in truth.items()}))]
        roots.append({**panel_root, 'status': status, 'root_key': root_key, 'baseline': baseline, 'truth': truth,
                      'upper': upper, 'high_error_keys': qualifying, 'invalid_native_keys': invalid, 'cases': cases})
    return {'root_count': len(roots), 'case_count': 3 * len(roots), 'roots': roots}


def _locked_evidence(directory, registered, registration_sha256, panel_sha256, evidence_sha256):
    parents = _stage(directory, 'panel.json', panel_sha256, registration_sha256)
    evidence = _stage(directory, 'evidence.json', evidence_sha256, registration_sha256)
    native = _stage(directory, 'native-panel.json', evidence['native_panel_sha256'], registration_sha256)
    if (evidence['panel_sha256'] != panel_sha256 or native['panel_sha256'] != panel_sha256
            or native['native'] != evidence['native'] or native['statement_order'] != sorted(evidence['statements'])
            or native['spotchecks'] != evidence['spotchecks'] or evidence['spotchecks'] != spotchecks(evidence['statements'])
            or evidence['device'] != registered['device']):
        raise ValueError('native evidence differs from its discovery lock')
    if {sql for sql, obs in evidence['statements'].items() if obs['direct_count_checked']} != set(native['spotchecks']['sql']):
        raise ValueError('native COUNT checks differ from the registered sample')
    for obs in evidence['statements'].values():
        actual = obs['direct_count_actual']
        if (obs['direct_count_checked'] and (not common._number(actual, integer=True) or actual != obs['truth'])
                or not obs['direct_count_checked'] and actual is not None):
            raise ValueError('native COUNT receipt differs from certified truth')
    return parents, evidence


@torch.no_grad()
def vectors(directory, registration_sha256, panel_sha256, evidence_sha256):
    registered = load_registration(directory, registration_sha256)
    parents, evidence = _locked_evidence(directory, registered, registration_sha256, panel_sha256, evidence_sha256)
    protocol = build_vectors(parents['roots'], evidence['native'], evidence['statements'])
    return common._write(Path(directory) / 'vectors.json', {'registration_sha256': registration_sha256,
        'panel_sha256': panel_sha256, 'evidence_sha256': evidence_sha256, 'protocol': protocol})


def _locked_vectors(directory, registration_sha256, vectors_sha256):
    registered = load_registration(directory, registration_sha256)
    value = _stage(directory, 'vectors.json', vectors_sha256, registration_sha256)
    parents, evidence = _locked_evidence(directory, registered, registration_sha256,
                                        value['panel_sha256'], value['evidence_sha256'])
    if value['protocol'] != build_vectors(parents['roots'], evidence['native'], evidence['statements']):
        raise ValueError('vectors differ from complete native evidence')
    return registered, value


@torch.no_grad()
def measure_protocol(client, protocol, write_root):
    assert not torch.is_grad_enabled()
    if native_replay_method(client.deployment) is None or client.deployment.get('deployment_manifest_sha256') != common.ENGINE_SHA256:
        raise ValueError('registered V7 replay engine required')
    for index, root in enumerate(protocol['roots'], 1):
        cache, rows, costs_by_plan = _ReplayCache(common.ENGINE_SHA256), [], {}
        for case in root['cases']:
            row = {'arm': case['arm'], 'candidate_sha256': case['candidate_sha256']}
            if root['status'] != 'verified':
                row['status'] = root['status']
            else:
                item = AuditItem(root['uid'], 'support', 'root', root['sql'], root['root_key'],
                                 root['truth'], root['baseline'], case['candidate'], root['upper'])
                measured, refused, reasons = _native_rows(client, (item,), allow_frozen=False, cache=cache, record_cache=True)
                if refused:
                    if refused != 1 or measured:
                        raise ValueError('ambiguous replay refusal')
                    row.update(status='refused', reasons=dict(reasons))
                else:
                    if len(measured) != 1:
                        raise ValueError('native result is incomplete')
                    value, = measured
                    for arm, identity in value['plan_digests'].items():
                        if costs_by_plan.setdefault(identity, value['true_costs'][arm]) != value['true_costs'][arm]:
                            raise ValueError('identical physical plan costs differ')
                    row.update(status='verified', measured=value)
            rows.append(row)
        events = [{'sql': key[0], 'estimate_sha256': key[1], 'truth_sha256': key[2], 'event': value}
                  for key, value in sorted(cache.measurements.items())]
        write_root(index, {'uid': root['uid'], 'observations': rows, 'measurements': events, 'deployment': client.deployment})


@torch.no_grad()
def measure(directory, registration_sha256, vectors_sha256):
    directory = Path(directory)
    registered, value = _locked_vectors(directory, registration_sha256, vectors_sha256)
    if any(directory.glob('root-*.json')):
        raise ValueError('measurement output already exists')
    files = []

    def write_root(index, evidence):
        evidence.update(registration_sha256=registration_sha256, vectors_sha256=vectors_sha256)
        name = f'root-{index:04d}.json'
        pin = common._write(directory / name, evidence)
        files.append({'file': name, 'sha256': pin})
        print(json.dumps({'completed': index, 'expected': value['protocol']['root_count'],
                          'statuses': dict(Counter(row['status'] for row in evidence['observations']))}), flush=True)

    with export._tpcds({'runtime': registered['bindings']['runtime']}) as client:
        measure_protocol(client, value['protocol'], write_root)
    return common._write(directory / 'results.json', {'registration_sha256': registration_sha256,
        'vectors_sha256': vectors_sha256, 'roots': files})


def summarize_records(protocol, records):
    if any(index not in range(1, protocol['root_count'] + 1) for index in records):
        raise ValueError('unregistered root result')
    rows, sensitive = [], 0
    for index, root in enumerate(protocol['roots'], 1):
        record = records.get(index)
        observations, events, method = {}, {}, None
        if record is not None:
            method = native_replay_method(record['deployment'])
            if method is None or record['deployment'].get('deployment_manifest_sha256') != ENGINE_SHA256:
                raise ValueError('record deployment differs from the registered V7 engine')
            for observation in record['observations']:
                if observation['arm'] in observations:
                    raise ValueError('duplicate observation arm')
                observations[observation['arm']] = observation
            allowed = {case['candidate_sha256'] for case in root['cases']} | {digest(root['truth'])}
            for entry in record['measurements']:
                key = entry['sql'], entry['estimate_sha256'], entry['truth_sha256']
                if key in events:
                    raise ValueError('duplicate cached replay event')
                if key[0] != root['sql'] or key[1] not in allowed or key[2] != digest(root['truth']):
                    raise ValueError('cached replay event is outside registered vectors')
                events[key] = entry['event']
            if record['uid'] != root['uid'] or set(observations) != set(ARMS):
                raise ValueError('root evidence identity or arms differ')
        by_arm, costs_by_plan, audited_events = {}, {}, set()
        for case in root['cases']:
            observation = observations.get(case['arm'])
            row = {'arm': case['arm'], 'status': 'unavailable', 'no_eligible_keys': not root['high_error_keys']}
            if observation is not None:
                if observation['candidate_sha256'] != case['candidate_sha256']:
                    raise ValueError('candidate vector fingerprint differs')
                row['status'] = observation['status']
                if row['status'] not in ('verified', 'refused', 'invalid', 'unavailable'):
                    raise ValueError('unknown measurement status')
                if row['status'] == 'verified':
                    _, query_row, cards = _prepare(AuditItem(root['uid'], 'support', 'root', root['sql'], root['root_key'],
                                                  root['truth'], root['baseline'], case['candidate'], root['upper']))
                    plans = {arm: events[root['sql'], digest(cards[arm]), digest(cards['truth'])] for arm in ('baseline', 'candidate', 'truth')}
                    audited_events.update((root['sql'], digest(cards[arm]), digest(cards['truth']))
                                          for arm in ('baseline', 'candidate', 'truth'))
                    identities, costs = _audit_row(query_row, {'subqueries': list(root['truth']), 'cards': cards, 'plans': plans},
                                                   method=method)
                    if observation['measured']['plan_digests'] != identities or observation['measured']['true_costs'] != costs:
                        raise ValueError('summary differs from replay events')
                    for arm, identity in identities.items():
                        if costs_by_plan.setdefault(identity, costs[arm]) != costs[arm]:
                            raise ValueError('identical physical plan costs differ')
                    row.update(cost_ratio=costs['candidate'] / costs['baseline'], baseline_p_error=costs['baseline'] / costs['truth'],
                        candidate_p_error=costs['candidate'] / costs['truth'], plan_changed=identities['candidate'] != identities['baseline'],
                        improvement_gt_5pct=costs['candidate'] < .95 * costs['baseline'], regression_gt_5pct=costs['candidate'] > 1.05 * costs['baseline'])
            rows.append(row)
            by_arm[case['arm']] = row
        if set(events) != audited_events:
            raise ValueError('cached replay events are not completely audited')
        joint = by_arm['joint_high_error']
        sensitive += joint['status'] == 'verified' and joint['baseline_p_error'] > 1.05 and joint['improvement_gt_5pct']
    arms = {}
    for arm in ARMS:
        members = [row for row in rows if row['arm'] == arm]
        good = [row for row in members if row['status'] == 'verified']
        counts = Counter(row['status'] for row in members)
        metrics = {'n': len(good), **{key: common._quantiles([row[key] for row in good])
                   for key in ('cost_ratio', 'baseline_p_error', 'candidate_p_error')},
                   **{key: sum(row[key] for row in good) for key in ('plan_changed', 'improvement_gt_5pct', 'regression_gt_5pct')},
                   'p_error_below_one': sum(row['candidate_p_error'] < 1 for row in good)}
        arms[arm] = {'coverage': {'expected': len(members), 'attempted': counts['verified'] + counts['refused'],
                     **{status: counts[status] for status in ('verified', 'refused', 'invalid', 'unavailable')}},
                     'joint_no_eligible_roots': sum(row['no_eligible_keys'] for row in members) if arm == 'joint_high_error' else 0,
                     'verified_only': metrics, 'all_registered': metrics if len(good) == len(members) else None}
    return {'groups': {'overall': {'roots_expected': protocol['root_count'], 'sensitive_roots': int(sensitive),
                                  'sensitivity_rule': POLICY['sensitive'], 'arms': arms}}}


def summary(directory, registration_sha256, vectors_sha256, results_sha256):
    directory = Path(directory)
    _, vectors_value = _locked_vectors(directory, registration_sha256, vectors_sha256)
    results = _stage(directory, 'results.json', results_sha256, registration_sha256)
    if results['vectors_sha256'] != vectors_sha256 or len(results['roots']) != vectors_value['protocol']['root_count']:
        raise ValueError('measurement index differs from locked vectors')
    records = {}
    for index, item in enumerate(results['roots'], 1):
        if item['file'] != f'root-{index:04d}.json':
            raise ValueError('root result order differs')
        record = _stage(directory, item['file'], item['sha256'], registration_sha256)
        if record['vectors_sha256'] != vectors_sha256:
            raise ValueError('root result belongs to another vector lock')
        records[index] = record
    public = {'registration_sha256': registration_sha256, 'vectors_sha256': vectors_sha256,
              'results_sha256': results_sha256,
              **summarize_records(vectors_value['protocol'], records)}
    target = directory / 'summary.json'
    if target.exists():
        if target.read_bytes() != common._bytes(public):
            raise ValueError('existing public summary differs')
    else:
        common._write(target, public)
    return public


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('register', 'panel', 'evidence', 'vectors', 'measure', 'summary'))
    parser.add_argument('--directory', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    for stage in ('registration', 'panel', 'evidence', 'vectors', 'results'):
        parser.add_argument('--' + stage + '-sha256')
    args = parser.parse_args()
    if args.command == 'register':
        result = register(args.directory, device=args.device)
    else:
        if not args.registration_sha256:
            parser.error('registered fingerprint required')
        if args.command == 'panel':
            result = panel(args.directory, args.registration_sha256)
        elif args.command == 'evidence':
            if not args.panel_sha256:
                parser.error('panel fingerprint required')
            result = complete_native_evidence(args.directory, args.registration_sha256, args.panel_sha256)
        elif args.command == 'vectors':
            if not args.panel_sha256 or not args.evidence_sha256:
                parser.error('panel and evidence fingerprints required')
            result = vectors(args.directory, args.registration_sha256, args.panel_sha256, args.evidence_sha256)
        else:
            if not args.vectors_sha256:
                parser.error('vectors fingerprint required')
            if args.command == 'summary' and not args.results_sha256:
                parser.error('results fingerprint required')
            result = measure(args.directory, args.registration_sha256, args.vectors_sha256) if args.command == 'measure' else summary(args.directory, args.registration_sha256, args.vectors_sha256, args.results_sha256)
    print(json.dumps({'result': result}, ensure_ascii=False))


if __name__ == '__main__':
    main()
