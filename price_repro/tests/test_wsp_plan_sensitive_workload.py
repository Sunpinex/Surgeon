"""Independent synthetic SQL/count/replay checks for the support workload tool.

These fixtures contain no historical query labels, sealed queries or live PG.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import copy
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardest_doctor.framework import pg_audit as pg
from price.sql import Column, Join, Predicate, Query, parse_sql
from tools import wsp_p1_same_db as p1
from tools import wsp_plan_sensitive_workload as workload
from wsp_card.core.subquery_data import render_count_sql


def sales_query(dims=(), predicates=()):
    edges = {table: Join(Column(p1._SALES_FACT, fk), Column(table, pk))
             for table, fk, pk in p1._SALES_EDGES}
    return Query(tuple(sorted((p1._SALES_FACT, *dims))), tuple(edges[t] for t in dims),
                 tuple(Predicate(Column(t, c), op, value) for t, c, op, value in predicates))


def array_fixture():
    """Authenticated-style integer units; missing FKs and NULL filters differ."""
    n = 8
    sizes = {p1._SALES_FACT: n, 'call_center': 3, 'catalog_page': 3,
             'ship_mode': 3, 'warehouse': 2}
    fields = {table: tuple(names) for table, names in p1._SALES_FIELDS.items()}
    columns = {table: {name: np.arange(sizes[table], dtype=np.int32) + 1 for name in names}
               for table, names in fields.items()}
    missing = p1._SALES_NULL
    values = {
        ('catalog_sales', 'cs_call_center_sk'): [10, 20, 30, 99, missing, 10, 20, 30],
        ('catalog_sales', 'cs_catalog_page_sk'): [100, 200, 300, 100, 100, 99, missing, 200],
        ('catalog_sales', 'cs_ship_mode_sk'): [1, 2, 3, 1, 1, 2, 2, 99],
        ('catalog_sales', 'cs_warehouse_sk'): [5, 7, 5, 7, 5, 7, 99, missing],
        ('catalog_sales', 'cs_quantity'): [1, 7, missing, 3, 20, 2, 100, 9],
        ('catalog_sales', 'cs_list_price'): [99, 100, 101, 199, 200, 201, missing, 500],
        ('call_center', 'cc_call_center_sk'): [10, 20, 30],
        ('call_center', 'cc_employees'): [1, missing, 3],
        ('call_center', 'cc_sq_ft'): [100, 200, 300],
        ('call_center', 'cc_mkt_id'): [5, 6, 7],
        ('catalog_page', 'cp_catalog_page_sk'): [100, 200, 300],
        ('catalog_page', 'cp_catalog_number'): [2, 4, 6],
        ('catalog_page', 'cp_catalog_page_number'): [10, 20, 30],
        ('catalog_page', 'cp_start_date_sk'): [1000, missing, 3000],
        ('ship_mode', 'sm_ship_mode_sk'): [1, 2, 3],
        ('warehouse', 'w_warehouse_sk'): [5, 7],
        ('warehouse', 'w_warehouse_sq_ft'): [50, 70],
    }
    for (table, name), entries in values.items():
        columns[table][name] = np.asarray(entries, dtype=np.int32)
    matrices = {table: np.stack([columns[table][name] for name in names])
                for table, names in fields.items()}
    return matrices, fields, sizes


def sqlite_sales(matrices, fields):
    """Build SQL rows independently of the projection/count implementation."""
    connection = sqlite3.connect(':memory:')
    for table, names in fields.items():
        definitions = ','.join('"' + name + '" NUMERIC' for name in names)
        connection.execute('CREATE TABLE "' + table + '" (' + definitions + ')')
        rows = []
        for values in matrices[table].T:
            row = []
            for name, value in zip(names, values, strict=True):
                if value == p1._SALES_NULL:
                    row.append(None)
                elif table == p1._SALES_FACT and name in p1._SALES_MONEY:
                    row.append(int(value) / 100)
                else:
                    row.append(int(value))
            rows.append(row)
        marks = ','.join('?' for _ in names)
        connection.executemany('INSERT INTO "' + table + '" VALUES (' + marks + ')', rows)
    return connection


def fake_deployment():
    from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_PIN
    from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_PIN
    from cardest_doctor.framework.parameterized_replay import INDEX_REPLAY_PIN
    return {**pg.PATCH_PINS, pg.V4_PATCH_FIELD: pg.V4_PATCH_SHA256,
            INDEX_REPLAY_PIN: pg.V5_PATCH_SHA256, FINALIZE_REPLAY_PIN: pg.V6_PATCH_SHA256,
            OUTER_GATHER_REPLAY_PIN: pg.V7_PATCH_SHA256,
            'deployment_manifest_sha256': workload.common.ENGINE_SHA256, 'preserve_hash_mem': True,
            'postgres_sha256': 'b' * 64, 'pg_hint_plan_sha256': 'c' * 64,
            'work_mem': '4MB', 'hash_mem_multiplier': '1'}


def as_tables(matrices, fields):
    return {table: {name: matrices[table][i] for i, name in enumerate(names)}
            for table, names in fields.items()}


def sales_counter(matrices, fields):
    return workload.SalesCounts(as_tables(matrices, fields), money_columns=p1._SALES_MONEY)


def fixed_panel_fixture(*, full_size=False):
    """Two input widths can collapse to one root without losing either source."""
    selected = {'queries': {}, 'triplets': {}, 'feasible_512': full_size}
    lineage = {}
    specs = ([(i, 3) for i in range(251)] + [(i, 5) for i in range(261)] if full_size else
             [(1, 3), (1, 5), (2, 3), (2, 5), (3, 5)])
    ids = []
    for index, (threshold, width) in enumerate(specs):
        query = sales_query(p1._SALES_DIMS[:2] if width == 3 else p1._SALES_DIMS,
                            [('catalog_sales', 'cs_quantity', '>=', threshold)])
        sql = render_count_sql(query)
        sid = sha256(sql.encode()).hexdigest()
        assert sid not in selected['queries']
        selected['queries'][sid] = {'sql': sql}
        lineage[sid] = {f'legacy-{index % 349}' if full_size else f'legacy-{index}'}
        ids.append(sid)
    if full_size:
        for index in range(192):
            selected['triplets'][ids[index]] = [ids[192 + index % 278], ids[192 + (index + 1) % 278]]
    else:
        selected['triplets'][ids[0]] = [ids[2], ids[4]]
        # The final root shares a background with one of the duplicate pair's rows.
        lineage[ids[4]] = {'legacy-1'}
    return selected, lineage


def build_panel(selected, lineage):
    return workload.build_parent_panel(selected, lineage, expected_rows=len(selected['queries']),
                                       expected_triplets=len(selected['triplets']),
                                       expected_sources=len(set().union(*lineage.values())))


def test_original_512_rows_order_triplets_and_sources_survive_root_completion():
    selected, lineage = fixed_panel_fixture(full_size=True)
    before = copy.deepcopy(selected)
    panel = workload.build_parent_panel(selected, lineage)
    assert selected == before
    assert panel['original_order'] == list(selected['queries'])
    assert panel['triplets'] == selected['triplets']
    assert len(panel['original_to_parent']) == 512
    assert len(panel['roots']) == 261  # All 251 three-table queries have a matching five-table root.
    assert len(set().union(*(set(row['legacy_sources']) for row in panel['roots']))) == 349
    roots = {row['uid']: row for row in panel['roots']}
    dimensions = set(p1._SALES_DIMS)
    for sid, original in selected['queries'].items():
        parent = roots[panel['original_to_parent'][sid]]
        before_query, after_query = parse_sql(original['sql']), parse_sql(parent['sql'])
        assert set(after_query.tables) == {p1._SALES_FACT, *dimensions}
        assert len(after_query.joins) == 4
        assert before_query.filters == after_query.filters
        assert set(before_query.joins) <= set(after_query.joins)
        assert sid in parent['original_ids'] and lineage[sid] <= set(parent['legacy_sources'])
        if len(before_query.tables) == 5:
            assert parent['sql'] == original['sql']


def test_semantic_parent_dedup_and_source_grouping_are_transitive():
    selected, lineage = fixed_panel_fixture()
    panel = build_panel(selected, lineage)
    assert len(panel['roots']) == 3
    assert len(panel['original_to_parent']) == 5
    ids = list(selected['queries'])
    by_uid = {row['uid']: row for row in panel['roots']}
    first = by_uid[panel['original_to_parent'][ids[0]]]
    duplicate = by_uid[panel['original_to_parent'][ids[1]]]
    last = by_uid[panel['original_to_parent'][ids[4]]]
    middle = by_uid[panel['original_to_parent'][ids[2]]]
    assert first == duplicate
    assert set(first['legacy_sources']) == {'legacy-0', 'legacy-1'}
    assert first['source_group'] == last['source_group']
    assert first['source_group'] != middle['source_group']
    assert panel['triplets'] == selected['triplets']


@pytest.mark.parametrize('mutation', ['rows', 'triplets', 'sources', 'unknown_pair', 'missing_source'])
def test_fixed_panel_declared_denominators_and_lineage_cannot_be_relaxed(mutation):
    selected, lineage = fixed_panel_fixture()
    kwargs = {'expected_rows': 5, 'expected_triplets': 1, 'expected_sources': 4}
    if mutation == 'rows':
        kwargs['expected_rows'] = 6
    elif mutation == 'triplets':
        kwargs['expected_triplets'] = 2
    elif mutation == 'sources':
        kwargs['expected_sources'] = 5
    elif mutation == 'unknown_pair':
        next(iter(selected['triplets'].values()))[0] = 'missing-source-row'
    else:
        lineage.pop(next(iter(lineage)))
    with pytest.raises(ValueError):
        workload.build_parent_panel(selected, lineage, **kwargs)


@pytest.mark.parametrize('sql', [
    'SELECT COUNT(*) FROM store_returns',
    'SELECT COUNT(*) FROM web_sales',
    'SELECT COUNT(*) FROM web_returns',
    'SELECT COUNT(*) FROM catalog_returns',
    'SELECT COUNT(*) FROM catalog_sales,call_center WHERE catalog_sales.cs_call_center_sk=call_center.cc_call_center_sk',
    'SELECT COUNT(*) FROM catalog_sales,call_center,catalog_page WHERE catalog_sales.cs_call_center_sk=call_center.cc_call_center_sk AND catalog_sales.cs_catalog_page_sk=call_center.cc_call_center_sk',
])
def test_parent_panel_rejects_other_roles_and_unregistered_join_shapes(sql):
    selected = {'queries': {sha256(sql.encode()).hexdigest(): {'sql': sql}}, 'triplets': {}}
    lineage = {next(iter(selected['queries'])): {'one-source'}}
    with pytest.raises(ValueError):
        build_panel(selected, lineage)


def test_projection_counts_match_independent_sql_for_all_substars_and_singletons():
    matrices, fields, _ = array_fixture()
    counter = sales_counter(matrices, fields)
    predicates = [
        ('catalog_sales', 'cs_quantity', '=', 7),
        ('catalog_sales', 'cs_quantity', '<', 9),
        ('catalog_sales', 'cs_quantity', '>', 2),
        ('catalog_sales', 'cs_list_price', '<=', 1.00),
        ('catalog_sales', 'cs_list_price', '>=', 1.01),
        ('catalog_sales', 'cs_list_price', '=', 0.99),
        ('call_center', 'cc_employees', '>=', 0),
        ('catalog_page', 'cp_start_date_sk', '<=', 3000),
        ('warehouse', 'w_warehouse_sq_ft', '>', 50),
    ]
    queries = []
    for width in range(5):
        for dims in itertools.combinations(p1._SALES_DIMS, width):
            available = [p for p in predicates if p[0] in {p1._SALES_FACT, *dims}]
            queries.append(sales_query(dims))
            queries.extend(sales_query(dims, [p]) for p in available)
            queries.append(sales_query(dims, [available[1], available[4]]))
    for table, names in fields.items():
        for op in ('=', '>', '>=', '<', '<='):
            column = names[1] if len(names) > 1 else names[0]
            queries.append(Query((table,), (), (Predicate(Column(table, column), op, 2),)))
        queries.append(Query((table,), (), ()))
    with sqlite_sales(matrices, fields) as database:
        for query in queries:
            expected, = database.execute(render_count_sql(query)).fetchone()
            assert counter.count(query) == expected, render_count_sql(query)
    assert len(queries) > 150


def test_zero_count_all_nulls_and_empty_fact_keep_sql_denominators():
    matrices, fields, _ = array_fixture()
    counter = sales_counter(matrices, fields)
    assert counter.count(sales_query()) == 8
    assert counter.count(sales_query(p1._SALES_DIMS)) == 3
    assert counter.count(sales_query(predicates=[('catalog_sales', 'cs_quantity', '<', 0)])) == 0
    matrices['catalog_sales'] = matrices['catalog_sales'][:, :0]
    empty = sales_counter(matrices, fields)
    assert empty.count(sales_query()) == 0
    assert empty.count(sales_query(p1._SALES_DIMS)) == 0
    assert empty.count(Query(('warehouse',), (), ())) == 2


@pytest.mark.parametrize('failure', ['duplicate_pk', 'null_pk', 'different_column_length'])
def test_exact_projection_refuses_nonunique_keys_and_invalid_array_shapes(failure):
    matrices, fields, _ = array_fixture()
    tables = as_tables(matrices, fields)
    if failure == 'duplicate_pk':
        tables['call_center']['cc_call_center_sk'][1] = 10
    elif failure == 'null_pk':
        tables['call_center']['cc_call_center_sk'][1] = p1._SALES_NULL
    else:
        tables['catalog_sales']['cs_quantity'] = tables['catalog_sales']['cs_quantity'][:-1]
    with pytest.raises(ValueError):
        workload.SalesCounts(tables, money_columns=p1._SALES_MONEY)


@pytest.mark.parametrize('sql', [
    'SELECT COUNT(*) FROM store_returns',
    'SELECT COUNT(*) FROM catalog_sales,call_center',
    'SELECT COUNT(*) FROM catalog_sales,call_center WHERE catalog_sales.cs_order_number=call_center.cc_call_center_sk',
    'SELECT COUNT(*) FROM catalog_sales WHERE catalog_sales.not_registered=1',
])
def test_exact_projection_refuses_other_roles_cartesian_or_unknown_edges(sql):
    matrices, fields, _ = array_fixture()
    counter = sales_counter(matrices, fields)
    with pytest.raises(ValueError):
        counter.count(parse_sql(sql))


def vector_fixture():
    full = render_count_sql(sales_query(p1._SALES_DIMS, [('catalog_sales', 'cs_quantity', '>=', 1)]))
    ab = render_count_sql(sales_query(['call_center']))
    alias = 'SELECT count(*) FROM call_center cc, catalog_sales cs WHERE cc.cc_call_center_sk=cs.cs_call_center_sk'
    ac = render_count_sql(sales_query(['catalog_page']))
    fact = 'SELECT COUNT(*) FROM catalog_sales'
    dim = 'SELECT COUNT(*) FROM call_center'
    native = {full: full, ab: ab, '/* native alias */ ' + alias: alias,
              ac: ac, fact: fact, dim: dim}
    pairs = {full: (900., 1, 1000000), ab: (500., 0, 1000000),
             alias: (500., 0, 1000000), ac: (10., 300, 1000000),
             fact: (500., 8, 1000000), dim: (50., 3, 1000000)}
    observations = {sql: {'pg': 25, 'truth': truth, 'baseline': base, 'upper': upper,
                           'width': len(parse_sql(sql).tables)}
                    for sql, (base, truth, upper) in pairs.items()}
    roots = [{'uid': 'synthetic-parent', 'sql': full, 'original_ids': ['synthetic-original'],
              'legacy_sources': ['synthetic-source'], 'source_group': 'synthetic-group'}]
    mapping = {'synthetic-parent': {'root_key': full, 'native': native}}
    return roots, mapping, observations


def test_complete_vectors_change_every_high_error_alias_and_protect_root_singletons():
    roots, mapping, statements = vector_fixture()
    protocol = workload.build_vectors(roots, mapping, statements)
    root, = protocol['roots']
    assert len(root['truth']) == len(mapping[roots[0]['uid']]['native']) == 6
    cases = {case['arm']: case for case in root['cases']}
    assert set(cases) == {'baseline', 'joint_high_error', 'full_truth'}
    joint = cases['joint_high_error']['candidate']
    assert joint[root['root_key']] == root['baseline'][root['root_key']]
    for key in root['truth']:
        statement = mapping[roots[0]['uid']]['native'][key]
        width = len(parse_sql(statement).tables)
        if 2 <= width < 5:
            assert joint[key] == root['truth'][key]
        else:
            assert joint[key] == root['baseline'][key]
    assert cases['baseline']['candidate'] == root['baseline']
    assert cases['full_truth']['candidate'] == root['truth']
    assert sum(key.startswith('/* native alias */') for key in joint) == 1


@pytest.mark.parametrize('failure', ['missing_statement', 'negative_truth', 'noninteger_truth',
                                     'wrong_root', 'semantic_mismatch', 'invalid_pg', 'wrong_width',
                                     'alias_pg', 'alias_truth', 'foreign_native'])
def test_native_vector_evidence_is_complete_finite_bounded_and_semantically_exact(failure):
    roots, mapping, statements = vector_fixture()
    first = roots[0]['sql']
    if failure == 'missing_statement':
        statements.pop(first)
    elif failure == 'negative_truth':
        statements[first]['truth'] = -1
    elif failure == 'noninteger_truth':
        statements[first]['truth'] = 1.5
    elif failure == 'wrong_root':
        mapping[roots[0]['uid']]['root_key'] = next(k for k in mapping[roots[0]['uid']]['native'] if k != first)
    elif failure == 'semantic_mismatch':
        mapping[roots[0]['uid']]['native'][first] = 'SELECT COUNT(*) FROM wrong_table'
    elif failure == 'invalid_pg':
        statements[first]['pg'] = float('nan')
    elif failure == 'wrong_width':
        statements[first]['width'] = 4
    elif failure in ('alias_pg', 'alias_truth'):
        alias_sql = next(sql for sql in statements if ' cc,' in sql)
        statements[alias_sql]['pg' if failure == 'alias_pg' else 'truth'] += 1
    else:
        alien = 'SELECT COUNT(*) FROM store_returns'
        mapping[roots[0]['uid']]['native'][alien] = alien
        statements[alien] = {'pg': 1, 'truth': 1, 'baseline': 1., 'upper': 2, 'width': 1}
    with pytest.raises((ValueError, KeyError)):
        workload.build_vectors(roots, mapping, statements)


class ReplayClient:
    """Native replay evidence whose independent costs can cross strict limits."""
    def __init__(self, protocol, *, baseline=100., truth=80., joint=70., refuse=False):
        self.roots = {root['sql']: root for root in protocol['roots']}
        self.deployment = fake_deployment()
        self.calls = []
        self.costs = {'baseline': baseline, 'truth': truth, 'joint': joint}
        self.refuse = refuse

    def discover(self, sql):
        return list(self.roots[sql]['truth'])

    def measure(self, sql, estimates, truth):
        assert not torch.is_grad_enabled()
        root = self.roots[sql]
        self.calls.append((sql, pg.digest(estimates), pg.digest(truth)))
        if estimates == truth:
            label, node = 'truth', 'Index Only Scan'
        elif estimates == root['baseline']:
            label, node = 'baseline', 'Seq Scan'
        else:
            label, node = 'joint', 'Index Scan'
            if self.refuse:
                error = pg.AuditError('all fixed-plan attempts changed the selected physical plan')
                error.private_detail = {'differences': [['root.Inner Unique', [True, False]]],
                                        'target': {'private': sql}}
                raise error
        plan = {'Plan': {'Node Type': node, 'Alias': 'synthetic-private', 'Total Cost': self.costs[label]}}
        return {'selected': plan, 'repeat': plan, 'recost': plan, 'true_cost': self.costs[label],
                'selection_card_hash': pg.digest(estimates), 'recost_card_hash': pg.digest(truth)}


def measured_fixture(**kwargs):
    roots, native, statements = vector_fixture()
    protocol = workload.build_vectors(roots, native, statements)
    client = ReplayClient(protocol, **kwargs)
    records = {}
    with torch.enable_grad():
        workload.measure_protocol(client, protocol,
                                  lambda index, evidence: records.update({index: evidence}))
    return protocol, client, records


@pytest.mark.parametrize('prediction', [None, -1., float('nan'), float('inf'), 1_000_001.])
def test_invalid_price_predictions_keep_registered_roots_without_clamping(prediction):
    roots, native, statements = vector_fixture()
    statements[roots[0]['sql']]['baseline'] = prediction
    protocol = workload.build_vectors(roots, native, statements)
    root, = protocol['roots']
    assert root['status'] == 'invalid'
    assert protocol['root_count'] == 1 and protocol['case_count'] == 3
    assert all(case['candidate'] is None for case in root['cases'])
    client, records = ReplayClient(protocol), {}
    workload.measure_protocol(client, protocol, lambda index, value: records.update({index: value}))
    assert not client.calls
    summary = workload.summarize_records(protocol, records)['groups']['overall']
    for arm in summary['arms'].values():
        assert arm['coverage']['expected'] == arm['coverage']['invalid'] == 1
        assert arm['coverage']['verified'] == 0 and arm['all_registered'] is None


def test_invalid_prediction_does_not_hide_a_wrong_native_root_identity():
    roots, native, statements = vector_fixture()
    statements[roots[0]['sql']]['baseline'] = None
    descriptor = native[roots[0]['uid']]
    descriptor['root_key'] = next(key for key in descriptor['native'] if key != roots[0]['sql'])
    with pytest.raises(ValueError):
        workload.build_vectors(roots, native, statements)


def test_cost_replay_runs_without_grad_and_keeps_p_error_below_one():
    protocol, client, records = measured_fixture()
    result = workload.summarize_records(protocol, records)
    overall = result['groups']['overall']
    assert overall['roots_expected'] == 1 and overall['sensitive_roots'] == 1
    assert len(client.calls) == len(records[1]['measurements']) >= 3
    assert len(set(client.calls)) == len(client.calls)
    joint = overall['arms']['joint_high_error']
    assert joint['coverage'] == {'expected': 1, 'attempted': 1, 'verified': 1,
                                  'refused': 0, 'invalid': 0, 'unavailable': 0}
    assert joint['all_registered']['candidate_p_error']['p50'] == 70 / 80
    assert joint['all_registered']['p_error_below_one'] == 1
    full = overall['arms']['full_truth']['all_registered']
    assert full['candidate_p_error']['p50'] == 1
    assert full['cost_ratio']['p50'] == 1 / full['baseline_p_error']['p50']
    assert all(word not in json.dumps(result) for word in ('SELECT', 'synthetic-parent', 'synthetic-private'))


@pytest.mark.parametrize('baseline,truth,joint,expected', [
    (105., 100., 90., 0),          # Headroom is exactly 1.05: fail.
    (105.000000001, 100., 90., 1),
    (200., 100., 190., 0),         # Cost reduction is exactly five percent: fail.
    (200., 100., 189.999999999, 1),
    (104., 100., 90., 0),
    (200., 100., 191., 0),
])
def test_plan_sensitivity_requires_both_strict_headroom_and_improvement(baseline, truth, joint, expected):
    protocol, _, records = measured_fixture(baseline=baseline, truth=truth, joint=joint)
    result = workload.summarize_records(protocol, records)['groups']['overall']
    assert result['sensitive_roots'] == expected
    assert result['arms']['joint_high_error']['coverage']['expected'] == 1


def test_refusal_and_missing_root_never_shrink_the_registered_pool():
    protocol, _, records = measured_fixture(refuse=True)
    summary = workload.summarize_records(protocol, records)['groups']['overall']
    joint = summary['arms']['joint_high_error']
    assert joint['coverage']['expected'] == joint['coverage']['refused'] == 1
    assert joint['all_registered'] is None and joint['verified_only']['n'] == 0
    assert summary['sensitive_roots'] == 0
    missing = workload.summarize_records(protocol, {})['groups']['overall']
    for arm in missing['arms'].values():
        assert arm['coverage']['expected'] == arm['coverage']['unavailable'] == 1
        assert arm['all_registered'] is None


def test_truth_reference_refusal_discards_successful_pending_prefix_events():
    roots, native, statements = vector_fixture()
    protocol = workload.build_vectors(roots, native, statements)

    class TruthRefusingClient(ReplayClient):
        def measure(self, sql, estimates, truth):
            if estimates == truth:
                self.calls.append((sql, pg.digest(estimates), pg.digest(truth)))
                error = pg.AuditError('all fixed-plan attempts changed the selected physical plan')
                error.private_detail = {'differences': [['root.Inner Unique', [True, False]]]}
                raise error
            return super().measure(sql, estimates, truth)

    client, records = TruthRefusingClient(protocol), {}
    workload.measure_protocol(client, protocol, lambda index, value: records.update({index: value}))
    record = records[1]
    assert len(client.calls) >= 6  # Successful baseline prefixes occurred before refusal.
    assert record['measurements'] == []
    assert [row['status'] for row in record['observations']] == ['refused'] * 3
    summary = workload.summarize_records(protocol, records)['groups']['overall']
    assert summary['roots_expected'] == 1 and summary['sensitive_roots'] == 0
    for arm in summary['arms'].values():
        assert arm['coverage']['expected'] == arm['coverage']['attempted'] == arm['coverage']['refused'] == 1
        assert arm['coverage']['verified'] == 0 and arm['all_registered'] is None


@pytest.mark.parametrize('tamper', ['card_hash', 'physical', 'reported_cost', 'candidate_hash',
                                   'duplicate_event', 'duplicate_arm', 'missing_event', 'engine'])
def test_summary_reaudits_complete_cache_events_and_rejects_tampering(tamper):
    protocol, _, original = measured_fixture()
    records = copy.deepcopy(original)
    record = records[1]
    if tamper == 'card_hash':
        record['measurements'][0]['event']['selection_card_hash'] = '0' * 64
    elif tamper == 'physical':
        event = record['measurements'][0]['event']
        event['recost'] = copy.deepcopy(event['recost'])
        event['recost']['Plan']['Node Type'] = 'Result'
    elif tamper == 'reported_cost':
        record['observations'][0]['measured']['true_costs']['baseline'] += 1
    elif tamper == 'candidate_hash':
        record['observations'][0]['candidate_sha256'] = '0' * 64
    elif tamper == 'duplicate_event':
        record['measurements'].append(copy.deepcopy(record['measurements'][0]))
    elif tamper == 'duplicate_arm':
        record['observations'].append(copy.deepcopy(record['observations'][0]))
    elif tamper == 'missing_event':
        record['measurements'].pop()
    else:
        record['deployment']['deployment_manifest_sha256'] = '0' * 64
    with pytest.raises((ValueError, KeyError, pg.AuditError)):
        workload.summarize_records(protocol, records)


def test_a_successful_candidate_cache_cannot_be_hidden_by_relabelling_it_refused():
    protocol, _, records = measured_fixture()
    joint = next(obs for obs in records[1]['observations'] if obs['arm'] == 'joint_high_error')
    joint['status'] = 'refused'
    joint.pop('measured')
    joint['reasons'] = {'Inner Unique: True -> False': 1}
    with pytest.raises(ValueError, match='cache|event'):
        workload.summarize_records(protocol, records)


def test_cached_inner_unique_difference_is_rejected_without_forced_acceptance():
    protocol, _, records = measured_fixture()
    event = records[1]['measurements'][0]['event']
    for phase in ('selected', 'repeat', 'recost'):
        event[phase] = copy.deepcopy(event[phase])
        event[phase]['Plan']['Node Type'] = 'Hash Join'
        event[phase]['Plan']['Inner Unique'] = True
    event['recost']['Plan']['Inner Unique'] = False
    with pytest.raises(pg.AuditError, match='changed the plan'):
        workload.summarize_records(protocol, records)


def test_fractional_cent_boundaries_are_compared_exactly_without_rounding():
    matrices, fields, _ = array_fixture()
    counter = sales_counter(matrices, fields)
    with sqlite_sales(matrices, fields) as database:
        for op in ('=', '<', '<=', '>', '>='):
            for value in (0.995, 1.005, 1.00000001, 0.98999999):
                query = sales_query(predicates=[('catalog_sales', 'cs_list_price', op, value)])
                expected, = database.execute(render_count_sql(query)).fetchone()
                assert counter.count(query) == expected


def registered_fixture(tmp_path, monkeypatch):
    """All authenticated inputs are private synthetic files in pytest's directory."""
    stats_dir = tmp_path / 'stats'
    stats_dir.mkdir()
    matrices, fields, sizes = array_fixture()
    for table, matrix in matrices.items():
        np.save(stats_dir / (table + '.npy'), matrix, allow_pickle=False)
    receipt = {'columns': fields, 'missing_sentinel': p1._SALES_NULL,
               'array_sha256': {t: workload.common._hash(stats_dir / (t + '.npy')) for t in matrices}}
    receipt_path = stats_dir / 'receipt.json'
    receipt_path.write_text(json.dumps(receipt))
    (stats_dir / 'stats.json').write_text('{}')
    selected, lineage = fixed_panel_fixture(full_size=True)
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps(selected))
    manifest = tmp_path / 'lineage.json'
    manifest.write_text(json.dumps({'queries': {
        sid: {'sql': row['sql'], 'parents': sorted(lineage[sid])}
        for sid, row in selected['queries'].items()}}))
    checkpoint, engine, source = (tmp_path / name for name in ('checkpoint.bin', 'engine.bin', 'source.py'))
    checkpoint.write_bytes(b'synthetic frozen checkpoint')
    engine.write_bytes(b'synthetic engine binding')
    source.write_text('synthetic source binding\n')
    files = [selection, manifest, checkpoint, engine, receipt_path, stats_dir / 'stats.json',
             *(stats_dir / (table + '.npy') for table in matrices)]
    bindings = {'files': {str(path): workload.common._hash(path) for path in files},
                'sources': {str(source): workload.common._hash(source)},
                'runtime': str(tmp_path / 'unused-runtime'), 'stats': str(stats_dir),
                'checkpoint': str(checkpoint), 'selection': str(selection)}
    monkeypatch.setattr(workload, '_bindings', lambda: copy.deepcopy(bindings))
    monkeypatch.setattr(workload, 'LINEAGE', {manifest: workload.common._hash(manifest)})
    directory = tmp_path / 'registered'
    pin = workload.register(directory)
    return SimpleNamespace(directory=directory, pin=pin, bindings=bindings, selection=selection,
                           lineage=manifest, source=source, engine=engine, checkpoint=checkpoint,
                           stats_dir=stats_dir, matrices=matrices, fields=fields, sizes=sizes)


@pytest.mark.parametrize('target', ['registration', 'selection', 'lineage', 'source', 'engine',
                                   'checkpoint', 'array', 'stats'])
def test_registration_binds_each_input_before_any_measurement(tmp_path, monkeypatch, target):
    fixture = registered_fixture(tmp_path, monkeypatch)
    assert workload.load_registration(fixture.directory, fixture.pin)['device'] == 'cpu'
    paths = {'registration': fixture.directory / 'registration.json',
             'array': fixture.stats_dir / 'catalog_sales.npy', 'stats': fixture.stats_dir / 'stats.json'}
    path = paths[target] if target in paths else getattr(fixture, target)
    path.write_bytes(path.read_bytes() + b' ')
    called = []
    monkeypatch.setattr(workload.export, '_tpcds', lambda value: called.append(value))
    with pytest.raises(ValueError, match='fingerprint'):
        workload.complete_native_evidence(fixture.directory, fixture.pin, '0' * 64)
    assert not called


@pytest.mark.parametrize('field,value', [
    ('device', 'unregistered-device'), ('forbidden_tables', []), ('support_tables', ['web_returns']),
    ('policy', {'sensitive': 'relaxed after results'}),
])
def test_registration_cannot_redeclare_policy_or_role_domains_even_with_new_hash(tmp_path, monkeypatch, field, value):
    fixture = registered_fixture(tmp_path, monkeypatch)
    path = fixture.directory / 'registration.json'
    modified = json.loads(path.read_bytes())
    modified[field] = value
    path.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match='policy'):
        workload.load_registration(fixture.directory, workload.common._hash(path))


def test_owner_only_registration_and_existing_outputs_are_preserved(tmp_path, monkeypatch):
    fixture = registered_fixture(tmp_path, monkeypatch)
    path = fixture.directory / 'registration.json'
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        workload.register(fixture.directory)
    assert path.read_bytes() == original
    path.chmod(0o644)
    with pytest.raises(ValueError, match='owner-only'):
        workload.load_registration(fixture.directory, fixture.pin)


def test_stage_fingerprint_and_registration_identity_both_remain_locked(tmp_path):
    path = tmp_path / 'stage.json'
    registration = 'a' * 64
    pin = workload.common._write(path, {'registration_sha256': registration, 'payload': 'same stage'})
    assert workload._stage(tmp_path, path.name, pin, registration)['payload'] == 'same stage'
    with pytest.raises(ValueError, match='another registration'):
        workload._stage(tmp_path, path.name, pin, 'b' * 64)
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='fingerprint'):
        workload._stage(tmp_path, path.name, pin, registration)


def test_counter_authenticates_array_bytes_before_loading_counts(tmp_path, monkeypatch):
    fixture = registered_fixture(tmp_path, monkeypatch)
    counter = workload._counter(fixture.stats_dir)
    assert counter.count(sales_query()) == 8
    path = fixture.stats_dir / 'call_center.npy'
    changed = fixture.matrices['call_center'].copy()
    changed[fixture.fields['call_center'].index('cc_employees'), 0] += 1
    np.save(path, changed, allow_pickle=False)
    with pytest.raises(ValueError, match='fingerprint'):
        workload._counter(fixture.stats_dir)


def native_evidence_fixture(tmp_path, monkeypatch):
    fixture = registered_fixture(tmp_path, monkeypatch)
    panel_pin = workload.panel(fixture.directory, fixture.pin)
    panel = json.loads((fixture.directory / 'panel.json').read_bytes())
    invalid_sql = panel['roots'][0]['sql']
    tables = as_tables(fixture.matrices, fixture.fields)
    counter = workload.SalesCounts(tables, money_columns=p1._SALES_MONEY)
    stats = SimpleNamespace(schema={t: set(names) for t, names in fixture.fields.items()}, sizes=fixture.sizes)
    monkeypatch.setattr(workload.DatabaseStats, 'load', staticmethod(lambda path: stats))
    calls = []

    class Adapter:
        def predict_cardinalities(self, examples):
            assert not torch.is_grad_enabled()
            calls.extend(examples)
            return [float('nan') if sql == invalid_sql else 20. for sql, pg_rows in examples]

    monkeypatch.setattr(workload.PRICEAdapter, 'from_checkpoint', lambda *args, **kwargs: Adapter())
    monkeypatch.setattr(workload.export, '_example', lambda sql, pg_rows, stats: (sql, pg_rows))
    monkeypatch.setattr(workload.export, 'estimate', lambda cursor, query: 2)
    ab = render_count_sql(sales_query(['call_center']))
    fact, dim = 'SELECT COUNT(*) FROM catalog_sales', 'SELECT COUNT(*) FROM call_center'
    monkeypatch.setattr(workload.export, '_native', lambda client, sql, query, schema:
                        (sql, {sql: sql, ab: ab, fact: fact, dim: dim}))
    with sqlite_sales(fixture.matrices, fixture.fields) as database:
        database.execute("ATTACH DATABASE ':memory:' AS public")
        for table in fixture.fields:
            database.execute('CREATE TABLE public."' + table + '" AS SELECT * FROM main."' + table + '"')
        client = SimpleNamespace(cursor=database.cursor(), deployment=fake_deployment())
        monkeypatch.setattr(workload.export, '_tpcds', lambda plan: nullcontext(client))
        with torch.enable_grad():
            evidence_pin = workload.complete_native_evidence(fixture.directory, fixture.pin, panel_pin)
    fixture.panel_pin = panel_pin
    fixture.panel = panel
    fixture.invalid_sql = invalid_sql
    fixture.evidence_pin = evidence_pin
    fixture.prediction_calls = calls
    fixture.counter = counter
    return fixture


def test_complete_native_evidence_uses_pg_channel_no_grad_and_retains_invalid_price(tmp_path, monkeypatch):
    fixture = native_evidence_fixture(tmp_path, monkeypatch)
    panel, invalid_sql, evidence_pin = fixture.panel, fixture.invalid_sql, fixture.evidence_pin
    calls, counter = fixture.prediction_calls, fixture.counter
    fact = 'SELECT COUNT(*) FROM catalog_sales'
    evidence = json.loads((fixture.directory / 'evidence.json').read_bytes())
    assert workload.common._hash(fixture.directory / 'evidence.json') == evidence_pin
    assert evidence['statements'][invalid_sql]['baseline'] is None
    assert evidence['statements'][invalid_sql]['status'] == 'invalid_prediction'
    assert evidence['statements'][fact]['baseline'] == evidence['statements'][fact]['pg'] == 2
    assert all(pg_rows == 2 for sql, pg_rows in calls)
    assert len(calls) == sum(obs['width'] > 1 for obs in evidence['statements'].values())
    assert all(obs['truth'] == counter.count(parse_sql(sql)) for sql, obs in evidence['statements'].items())
    selected_checks = set(evidence['spotchecks']['sql'])
    assert selected_checks == {sql for sql, obs in evidence['statements'].items() if obs['direct_count_checked']}
    assert len(selected_checks) <= 10
    for sql, obs in evidence['statements'].items():
        assert obs['direct_count_actual'] == (obs['truth'] if sql in selected_checks else None)
    vectors_pin = workload.vectors(fixture.directory, fixture.pin, fixture.panel_pin, evidence_pin)
    protocol = json.loads((fixture.directory / 'vectors.json').read_bytes())['protocol']
    assert workload.common._hash(fixture.directory / 'vectors.json') == vectors_pin
    assert protocol['root_count'] == panel['root_count']
    assert sum(root['status'] == 'invalid' for root in protocol['roots']) == 1


def rewrite_fixture_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    return workload.common._hash(path)


@pytest.mark.parametrize('tamper', ['panel_link', 'native_panel_link', 'native_mapping',
                                   'statement_order', 'spotchecks', 'missing_statement',
                                   'wrong_actual_count', 'unauthorized_actual_count'])
def test_vector_stage_checks_the_whole_native_discovery_chain(tmp_path, monkeypatch, tamper):
    fixture = native_evidence_fixture(tmp_path, monkeypatch)
    evidence_path = fixture.directory / 'evidence.json'
    native_path = fixture.directory / 'native-panel.json'
    evidence = json.loads(evidence_path.read_bytes())
    native = json.loads(native_path.read_bytes())
    if tamper == 'panel_link':
        evidence['panel_sha256'] = '0' * 64
    elif tamper == 'native_panel_link':
        native['panel_sha256'] = '0' * 64
    elif tamper == 'native_mapping':
        descriptor = next(iter(evidence['native'].values()))
        descriptor['native'].pop(next(iter(descriptor['native'])))
    elif tamper == 'statement_order':
        native['statement_order'].pop()
    elif tamper == 'spotchecks':
        evidence['spotchecks']['sql'] = []
    elif tamper == 'missing_statement':
        evidence['statements'].pop(next(iter(evidence['statements'])))
    elif tamper == 'wrong_actual_count':
        obs = next(obs for obs in evidence['statements'].values() if obs['direct_count_checked'])
        obs['direct_count_actual'] += 1
    else:
        obs = next(obs for obs in evidence['statements'].values() if not obs['direct_count_checked'])
        obs['direct_count_actual'] = obs['truth']
    evidence['native_panel_sha256'] = rewrite_fixture_json(native_path, native)
    changed_pin = rewrite_fixture_json(evidence_path, evidence)
    with pytest.raises(ValueError):
        workload.vectors(fixture.directory, fixture.pin, fixture.panel_pin, changed_pin)
    assert not (fixture.directory / 'vectors.json').exists()


def vector_stage_fixture(tmp_path, monkeypatch):
    fixture = native_evidence_fixture(tmp_path, monkeypatch)
    fixture.vectors_pin = workload.vectors(fixture.directory, fixture.pin, fixture.panel_pin, fixture.evidence_pin)
    fixture.protocol = json.loads((fixture.directory / 'vectors.json').read_bytes())['protocol']
    return fixture


def test_measurement_rebuilds_vectors_from_locked_native_evidence_before_pg(tmp_path, monkeypatch):
    fixture = vector_stage_fixture(tmp_path, monkeypatch)
    path = fixture.directory / 'vectors.json'
    changed = json.loads(path.read_bytes())
    changed['protocol']['roots'][1]['cases'][1]['candidate'][changed['protocol']['roots'][1]['root_key']] += 1
    vector_pin = rewrite_fixture_json(path, changed)
    called = []
    monkeypatch.setattr(workload.export, '_tpcds', lambda plan: called.append(plan))
    with pytest.raises(ValueError, match='vector'):
        workload.measure(fixture.directory, fixture.pin, vector_pin)
    assert not called


def test_explicit_result_lock_and_complete_stage_chain_produce_reproducible_summary(tmp_path, monkeypatch):
    fixture = vector_stage_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(workload.export, '_tpcds', lambda plan: nullcontext(ReplayClient(fixture.protocol)))
    results_pin = workload.measure(fixture.directory, fixture.pin, fixture.vectors_pin)
    public = workload.summary(fixture.directory, fixture.pin, fixture.vectors_pin, results_pin)
    assert workload.summary(fixture.directory, fixture.pin, fixture.vectors_pin, results_pin) == public
    assert public['results_sha256'] == results_pin
    for arm in public['groups']['overall']['arms'].values():
        assert arm['coverage']['expected'] == fixture.panel['root_count']
        assert arm['coverage']['verified'] == fixture.panel['root_count'] - 1
        assert arm['coverage']['invalid'] == 1
        assert arm['all_registered'] is None
    assert all(word not in json.dumps(public) for word in ('SELECT', 'synthetic-private'))
    original = (fixture.directory / 'results.json').read_bytes()
    with pytest.raises(ValueError, match='already exists'):
        workload.measure(fixture.directory, fixture.pin, fixture.vectors_pin)
    assert (fixture.directory / 'results.json').read_bytes() == original
    (fixture.directory / 'results.json').write_bytes(original + b' ')
    with pytest.raises(ValueError, match='fingerprint'):
        workload.summary(fixture.directory, fixture.pin, fixture.vectors_pin, results_pin)
