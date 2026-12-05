"""Semantic source isolation, immutable budgets and native-input conflict evidence."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest

from price.sql import parse_sql
from tools import wsp_predictability_sampling as sampling


SQL = 'SELECT COUNT(*) FROM a JOIN b ON a.k=b.k WHERE a.x>=4 AND a.x<=18 AND b.y>=2'
SCHEMA = {'db': {'a': ['k', 'x'], 'b': ['k', 'y']}}
LAYOUT = json.dumps([1, [[['a', 'k'], ['b', 'k']],
                        [[['a', 'k'], ['b', 'k']], [['b', 'k'], ['a', 'k']]],
                        ['a', 'b'], [['a', 'x']]]], separators=(',', ':'))


def plan(tmp_path, name='run', *, grid=None, config=None):
    anchor = dict(uid='old-target', database='db', sql=SQL,
                  sources=['signed-root'], layout='signed-layout')
    domains = {'db': {'a.x': list(range(21)), 'b.y': list(range(21))}} if grid is None else grid
    return sampling.register_plan([anchor], domains, tmp_path/name, schemas=SCHEMA,
                                  config=sampling.SamplingConfig() if config is None else config)


def vector(pg=100, value=.5):
    result = np.full(17, value, dtype=np.float64)
    result[-1] = math.log1p(float(np.float32(pg))) / math.log1p(float(np.finfo(np.float32).max))
    return result


def candidate(value, *, parent=None):
    sql = f'SELECT COUNT(*) FROM a JOIN b ON a.k=b.k WHERE a.x>={value}'
    parent_sql = sql if parent is None else parent
    return dict(uid=sampling.semantic_source('db', sql), database='db', sql=sql,
                parent_sql=parent_sql, sources=[sampling.semantic_source('db', parent_sql)])


def measured(candidates, truths, pgs=None):
    pgs = [100] * len(candidates) if pgs is None else pgs
    return {row['uid']: dict(features=vector(pg), pg_estimate=pg, layout=LAYOUT, truth=truth)
            for row, truth, pg in zip(candidates, truths, pgs, strict=True)}


def test_source_identity_uses_query_semantics_and_database():
    sql = 'SELECT * FROM b bb,a aa WHERE bb.k=aa.k AND 3<=aa.x'
    same = 'SELECT COUNT(*) FROM a JOIN b ON a.k=b.k WHERE a.x>=3.0'
    assert sampling.semantic_source('db', sql) == sampling.semantic_source('db', same)
    assert sampling.semantic_source('other', sql) != sampling.semantic_source('db', sql)
    assert sampling.semantic_source('db', same) != sampling.semantic_source('db', same.replace('3.0', '4'))


def test_registration_precedes_draw_and_cannot_be_overwritten_or_expanded(tmp_path):
    registered = plan(tmp_path)
    assert json.loads((tmp_path/'run/plan.json').read_text()) == registered
    assert registered['numpy_version'] == np.__version__ and len(registered['sampler_sha256']) == 64
    with pytest.raises(ValueError, match='new directory'):
        plan(tmp_path)
    altered = deepcopy(registered)
    altered['config']['max_candidates_per_layout'] += 1
    with pytest.raises(ValueError, match='modified'):
        sampling.draw_candidates(altered)
    with pytest.raises(ValueError, match='cap exceeds'):
        sampling.SamplingConfig(max_candidates_per_layout=161)
    with pytest.raises(ValueError, match='two independent'):
        sampling.SamplingConfig(batches=1)


def test_fixed_draw_is_deterministic_unique_and_within_every_budget(tmp_path):
    a = sampling.draw_candidates(plan(tmp_path, 'a'))
    b = sampling.draw_candidates(plan(tmp_path, 'b'))
    assert a['candidates'] == b['candidates'] and a['layouts'] == b['layouts']
    rows = a['candidates']
    assert len({row['uid'] for row in rows}) == len(rows)
    assert 0 < len(rows) <= 160
    assert {row['batch'] for row in rows} == {0, 1}
    families = {}
    for row in rows:
        source = sampling.semantic_source('db', row['parent_sql'])
        assert row['sources'] == [source]
        families[source] = families.get(source, 0) + 1
    assert max(families.values()) <= 8 and len(families) <= 20
    count = next(iter(a['layouts'].values()))['counts']
    assert count['root_attempts'] <= 400
    assert count['shortfall'] == 160-len(rows)


def test_children_change_at_most_one_predicate_by_one_grid_position(tmp_path):
    rows = sampling.draw_candidates(plan(tmp_path))['candidates']
    for row in rows:
        parent = parse_sql(row['parent_sql'])
        child = parse_sql(row['sql'])
        def values(q):
            return {(p.column.table, p.column.name, p.op): p.value for p in q.filters}
        a, b = values(parent), values(child)
        assert a.keys() == b.keys()
        changed = [key for key in a if a[key] != b[key]]
        assert len(changed) <= 1
        if changed:
            assert abs(a[changed[0]]-b[changed[0]]) == 1
        for q in (parent, child):
            x = {p.op: p.value for p in q.filters if p.column.table == 'a'}
            assert x['>='] <= x['<=']


def test_original_semantics_and_explicit_exclusions_never_become_candidates(tmp_path):
    extra = 'SELECT * FROM a JOIN b ON a.k=b.k WHERE a.x>=1 AND a.x<=18 AND b.y>=1'
    anchor = dict(uid='target', database='db', sql=SQL, sources=['p'], layout='x')
    registered = sampling.register_plan([anchor], {'db': {'a.x': list(range(21)), 'b.y': list(range(21))}},
        tmp_path/'run', excluded_sql=[dict(database='db', sql=extra)])
    excluded = {sampling.semantic_source('db', SQL), sampling.semantic_source('db', extra)}
    assert excluded.isdisjoint(row['uid'] for row in sampling.draw_candidates(registered)['candidates'])


def test_insufficient_domains_report_shortfall_without_new_attempt_budget(tmp_path):
    sql = 'SELECT COUNT(*) FROM a WHERE a.x=1'
    registered = sampling.register_plan([dict(uid='one', database='db', sql=sql, sources=['p'], layout='one')],
        {'db': {'a.x': [1]}}, tmp_path/'run')
    draw = sampling.draw_candidates(registered)
    counts = next(iter(draw['layouts'].values()))['counts']
    assert draw['candidates'] == []
    assert counts['root_attempts'] == 400 and counts['unfilled_source_slots'] == 20
    assert counts['shortfall'] == 160


@pytest.mark.parametrize('bad', [[float('nan')], [float('inf')], [True]])
def test_domain_validation_precedes_output_creation(tmp_path, bad):
    with pytest.raises(ValueError, match='finite real'):
        plan(tmp_path, grid={'db': {'a.x': bad}})
    assert not (tmp_path/'run').exists()


def test_exact_conflict_requires_native_pg_channel_and_adequate_truth_difference():
    rows = [candidate(1), candidate(2), candidate(3)]
    records = sampling.audit_measured(rows, measured(rows, [10, 100, 200]))
    result = sampling.assess_collisions(records)
    assert result['independent_conflict_pairs'] == 2
    assert result['two_independent_conflict_targets'] == [rows[0]['uid']]
    assert result['conflict_targets'] == 3
    changed_pg = sampling.audit_measured(rows, measured(rows, [10, 100, 200], [100, 101, 102]))
    assert sampling.assess_collisions(changed_pg)['independent_conflict_pairs'] == 0


def test_pg_attestation_detects_omission_or_wrong_native_channel():
    rows = [candidate(1)]
    values = measured(rows, [10])
    values[rows[0]['uid']]['pg_estimate'] = 101
    with pytest.raises(ValueError, match='PG input channel'):
        sampling.audit_measured(rows, values)
    values = measured(rows, [10])
    values[rows[0]['uid']]['features'] = vector()[:-1]
    with pytest.raises(ValueError, match='complete finite'):
        sampling.audit_measured(rows, values)


def test_small_cardinality_noise_and_shared_parent_are_excluded():
    rows = [candidate(1), candidate(2)]
    records = sampling.audit_measured(rows, measured(rows, [0, 8]))
    assert sampling.assess_collisions(records)['independent_conflict_pairs'] == 0
    assert sampling.assess_collisions(records, truth_floor=1)['independent_conflict_pairs'] == 1
    rows = [candidate(1), candidate(2, parent=candidate(1)['parent_sql'])]
    records = sampling.audit_measured(rows, measured(rows, [10, 100]))
    assert sampling.assess_collisions(records)['independent_conflict_pairs'] == 0


def test_native_float32_pg_equality_is_the_actual_model_input():
    rows = [candidate(1), candidate(2)]
    values = measured(rows, [10, 100], [16777216, 16777217])
    assert np.array_equal(values[rows[0]['uid']]['features'], values[rows[1]['uid']]['features'])
    records = sampling.audit_measured(rows, values)
    assert sampling.assess_collisions(records)['independent_conflict_pairs'] == 1


@pytest.mark.parametrize('truth', [True, 1.5, -1])
def test_measurements_require_exact_nonnegative_integer_truth(truth):
    rows = [candidate(1)]
    with pytest.raises(ValueError, match='exact truth'):
        sampling.audit_measured(rows, measured(rows, [truth]))


def test_failed_callback_keeps_registration_and_verified_partial_rows(tmp_path):
    registered = plan(tmp_path)
    calls = []
    def measure(row):
        assert (tmp_path/'run/plan.json').exists()
        calls.append(row['uid'])
        if len(calls) == 2:
            raise RuntimeError('read-only measurement failed')
        return dict(features=vector(), pg_estimate=100, layout=LAYOUT, truth=10)
    with pytest.raises(RuntimeError, match='measurement failed'):
        sampling.run_sampling(registered, measure)
    failed = json.loads((tmp_path/'run/failed.json').read_text())
    assert failed['completed_callbacks'] == 1 and failed['validated_rows'] == 1
    assert len((tmp_path/'run/measurement-events.jsonl').read_text().splitlines()) == 1
    with pytest.raises(FileExistsError):
        sampling.run_sampling(registered, measure)
    assert len(calls) == 2


def test_run_measures_only_registered_population_and_does_not_modify_anchor(tmp_path):
    registered = plan(tmp_path)
    before = deepcopy(registered)
    def measure(row):
        return dict(features=vector(), pg_estimate=100, layout=LAYOUT, truth=10)
    result = sampling.run_sampling(registered, measure)
    assert registered == before
    assert result['summary']['measured'] == len(result['candidates'])
    assert result['summary']['independent_conflict_pairs'] == 0
    assert result['summary']['original_targets_modified'] is False
    assert result['summary']['thresholds_changed'] is False
    assert json.loads((tmp_path/'run/plan.json').read_text()) == before


def test_string_categories_are_escaped_and_have_stable_discrete_order(tmp_path):
    anchor = dict(uid='category-target', database='db',
        sql="SELECT * FROM a WHERE a.x='alpha' AND a.y='west'", sources=['original'], layout='category-layout')
    domains = {'db': {'a.x': ['gamma', "O'Brien", 'beta', 'alpha'], 'a.y': ['west', 'east', 'north']}}
    registered = sampling.register_plan([anchor], domains, tmp_path/'a')
    reverse = {'db': {key: list(reversed(values)) for key, values in reversed(list(domains['db'].items()))}}
    other = sampling.register_plan([anchor], reverse, tmp_path/'b')
    first, second = sampling.draw_candidates(registered), sampling.draw_candidates(other)
    assert first['candidates'] == second['candidates']
    assert registered['categorical_columns'] == {'db': ['a.x', 'a.y']}
    assert 'category order is not a numeric distance' in registered['mutation']
    assert any("O''Brien" in row['sql'] for row in first['candidates'])
    for row in first['candidates']:
        query = parse_sql(row['sql'])
        parent = parse_sql(row['parent_sql'])
        before = {(p.column, p.op): p.value for p in parent.filters}
        after = {(p.column, p.op): p.value for p in query.filters}
        assert all(p.op == '=' for p in query.filters)
        changed = [key for key in before if before[key] != after[key]]
        assert len(changed) <= 1
        for key in changed:
            column = f'{key[0].table}.{key[0].name}'
            grid = registered['domains']['db'][column]
            assert abs(grid.index(before[key])-grid.index(after[key])) == 1


def test_integer_categories_are_registered_without_changing_literal_types(tmp_path):
    anchor = dict(uid='category-target', database='db', sql='SELECT * FROM a WHERE a.x=2',
                  sources=['original'], layout='category-layout')
    registered = sampling.register_plan([anchor], {'db': {'a.x': [3, 1, 2]}}, tmp_path/'run',
                                       categorical_columns={'db': ['a.x']})
    assert registered['categorical_columns'] == {'db': ['a.x']}
    draw = sampling.draw_candidates(registered)
    values = [p.value for row in draw['candidates'] for p in parse_sql(row['sql']).filters]
    assert set(values) == {1, 3} and all(type(value) is int for value in values)
    count = next(iter(draw['layouts'].values()))['counts']
    assert count['shortfall'] == 158 and count['accepted_sources'] == 2


@pytest.mark.parametrize('sql', ["SELECT * FROM a WHERE a.x>'alpha'", "SELECT * FROM a WHERE a.x<=1"])
def test_string_category_ranges_are_rejected_before_registration(tmp_path, sql):
    anchor = dict(uid='range', database='db', sql=sql, sources=['original'], layout='range-layout')
    with pytest.raises(ValueError, match='equality predicates only'):
        sampling.register_plan([anchor], {'db': {'a.x': ['alpha', 'beta']}}, tmp_path/'run')
    assert not (tmp_path/'run').exists()


def test_category_equalities_must_be_consistent_and_finite_pool_reports_shortfall(tmp_path):
    anchor = dict(uid='category-target', database='db',
        sql="SELECT * FROM a WHERE a.x='alpha' AND a.x='alpha'", sources=['original'], layout='category-layout')
    registered = sampling.register_plan([anchor], {'db': {'a.x': ['alpha', 'beta']}}, tmp_path/'run')
    draw = sampling.draw_candidates(registered)
    assert len(draw['candidates']) == 1
    values = [p.value for p in parse_sql(draw['candidates'][0]['sql']).filters]
    assert values == ['beta', 'beta']
    counts = next(iter(draw['layouts'].values()))['counts']
    assert counts['shortfall'] == 159 and counts['invalid_parent_intervals'] > 0
    assert counts['root_attempts'] <= 400


def test_category_annotations_require_a_registered_column_and_database(tmp_path):
    anchor = dict(uid='category-target', database='db', sql='SELECT * FROM a WHERE a.x=2',
                  sources=['original'], layout='category-layout')
    with pytest.raises(ValueError, match='registered domains'):
        sampling.register_plan([anchor], {'db': {'a.x': [1, 2]}}, tmp_path/'run',
                               categorical_columns={'db': ['a.other']})
    with pytest.raises(ValueError, match='categorical database'):
        sampling.register_plan([anchor], {'db': {'a.x': [1, 2]}}, tmp_path/'run',
                               categorical_columns={'other': ['a.x']})
