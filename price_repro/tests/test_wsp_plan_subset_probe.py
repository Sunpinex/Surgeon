"""Synthetic, independently scored checks of the registered subset diagnosis."""
from __future__ import annotations

from contextlib import nullcontext
import copy
from hashlib import sha256
import itertools
import json
import math
from types import SimpleNamespace

import pytest
import torch

from cardest_doctor.framework import pg_audit as audit
from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_PIN
from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_PIN
from cardest_doctor.framework.parameterized_replay import INDEX_REPLAY_PIN
from price.sql import Column, Join, Predicate, Query, parse_sql
from tools import wsp_plan_sensitive_workload as previous
from tools import wsp_plan_subset_probe as subset
from wsp_card.core.subquery_data import render_count_sql


def deployment():
    return {**audit.PATCH_PINS, audit.V4_PATCH_FIELD: audit.V4_PATCH_SHA256,
            INDEX_REPLAY_PIN: audit.V5_PATCH_SHA256, FINALIZE_REPLAY_PIN: audit.V6_PATCH_SHA256,
            OUTER_GATHER_REPLAY_PIN: audit.V7_PATCH_SHA256,
            'deployment_manifest_sha256': previous.ENGINE_SHA256, 'preserve_hash_mem': True,
            'postgres_sha256': 'a' * 64, 'pg_hint_plan_sha256': 'b' * 64,
            'work_mem': '4MB', 'hash_mem_multiplier': '1'}


def root_fixture(index):
    """A five-table FK star has fourteen distinct proper multitable subsets."""
    dimensions = ('d1', 'd2', 'd3', 'd4')
    filters = (Predicate(Column('f', 'quantity'), '>=', index),)

    def statement(names):
        tables = ('f', *names)
        joins = tuple(Join(Column('f', 'fk_' + name), Column(name, 'id')) for name in names)
        return render_count_sql(Query(tables, joins, filters))

    sql = statement(dimensions)
    proper = sorted(statement(names) for width in (1, 2, 3)
                    for names in itertools.combinations(dimensions, width))
    singletons = [statement(())] + [render_count_sql(Query((name,), (), ())) for name in dimensions]
    keys = [sql, *proper, *singletons]
    baseline = {key: 10. if key in proper else 4. if key == sql else 3. for key in keys}
    truth = {key: 1000 if key in proper else 500 if key == sql else 50 if '"f"' in key else 2 for key in keys}
    joint = {key: float(truth[key]) if key in proper else baseline[key] for key in keys}
    values = [('baseline', baseline), ('joint_high_error', joint),
              ('full_truth', {key: float(value) for key, value in truth.items()})]
    return {'uid': f'synthetic-root-{9999-index}', 'sql': sql, 'root_key': sql,
            'baseline': baseline, 'truth': truth, 'upper': {key: 10**12 for key in keys},
            'status': 'verified', 'high_error_keys': proper, 'invalid_native_keys': [],
            'original_ids': [f'synthetic-original-{index}'], 'legacy_sources': [f'synthetic-source-{index}'],
            'source_group': f'synthetic-group-{index}',
            'cases': [{'arm': arm, 'candidate': candidate, 'candidate_sha256': audit.digest(candidate)}
                      for arm, candidate in values]}


class Client:
    """Independent cost responses include complementary and harmful key effects."""
    def __init__(self, roots, *, refused_vector=None, drift_reference=False, inconsistent_cost=False, single_cost=85.):
        self.roots = {root['sql']: root for root in roots}
        self.deployment = deployment()
        self.calls = []
        self.refused_vector = refused_vector
        self.drift_reference = drift_reference
        self.inconsistent_cost = inconsistent_cost
        self.single_cost = single_cost

    def discover(self, sql):
        return list(self.roots[sql]['truth'])

    def joint_cost(self, root):
        source_index = root.get('source_index')
        if source_index is None:
            source_index = 9999 - int(root['uid'].rsplit('-', 1)[1])
        if source_index <= 4:
            return 90.
        if source_index <= 9:
            return 110.
        return {10: 95., 11: 105.}.get(source_index, 100.)

    def measure(self, sql, estimates, truth):
        assert not torch.is_grad_enabled()
        root = self.roots[sql]
        fingerprint = audit.digest(estimates)
        self.calls.append((sql, fingerprint, audit.digest(truth)))
        if fingerprint == self.refused_vector:
            error = audit.AuditError('all fixed-plan attempts changed the selected physical plan')
            error.private_detail = {'differences': [['root.Inner Unique', [True, False]]]}
            raise error
        eligible = sorted(root['high_error_keys'])
        changed = {key for key in root['baseline'] if estimates[key] != root['baseline'][key]}
        joint_cost = self.joint_cost(root)
        if estimates == truth:
            cost = 70.
        elif estimates == root['baseline']:
            cost = 101. if self.drift_reference else 100.
        elif changed == set(eligible):
            cost = joint_cost
        elif len(changed) == 1:
            rank = eligible.index(next(iter(changed)))
            cost = self.single_cost if rank == 1 else 100.
        else:
            restored = set(eligible) - changed
            assert len(restored) == 1
            rank = eligible.index(next(iter(restored)))
            cost = 100. if rank == 0 else joint_cost
        plan_cost = 100. if self.inconsistent_cost and len(changed) == 1 else cost
        plan = {'Plan': {'Node Type': 'Seq Scan', 'Alias': f'cost_{int(plan_cost)}', 'Total Cost': cost}}
        return {'selected': copy.deepcopy(plan), 'repeat': copy.deepcopy(plan), 'recost': copy.deepcopy(plan),
                'true_cost': cost, 'selection_card_hash': fingerprint, 'recost_card_hash': audit.digest(truth)}


def source_fixture(count=12):
    roots = [root_fixture(index) for index in range(1, count + 1)]
    protocol = {'root_count': count, 'case_count': 3 * count, 'roots': roots}
    client, records = Client(roots), {}
    previous.measure_protocol(client, protocol, lambda index, record: records.update({index: record}))
    return protocol, records


@pytest.fixture(scope='module')
def source():
    return source_fixture()


def build(source):
    protocol, records = source
    return subset.build_protocol(protocol, records, expected_source_roots=protocol['root_count'])


def measure(protocol, **kwargs):
    client, records = Client(protocol['roots'], **kwargs), {}
    with torch.enable_grad():
        subset.measure_protocol(client, protocol, lambda index, record: records.update({index: record}))
    return client, records


def test_strict_cost_cohorts_keep_panel_order_and_exact_production_budget(source):
    protocol = build(source)
    assert protocol['root_count'] == 9 and protocol['case_count'] == 279
    assert [root['cohort'] for root in protocol['roots']] == ['improvement'] * 4 + ['regression'] * 5
    assert [root['source_index'] for root in protocol['roots']] == list(range(1, 10))
    # The exact 0.95/1.05 source roots and the unchanged source root remain outside the selected nine.
    assert len(source[0]['roots']) == 12
    assert sum(len(root['keys']) for root in protocol['roots']) == 126
    assert all(len(root['cases']) == 31 for root in protocol['roots'])
    assert all(key['error_direction'] == 'under' and key['truth'] > 0 for root in protocol['roots'] for key in root['keys'])
    with pytest.raises(ValueError):
        subset.build_protocol(*source)  # Default production source denominator remains 512.


def test_every_raw_key_has_exact_single_and_leave_one_out_vectors(source):
    protocol = build(source)
    for root in protocol['roots']:
        source_root = source[0]['roots'][root['source_index'] - 1]
        old_cases = {case['arm']: case for case in source_root['cases']}
        assert [case['arm'] for case in root['cases'][:3]] == ['baseline', 'joint_high_error', 'full_truth']
        assert [case['arm'] for case in root['cases'][3:17]] == ['single_truth'] * 14
        assert [case['arm'] for case in root['cases'][17:]] == ['joint_leave_one_out'] * 14
        assert len({case['candidate_sha256'] for case in root['cases']}) == 31
        ordered = sorted(root['high_error_keys'])
        for index, item in enumerate(root['keys'], 1):
            key = item['native_key']
            assert key == ordered[index - 1] and item['key_index'] == index
            assert item['native_key_sha256'] == sha256(key.encode()).hexdigest()
            assert item['join_width'] == len(parse_sql(key).tables)
            for family, offset in [('single_truth', 3), ('joint_leave_one_out', 17)]:
                case = root['cases'][offset + index - 1]
                assert case['case_id'] == family + ':' + item['native_key_sha256']
                assert case['key_index'] == index and case['native_key_sha256'] == item['native_key_sha256']
                original = root['baseline'] if family == 'single_truth' else old_cases['joint_high_error']['candidate']
                expected = dict(original)
                expected[key] = float(root['truth'][key]) if family == 'single_truth' else root['baseline'][key]
                assert case['candidate'] == expected
                assert [k for k in expected if expected[k] != original[k]] == [key]
                assert expected[root['root_key']] == root['baseline'][root['root_key']]
                for singleton in (k for k in expected if len(parse_sql(k).tables) == 1):
                    assert expected[singleton] == root['baseline'][singleton]
        for case in root['cases'][:3]:
            assert case['candidate'] == old_cases[case['arm']]['candidate']
            assert case['candidate_sha256'] == old_cases[case['arm']]['candidate_sha256']
        assert audit.digest(root['truth']) != root['cases'][2]['candidate_sha256']
        assert root['cases'][2]['candidate'] == root['truth']


def test_production_defaults_fix_512_source_roots_nine_selected_and_279_cases():
    source_protocol, source_records = source_fixture(512)
    protocol = subset.build_protocol(source_protocol, source_records)
    assert protocol['root_count'] == 9 and protocol['case_count'] == 279
    assert sum(root['cohort'] == 'improvement' for root in protocol['roots']) == 4
    assert sum(root['cohort'] == 'regression' for root in protocol['roots']) == 5
    assert sum(len(root['keys']) for root in protocol['roots']) == 126


@pytest.mark.parametrize('failure', ['missing_source_root', 'duplicate_source_root', 'missing_source_result',
                                     'refused_source_reference', 'wrong_root_key', 'incomplete_proper_set',
                                     'floor10_unqualified_key', 'overestimated_key', 'duplicate_semantic_alias',
                                     'cross_cohort_group', 'cross_cohort_source'])
def test_selected_cohorts_require_complete_unchanged_source_evidence(source, failure):
    protocol, records = copy.deepcopy(source)
    root = protocol['roots'][0]
    if failure == 'missing_source_root':
        protocol['roots'].pop()
    elif failure == 'duplicate_source_root':
        protocol['roots'][-1] = copy.deepcopy(root)
    elif failure == 'missing_source_result':
        records.pop(12)
    elif failure == 'refused_source_reference':
        records[1]['observations'][1]['status'] = 'refused'
    elif failure == 'wrong_root_key':
        root['root_key'] = root['high_error_keys'][0]
    elif failure == 'incomplete_proper_set':
        root['high_error_keys'].pop()
    elif failure == 'floor10_unqualified_key':
        key = root['high_error_keys'][0]
        root['baseline'][key], root['truth'][key] = 1., 70
    elif failure == 'overestimated_key':
        key = root['high_error_keys'][0]
        root['baseline'][key], root['truth'][key] = 1000., 10
    elif failure == 'duplicate_semantic_alias':
        key = root['high_error_keys'][0]
        alias = '/* synthetic alias */ ' + key
        for field in ('baseline', 'truth', 'upper'):
            root[field][alias] = root[field][key]
        root['high_error_keys'].append(alias)
    elif failure == 'cross_cohort_group':
        protocol['roots'][4]['source_group'] = root['source_group']
    else:
        protocol['roots'][4]['legacy_sources'] = list(root['legacy_sources'])
    with pytest.raises((ValueError, KeyError, audit.AuditError)):
        subset.build_protocol(protocol, records, expected_source_roots=12)


def test_floor10_strict_bound_changes_cannot_be_hidden_by_adjusting_eligible_metadata(source):
    protocol, records = copy.deepcopy(source)
    root = protocol['roots'][0]
    key = root['high_error_keys'][0]
    root['baseline'][key], root['truth'][key] = 1., 70
    root['high_error_keys'].remove(key)
    # Under floor 1 this pair exceeds two natural-log units. Under floor 10 it does not.
    assert abs(math.log(70.) - math.log(1.)) > 2
    assert abs(math.log(70.) - math.log(10.)) < 2
    with pytest.raises(ValueError):
        subset.build_protocol(protocol, records, expected_source_roots=12)


def test_fresh_subset_replays_reference_plans_and_all_injection_hashes(source):
    protocol = build(source)
    client, records = measure(protocol)
    assert len(client.calls) == len(set(client.calls)) == 288
    assert sum(len(record['measurements']) for record in records.values()) == 288
    for index, root in enumerate(protocol['roots'], 1):
        events = records[index]['measurements']
        event_hashes = {event['estimate_sha256'] for event in events}
        assert audit.digest(root['truth']) in event_hashes
        assert root['cases'][2]['candidate_sha256'] in event_hashes
        assert audit.digest(root['truth']) != root['cases'][2]['candidate_sha256']
        assert len(records[index]['observations']) == 31
    public = subset.summarize_records(protocol, records)
    text = json.dumps(public)
    assert 'SELECT' not in text and 'synthetic-root' not in text and 'synthetic-source' not in text


def test_fresh_reference_cost_must_match_original_complete_measurement(source):
    protocol = build(source)
    with pytest.raises((ValueError, audit.AuditError)):
        measure(protocol, drift_reference=True)


def test_equal_physical_plans_cannot_receive_different_true_costs(source):
    protocol = build(source)
    with pytest.raises((ValueError, audit.AuditError)):
        measure(protocol, inconsistent_cost=True)


@pytest.fixture(scope='module')
def completed(source):
    protocol = build(source)
    _, records = measure(protocol)
    return protocol, records


def test_cohort_and_per_key_cost_effects_use_the_registered_denominators(completed):
    protocol, records = completed
    public = subset.summarize_records(protocol, records)
    overall = public['groups']['overall']
    assert overall['roots_expected'] == 9 and overall['cases_expected'] == 279
    for arm, expected in [('baseline', 9), ('joint_high_error', 9), ('full_truth', 9),
                          ('single_truth', 126), ('joint_leave_one_out', 126)]:
        entry = overall['arms'][arm]
        assert entry['coverage'] == {'expected': expected, 'attempted': expected, 'verified': expected,
                                      'refused': 0, 'invalid': 0, 'unavailable': 0}
        assert entry['all_registered'] is not None
    assert public['groups']['improvement']['cases_expected'] == 4 * 31
    assert public['groups']['regression']['cases_expected'] == 5 * 31
    assert len(public['key_effects']) == 126
    by_key = {(row['root_index'], row['key_index']): row for row in public['key_effects']}
    for index, root in enumerate(protocol['roots'], 1):
        first, second = by_key[index, 1], by_key[index, 2]
        assert first['single_delta_baseline_pct'] == 0
        expected = 100 * (100 / (90 if root['cohort'] == 'improvement' else 110) - 1)
        assert first['loo_delta_joint_pct'] == pytest.approx(expected)
        assert second['single_delta_baseline_pct'] == pytest.approx(-15.)
        assert second['loo_delta_joint_pct'] == 0
        assert first['plans']['single'] == first['plans']['baseline']
        assert first['plans']['leave_one_out'] == first['plans']['baseline']
        assert first['plans']['joint'] != first['plans']['baseline']
        assert first['error_direction'] == 'under'
        assert first['source_panel_index'] == root['source_index']
        assert first['baseline'] == 10. and first['truth'] == 1000


def test_single_refusal_keeps_all_279_cases_and_both_126_key_denominators(source):
    protocol = build(source)
    target = protocol['roots'][0]['cases'][3]['candidate_sha256']
    _, records = measure(protocol, refused_vector=target)
    public = subset.summarize_records(protocol, records)
    overall = public['groups']['overall']
    single = overall['arms']['single_truth']
    assert overall['cases_expected'] == 279
    assert single['coverage'] == {'expected': 126, 'attempted': 126, 'verified': 125,
                                  'refused': 1, 'invalid': 0, 'unavailable': 0}
    assert single['all_registered'] is None
    assert overall['arms']['joint_leave_one_out']['coverage']['expected'] == 126
    key = public['key_effects'][0]
    assert key['single_status'] == 'refused' and key['single_delta_baseline_pct'] is None
    assert key['plans']['single'] is None
    assert len(public['key_effects']) == 126


def test_missing_root_is_explicitly_unavailable_with_all_registered_metrics_empty(completed):
    protocol, original = completed
    records = dict(original)
    records.pop(1)
    public = subset.summarize_records(protocol, records)
    overall = public['groups']['overall']
    assert overall['cases_expected'] == 279
    assert overall['arms']['single_truth']['coverage']['unavailable'] == 14
    assert overall['arms']['joint_leave_one_out']['coverage']['unavailable'] == 14
    assert all(arm['all_registered'] is None for arm in overall['arms'].values())
    missing = [row for row in public['key_effects'] if row['root_index'] == 1]
    assert len(missing) == 14
    assert all(row['single_delta_baseline_pct'] is row['loo_delta_joint_pct'] is None for row in missing)


def test_truth_reference_failure_discards_pending_prefix_cache_and_keeps_denominators(source):
    protocol = build(source)
    refused = audit.digest(protocol['roots'][0]['truth'])
    _, records = measure(protocol, refused_vector=refused)
    assert records[1]['measurements'] == []
    assert [row['status'] for row in records[1]['observations']] == ['refused'] * 31
    public = subset.summarize_records(protocol, records)
    for arm, expected in [('baseline', 1), ('joint_high_error', 1), ('full_truth', 1),
                          ('single_truth', 14), ('joint_leave_one_out', 14)]:
        entry = public['groups']['overall']['arms'][arm]
        assert entry['coverage']['refused'] == expected
        assert entry['all_registered'] is None


def test_joint_reference_failure_keeps_relative_key_effects_missing(source):
    protocol = build(source)
    refused = protocol['roots'][0]['cases'][1]['candidate_sha256']
    _, records = measure(protocol, refused_vector=refused)
    public = subset.summarize_records(protocol, records)
    first = [row for row in public['key_effects'] if row['root_index'] == 1]
    assert len(first) == 14 and all(row['loo_delta_joint_pct'] is None for row in first)
    loo = public['groups']['overall']['arms']['joint_leave_one_out']
    assert loo['coverage']['verified'] == 126
    assert loo['verified_only']['delta_joint_pct']['n'] == 112
    assert loo['relative_joint_coverage'] == {'expected': 126, 'verified': 112, 'unavailable': 14}
    assert loo['all_registered'] is None


def test_candidate_p_error_below_one_is_kept_in_public_quantiles(source):
    protocol = build(source)
    _, records = measure(protocol, single_cost=50.)
    public = subset.summarize_records(protocol, records)
    single = public['groups']['overall']['arms']['single_truth']['all_registered']
    assert single['p_error_below_one'] == 9
    assert single['p_error']['p0'] == 50 / 70


@pytest.mark.parametrize('mutation', ['card_hash', 'physical', 'reported_q', 'reported_p', 'reported_plan_change',
                                     'case_hash', 'key_index', 'key_hash', 'duplicate_case', 'duplicate_event',
                                     'missing_case', 'missing_event', 'foreign_sql', 'engine', 'extra_root',
                                     'collapse_integer_float_truth', 'hash_memory'])
def test_summary_reaudits_full_event_payload_and_registered_case_identity(completed, mutation):
    protocol, original = completed
    records = copy.deepcopy(original)
    record = records[1]
    event = record['measurements'][0]['event']
    if mutation == 'card_hash':
        event['selection_card_hash'] = '0' * 64
    elif mutation == 'physical':
        event['recost']['Plan']['Inner Unique'] = True
    elif mutation == 'reported_q':
        record['observations'][0]['measured']['q_error']['baseline'] += 1
    elif mutation == 'reported_p':
        record['observations'][0]['measured']['p_error']['baseline'] += 1
    elif mutation == 'reported_plan_change':
        record['observations'][0]['measured']['plan_changed'] = True
    elif mutation == 'case_hash':
        record['observations'][3]['candidate_sha256'] = '0' * 64
    elif mutation == 'key_index':
        record['observations'][3]['key_index'] = 2
    elif mutation == 'key_hash':
        record['observations'][3]['native_key_sha256'] = '0' * 64
    elif mutation == 'duplicate_case':
        record['observations'].append(copy.deepcopy(record['observations'][0]))
    elif mutation == 'duplicate_event':
        record['measurements'].append(copy.deepcopy(record['measurements'][0]))
    elif mutation == 'missing_case':
        record['observations'].pop()
    elif mutation == 'missing_event':
        record['measurements'].pop()
    elif mutation == 'foreign_sql':
        record['measurements'][0]['sql'] = 'SELECT COUNT(*) FROM unrelated'
    elif mutation == 'engine':
        record['deployment']['deployment_manifest_sha256'] = '0' * 64
    elif mutation == 'extra_root':
        records[10] = copy.deepcopy(record)
    elif mutation == 'hash_memory':
        record['deployment']['preserve_hash_mem'] = False
    else:
        truth_float = protocol['roots'][0]['cases'][2]['candidate_sha256']
        record['measurements'] = [item for item in record['measurements'] if item['estimate_sha256'] != truth_float]
    with pytest.raises((ValueError, KeyError, audit.AuditError)):
        subset.summarize_records(protocol, records)


def test_reference_parity_includes_the_complete_r2_measurement_dictionary(completed):
    protocol, records = copy.deepcopy(completed)
    protocol['roots'][0]['reference_measured']['baseline']['q_error']['baseline'] += 1
    with pytest.raises(ValueError, match='reference'):
        subset.summarize_records(protocol, records)


def registered_fixture(tmp_path, monkeypatch, source):
    protocol = build(source)
    data, evidence, engine, code = (tmp_path / name for name in ('vectors-source.json', 'results-source.json', 'engine.bin', 'source.py'))
    data.write_text(json.dumps({'synthetic_protocol_sha256': audit.digest(protocol)}))
    evidence.write_text(json.dumps({'synthetic_complete_source_cases': source[0]['case_count']}))
    engine.write_bytes(b'synthetic pinned native engine')
    code.write_text('synthetic frozen source\n')
    bindings = {'files': {str(path): subset.common._hash(path) for path in (data, evidence, engine)},
                'sources': {str(code): subset.common._hash(code)}, 'runtime': str(tmp_path / 'unused-runtime')}
    monkeypatch.setattr(subset, '_protocol', lambda: copy.deepcopy(protocol))
    monkeypatch.setattr(subset, '_bindings', lambda: copy.deepcopy(bindings))
    directory = tmp_path / 'registered'
    pin = subset.register(directory)
    return SimpleNamespace(directory=directory, pin=pin, protocol=protocol, data=data, evidence=evidence,
                           engine=engine, code=code, bindings=bindings)


@pytest.mark.parametrize('target', ['registration', 'data', 'evidence', 'engine', 'code'])
def test_registration_input_changes_fail_before_postgresql(tmp_path, monkeypatch, source, target):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    vector_pin = subset.vectors(fixture.directory, fixture.pin)
    path = fixture.directory / 'registration.json' if target == 'registration' else getattr(fixture, target)
    path.write_bytes(path.read_bytes() + b' ')
    called = []
    monkeypatch.setattr(subset.export, '_tpcds', lambda plan: called.append(plan))
    with pytest.raises(ValueError, match='fingerprint'):
        subset.measure(fixture.directory, fixture.pin, vector_pin)
    assert not called


@pytest.mark.parametrize('mutation', ['runtime', 'omitted_file', 'omitted_source', 'policy', 'preflight'])
def test_new_registration_hash_cannot_omit_bindings_or_change_registered_policy(tmp_path, monkeypatch, source, mutation):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    path = fixture.directory / 'registration.json'
    value = json.loads(path.read_bytes())
    if mutation == 'runtime':
        value['bindings']['runtime'] = str(tmp_path / 'another-runtime')
    elif mutation == 'omitted_file':
        value['bindings']['files'].pop(next(iter(value['bindings']['files'])))
    elif mutation == 'omitted_source':
        value['bindings']['sources'] = {}
    elif mutation == 'policy':
        value['policy']['budget']['cases'] = 280
    else:
        value['preflight_sha256'] = '0' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        subset.load_registration(fixture.directory, subset.common._hash(path))


def test_private_registration_permissions_and_existing_output_are_preserved(tmp_path, monkeypatch, source):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    path = fixture.directory / 'registration.json'
    original = path.read_bytes()
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        subset.register(fixture.directory)
    assert path.read_bytes() == original
    path.chmod(0o644)
    with pytest.raises(ValueError, match='owner-only'):
        subset.load_registration(fixture.directory, fixture.pin)


def test_vectors_remain_bound_to_source_references_after_registration(tmp_path, monkeypatch, source):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    altered = copy.deepcopy(fixture.protocol)
    altered['roots'][0]['reference_measured']['baseline']['q_error']['baseline'] += 1
    monkeypatch.setattr(subset, '_protocol', lambda: altered)
    with pytest.raises(ValueError, match='registration'):
        subset.vectors(fixture.directory, fixture.pin)
    assert not (fixture.directory / 'vectors.json').exists()


def test_stage_vector_tamper_is_rejected_before_any_native_call(tmp_path, monkeypatch, source):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    subset.vectors(fixture.directory, fixture.pin)
    path = fixture.directory / 'vectors.json'
    value = json.loads(path.read_bytes())
    root = value['protocol']['roots'][0]
    root['cases'][3]['candidate'][root['root_key']] += 1
    path.write_text(json.dumps(value))
    called = []
    monkeypatch.setattr(subset.export, '_tpcds', lambda plan: called.append(plan))
    with pytest.raises(ValueError, match='vectors'):
        subset.measure(fixture.directory, fixture.pin, subset.common._hash(path))
    assert not called


def measured_stage_fixture(tmp_path, monkeypatch, source):
    fixture = registered_fixture(tmp_path, monkeypatch, source)
    fixture.vector_pin = subset.vectors(fixture.directory, fixture.pin)
    monkeypatch.setattr(subset.export, '_tpcds', lambda plan: nullcontext(Client(fixture.protocol['roots'])))
    fixture.results_pin = subset.measure(fixture.directory, fixture.pin, fixture.vector_pin)
    return fixture


def test_explicit_results_hash_and_all_stages_reconstruct_an_idempotent_summary(tmp_path, monkeypatch, source):
    fixture = measured_stage_fixture(tmp_path, monkeypatch, source)
    public = subset.summary(fixture.directory, fixture.pin, fixture.vector_pin, fixture.results_pin)
    assert public['results_sha256'] == fixture.results_pin
    assert public['groups']['overall']['cases_expected'] == 279
    assert subset.summary(fixture.directory, fixture.pin, fixture.vector_pin, fixture.results_pin) == public
    path = fixture.directory / 'results.json'
    original = path.read_bytes()
    with pytest.raises(ValueError, match='already exists'):
        subset.measure(fixture.directory, fixture.pin, fixture.vector_pin)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='fingerprint'):
        subset.summary(fixture.directory, fixture.pin, fixture.vector_pin, '0' * 64)
    assert (fixture.directory / 'root-0001.json').stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('mutation', ['missing_root', 'duplicate_root', 'root_vector_pin'])
def test_result_index_order_coverage_and_root_stamps_are_locked(tmp_path, monkeypatch, source, mutation):
    fixture = measured_stage_fixture(tmp_path, monkeypatch, source)
    path = fixture.directory / 'results.json'
    value = json.loads(path.read_bytes())
    if mutation == 'missing_root':
        value['roots'].pop()
    elif mutation == 'duplicate_root':
        value['roots'][1] = copy.deepcopy(value['roots'][0])
    else:
        first = value['roots'][0]
        root_path = fixture.directory / first['file']
        record = json.loads(root_path.read_bytes())
        record['vectors_sha256'] = '0' * 64
        root_path.write_text(json.dumps(record))
        first['sha256'] = subset.common._hash(root_path)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        subset.summary(fixture.directory, fixture.pin, fixture.vector_pin, subset.common._hash(path))
    assert not (fixture.directory / 'summary.json').exists()
