"""Synthetic registration and replay fixtures for the support-only joint probe."""
import copy
import json
import math
from contextlib import nullcontext

import pytest
import torch

from cardest_doctor.framework import pg_audit as pg
from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_PIN
from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_PIN
from cardest_doctor.framework.parameterized_replay import INDEX_REPLAY_PIN
from tools import wsp_joint_oracle_probe as probe


def fixture_result(*, roots=1, no_high_error=False, missing_slot=False):
    result = {'roots': {}, 'observations': {}, 'trials': []}
    for index in range(roots):
        uid = f'private-root-{index}'
        sql = ('SELECT COUNT(*) FROM a,b,c,d WHERE a.id=b.id AND b.id=c.id AND c.id=d.id '
               f'AND a.id>{index}')
        ab = 'SELECT COUNT(*) FROM a,b WHERE a.id=b.id'
        alias_ab = 'SELECT COUNT(*) FROM b bb,a aa WHERE bb.id=aa.id'
        bc = 'SELECT COUNT(*) FROM b,c WHERE b.id=c.id'
        abc = 'SELECT COUNT(*) FROM a,b,c WHERE a.id=b.id AND b.id=c.id'
        cd = 'SELECT COUNT(*) FROM c,d WHERE c.id=d.id'
        leaf = 'SELECT COUNT(*) FROM a'
        full_tables = sql + ' AND d.id<999'
        native = {sql: sql, ab: ab, '/* alias */ ' + alias_ab: alias_ab,
                  bc: bc, abc: abc, cd: cd, leaf: leaf, full_tables: full_tables}
        obs = {
            sql: (10000., 1), ab: (300., 0), alias_ab: (300., 0), bc: (300., 10),
            abc: (10., 300), cd: (20., 10), leaf: (10000., 1), full_tables: (10000., 1),
        }
        for statement, (baseline, truth) in obs.items():
            if no_high_error and statement not in (sql, leaf, full_tables):
                baseline = float(truth)
            result['observations'][statement] = {'baseline': baseline, 'truth': truth,
                                                  'upper': 1_000_000, 'pg': 20}
        baseline = {key: float(result['observations'][statement]['baseline']) for key, statement in native.items()}
        truth = {key: result['observations'][statement]['truth'] for key, statement in native.items()}
        result['roots'][uid] = {'sql': sql, 'root_key': sql, 'native': native,
                                'selected_keys': [ab] if missing_slot else [ab, bc],
                                'fold': probe.FOLDS[index % 2],
                                'baseline_vector_sha256': pg.digest(baseline), 'truth_vector_sha256': pg.digest(truth)}
        result['trials'].append({'uid': uid, 'status': 'verified',
                                 'true_costs': {'baseline': 100., 'truth': 80., 'candidate': 70.}})
    return result


def deployment():
    return {**pg.PATCH_PINS, pg.V4_PATCH_FIELD: pg.V4_PATCH_SHA256,
            INDEX_REPLAY_PIN: pg.V5_PATCH_SHA256, FINALIZE_REPLAY_PIN: pg.V6_PATCH_SHA256,
            OUTER_GATHER_REPLAY_PIN: pg.V7_PATCH_SHA256,
            'deployment_manifest_sha256': probe.ENGINE_SHA256, 'preserve_hash_mem': True,
            'postgres_sha256': 'a' * 64, 'pg_hint_plan_sha256': 'b' * 64,
            'work_mem': '4MB', 'hash_mem_multiplier': '1'}


class FakeClient:
    def __init__(self, protocol, *, refuse_joint=False, inconsistent_partial_cost=False):
        self.roots = {root['sql']: root for root in protocol['roots']}
        self.deployment = deployment()
        self.calls = []
        self.refuse_joint = refuse_joint
        self.inconsistent_partial_cost = inconsistent_partial_cost

    def discover(self, sql):
        return list(self.roots[sql]['truth'])

    def measure(self, sql, estimates, truth):
        assert not torch.is_grad_enabled()
        root = self.roots[sql]
        self.calls.append((sql, pg.digest(estimates), pg.digest(truth)))
        joint = next(case for case in root['cases'] if case['arm'] == 'joint_high_error')['candidate']
        if self.refuse_joint and estimates == joint:
            error = pg.AuditError('all fixed-plan attempts changed the selected physical plan')
            error.private_detail = {'differences': [['root.Inner Unique', [True, False]]],
                                    'closest': {'private_sql': sql}}
            raise error
        if estimates == truth:
            kind, cost = 'Index Only Scan', 80.
        elif estimates == root['baseline']:
            kind, cost = 'Seq Scan', 100.
        else:
            kind, cost = 'Index Scan', 70.
            if self.inconsistent_partial_cost and estimates == joint:
                cost = 71.
        plan = {'Plan': {'Node Type': kind, 'Alias': 'private_table', 'Total Cost': cost}}
        return {'selected': plan, 'repeat': plan, 'recost': plan, 'true_cost': cost,
                'selection_card_hash': pg.digest(estimates), 'recost_card_hash': pg.digest(truth)}


def measure(protocol, **kwargs):
    client, records = FakeClient(protocol, **kwargs), {}
    with torch.enable_grad():
        probe.measure_protocol(client, protocol, lambda index, evidence: records.update({index: evidence}))
    return client, records


def test_joint_covers_all_qualifying_native_aliases_and_protects_root_singletons():
    protocol = probe.build_protocol(fixture_result(), expected_roots=1)
    root, = protocol['roots']
    assert protocol['case_count'] == 5 and protocol['single_slots'] == 2
    joint = next(case for case in root['cases'] if case['arm'] == 'joint_high_error')
    assert len(joint['selected_keys']) == 4
    assert len(joint['selected_keys']) > len(root['cases'][1]['selected_keys']) + len(root['cases'][2]['selected_keys'])
    assert sum(key.startswith('/* alias */') for key in joint['selected_keys']) == 1
    for key, baseline in root['baseline'].items():
        assert joint['candidate'][key] == (float(root['truth'][key]) if key in root['high_error_keys'] else baseline)
    assert joint['candidate'][root['root_key']] == root['baseline'][root['root_key']]
    for case in root['cases'][1:3]:
        assert case['changed_keys'] == case['selected_keys']
        assert len(case['changed_keys']) == 1
    full = root['cases'][-1]
    assert full['candidate'] == root['truth']
    assert root['root_key'] in full['changed_keys']


@pytest.mark.parametrize('baseline,truth,expected', [
    (0., 8, False), (8., 0, False), (10., 0, False),
    (10. * math.exp(2), 0, False),
    (10. * math.exp(2 + 1e-9), 0, True),
    (10. * math.exp(2 - 1e-9), 0, False),
    (10., 74, True), (10., 73, False),
])
def test_high_error_floor_and_strict_boundary(baseline, truth, expected):
    assert probe.high_error(baseline, truth) is expected


@pytest.mark.parametrize('baseline,truth', [(float('nan'), 10), (-1., 10), (10., -1), (True, 0), (10., 2.5)])
def test_invalid_threshold_inputs_fail(baseline, truth):
    with pytest.raises(ValueError):
        probe.high_error(baseline, truth)


def test_original_denominators_missing_slot_and_zero_eligible_are_retained():
    protocol = probe.build_protocol(fixture_result(roots=2, no_high_error=True, missing_slot=True), expected_roots=2)
    _, records = measure(protocol)
    result = probe.summarize_records(protocol, records)
    arms = result['groups']['overall']['arms']
    assert arms['single_truth']['coverage'] == {'expected': 4, 'attempted': 2, 'verified': 2,
                                                'refused': 0, 'unavailable': 2, 'invalid': 0}
    assert arms['single_truth']['all_registered'] is None
    assert arms['joint_high_error']['coverage']['verified'] == 2
    assert arms['joint_high_error']['joint_no_eligible_keys'] == 2
    assert arms['joint_high_error']['joint_eligible_roots'] == 0
    assert arms['joint_high_error']['verified_only']['cost_ratio']['p50'] == 1
    assert arms['joint_high_error']['verified_only']['plan_changes'] == 0
    assert result['groups']['overall']['paired_complete_roots']['n'] == 0
    assert result['groups']['reference']['roots_expected'] == result['groups']['probe']['roots_expected'] == 1
    assert result['groups']['reference']['table_counts']['4']['roots_expected'] == 1


def test_complete_cache_reconstructs_p_error_below_one_without_clamping():
    protocol = probe.build_protocol(fixture_result(roots=2), expected_roots=2)
    client, records = measure(protocol)
    assert len(client.calls) == sum(len(record['measurements']) for record in records.values())
    result = probe.summarize_records(protocol, records)
    arms = result['groups']['overall']['arms']
    single = arms['single_truth']['verified_only']
    assert single['candidate_p_error']['p50'] == 70 / 80
    assert single['candidate_p_error_below_1'] == 4
    assert single['improvements_gt_5pct'] == 4
    full = arms['full_truth']['verified_only']
    assert full['candidate_p_error']['p50'] == 1
    assert full['cost_ratio']['p50'] == 1 / full['baseline_p_error']['p50']
    public_text = json.dumps(result)
    assert all(word not in public_text for word in ('SELECT', 'private-root', 'private_table', 'root_index', 'uid'))
    assert result['groups']['overall']['paired_complete_roots']['n'] == 2


def test_native_refusal_keeps_full_registered_denominator_and_safe_public_aggregate():
    protocol = probe.build_protocol(fixture_result(), expected_roots=1)
    _, records = measure(protocol, refuse_joint=True)
    joint = next(row for row in records[1]['observations'] if row['arm'] == 'joint_high_error')
    assert joint['status'] == 'refused' and joint['reasons'] == {'Inner Unique: True -> False': 1}
    result = probe.summarize_records(protocol, records)
    arm = result['groups']['overall']['arms']['joint_high_error']
    assert arm['coverage']['expected'] == arm['coverage']['refused'] == arm['coverage']['attempted'] == 1
    assert not arm['full_coverage'] and arm['all_registered'] is None
    assert 'SELECT' not in json.dumps(result)


def test_same_physical_plan_cost_must_match_across_interventions():
    protocol = probe.build_protocol(fixture_result(), expected_roots=1)
    with pytest.raises(ValueError, match='identical physical plans'):
        measure(protocol, inconsistent_partial_cost=True)


def test_historical_reference_drift_and_cached_event_tamper_fail():
    protocol = probe.build_protocol(fixture_result(), expected_roots=1)
    _, records = measure(protocol)
    records[1]['measurements'][0]['event']['selection_card_hash'] = '0' * 64
    with pytest.raises(pg.AuditError, match='injection vector'):
        probe.summarize_records(protocol, records)
    protocol['roots'][0]['historical_costs']['baseline'] = 99.
    with pytest.raises(ValueError, match='differs from history'):
        measure(protocol)


def test_summary_rejects_relabelled_status_duplicate_event_and_wrong_slot_vector():
    protocol = probe.build_protocol(fixture_result(), expected_roots=1)
    _, original = measure(protocol)
    records = copy.deepcopy(original)
    records[1]['observations'][1]['candidate_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='vector fingerprint'):
        probe.summarize_records(protocol, records)
    records = copy.deepcopy(original)
    records[1]['measurements'].append(records[1]['measurements'][0])
    with pytest.raises(ValueError, match='duplicate cached'):
        probe.summarize_records(protocol, records)


def register_fixture(tmp_path, monkeypatch):
    source, code, engine = (tmp_path / name for name in ('source.json', 'code.py', 'engine'))
    source.write_text(json.dumps({'result': fixture_result()}))
    code.write_text('source binding\n')
    engine.write_bytes(b'native engine binding')
    monkeypatch.setattr(probe, 'SOURCE', source)
    monkeypatch.setattr(probe, 'SOURCE_SHA256', probe._hash(source))
    monkeypatch.setattr(probe, 'ROOT_COUNT', 1)
    monkeypatch.setattr(probe, '_bindings', lambda: {
        'inputs': {str(source): probe._hash(source)}, 'sources': {str(code): probe._hash(code)},
        'engine_files': {str(engine): probe._hash(engine)}, 'runtime': 'unused', 'engine_sha256': probe.ENGINE_SHA256})
    directory = tmp_path / 'registered'
    fingerprint = probe.register(directory)
    return directory, fingerprint, source, code, engine


@pytest.mark.parametrize('target', ['registration', 'source', 'code', 'engine'])
def test_registration_and_bound_files_are_checked_before_measurement(tmp_path, monkeypatch, target):
    directory, fingerprint, source, code, engine = register_fixture(tmp_path, monkeypatch)
    assert probe.load_registration(directory, fingerprint)['protocol']['case_count'] == 5
    selected = {'registration': directory / 'registration.json', 'source': source, 'code': code, 'engine': engine}[target]
    selected.write_bytes(selected.read_bytes() + b' ')
    called = []
    monkeypatch.setattr(probe.export, '_tpcds', lambda plan: called.append(plan))
    with pytest.raises(ValueError, match='fingerprint'):
        probe.run(directory, fingerprint)
    assert not called


def test_partial_summary_does_not_lock_final_aggregate_and_complete_summary_is_reconstructed(tmp_path, monkeypatch):
    directory, fingerprint, *_ = register_fixture(tmp_path, monkeypatch)
    public = probe.summary(directory, fingerprint)
    assert not public['measurement_complete'] and not (directory / 'summary.json').exists()
    assert public['groups']['overall']['arms']['single_truth']['coverage']['expected'] == 2
    protocol = probe.load_registration(directory, fingerprint)['protocol']
    monkeypatch.setattr(probe.export, '_tpcds', lambda plan: nullcontext(FakeClient(protocol)))
    probe.run(directory, fingerprint)
    assert (directory / 'root-0001.json').stat().st_mode & 0o777 == 0o600
    public = probe.summary(directory, fingerprint)
    assert public['measurement_complete'] and (directory / 'summary.json').exists()
    assert probe.summary(directory, fingerprint) == public
    assert public['groups']['overall']['arms']['single_truth']['coverage']['verified'] == 2
    path = directory / 'root-0001.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='fingerprint'):
        probe.summary(directory, fingerprint)


def test_source_root_denominator_and_native_mapping_fail_closed():
    source = fixture_result()
    with pytest.raises(ValueError, match='denominator'):
        probe.build_protocol(source, expected_roots=48)
    root = next(iter(source['roots'].values()))
    root['native']['SELECT COUNT(*) FROM wrong_table'] = next(iter(source['observations']))
    with pytest.raises(ValueError, match='disagree'):
        probe.build_protocol(source, expected_roots=1)


def test_existing_registration_directory_is_preserved(tmp_path, monkeypatch):
    directory, _, *_ = register_fixture(tmp_path, monkeypatch)
    original = (directory / 'registration.json').read_bytes()
    with pytest.raises(FileExistsError):
        probe.register(directory)
    assert (directory / 'registration.json').read_bytes() == original
