"""Register and audit single-key and leave-one-out support plan interventions."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from cardest_doctor.framework.pg_audit import _audit_row, digest, native_replay_method
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.sql import parse_sql
from tools import wsp_joint_oracle_probe as common
from tools import wsp_plan_sensitive_workload as workload
from tools import wsp_same_db_export as export
from wsp_card.core.pg_judge import AuditItem, _prepare, _q_error
from wsp_card.runs.gate3_judge import _ReplayCache, _native_rows

PROJECT, RUNTIME = common.PROJECT, common.RUNTIME
SOURCE = RUNTIME / 'sales-five-plan-r2/measurement'
PREFLIGHT = SOURCE.parent / 'next-subset-preflight.json'
PREFLIGHT_SHA256 = '4aff827c04c68d1949ab62034dba653a776d829c214146e534a9f05e9da9af3b'
DEFAULT_OUTPUT = RUNTIME / 'plan-subset-nine-r1/measurement'
ENGINE_SHA256 = common.ENGINE_SHA256
REFERENCE_ARMS = ('baseline', 'joint_high_error', 'full_truth')
ARMS = (*REFERENCE_ARMS, 'single_truth', 'joint_leave_one_out')
POLICY = {
    'scope': 'Cost-selected support development diagnosis; original r2 complete pool remains 512 roots.',
    'selection': 'joint cost < 0.95 * baseline cost or joint cost > 1.05 * baseline cost; four improvement and five regression roots',
    'keys': 'Every original high-error proper multitable native key; floor 10 and strict absolute log error above 2; fourteen keys per root',
    'single_truth': 'Copy baseline and replace exactly one eligible key with certified truth.',
    'joint_leave_one_out': 'Copy original joint vector and restore exactly one eligible key to baseline.',
    'references': 'Retain original r2 baseline/joint/full-truth vectors and require exact measured reference parity.',
    'budget': {'roots': 9, 'keys': 126, 'cases': 279, 'success_cache_keys': 288, 'measure_call_upper_bound': 837},
    'operations': 'Existing _tpcds read-only verification includes 24 physical table counts; intervention measurements use EXPLAIN and fixed-plan recost with original certified support truth.',
    'evidence': 'Full physical identity, original injection hashes, deployment and same-plan true-cost equality; retain refused and unavailable registered cases.',
}


def _item(root, case):
    return AuditItem(root['uid'], 'support', 'root', root['sql'], root['root_key'],
                     root['truth'], root['baseline'], case['candidate'], root['upper'])


def _measured(root, row, cards, plans, method):
    identities, costs = _audit_row(row, {'subqueries': list(root['truth']), 'cards': cards, 'plans': plans}, method=method)
    return {'uid': root['uid'], 'split': 'support', 'kind': 'root', 'plan_digests': identities,
            'true_costs': costs, 'q_error': {arm: _q_error(row[arm], row['truth']) for arm in ('baseline', 'candidate')},
            'p_error': {arm: costs[arm] / costs['truth'] for arm in ('baseline', 'candidate')},
            'plan_changed': identities['baseline'] != identities['candidate'],
            'plan_regressed': costs['candidate'] > 1.05 * costs['baseline']}


def _parity(root, case, measured):
    if 'reference_measured' not in root:
        return
    reference = root['reference_measured']['baseline']
    for arm in ('baseline', 'truth'):
        if (measured['true_costs'][arm] != reference['true_costs'][arm]
                or measured['plan_digests'][arm] != reference['plan_digests'][arm]):
            raise ValueError('native baseline or truth reference differs from sealed r2')
    if case['arm'] in REFERENCE_ARMS and measured != root['reference_measured'][case['arm']]:
        raise ValueError('native reference measurement differs from sealed r2')


def _audit_record(root, record):
    method = native_replay_method(record['deployment'])
    if (method is None or record['deployment'].get('deployment_manifest_sha256') != ENGINE_SHA256
            or record['deployment'].get('preserve_hash_mem') is not True):
        raise ValueError('record deployment differs from the pinned V7 engine')
    if record['uid'] != root['uid'] or ('cohort' in root and record.get('cohort') != root['cohort']):
        raise ValueError('root evidence identity differs')
    cases = {case.get('case_id', case['arm']): case for case in root['cases']}
    if len(cases) != len(root['cases']):
        raise ValueError('duplicate registered case')
    observations = {}
    for observed in record['observations']:
        identity = observed.get('case_id', observed['arm'])
        if identity in observations:
            raise ValueError('duplicate observation case')
        observations[identity] = observed
    if set(observations) != set(cases):
        raise ValueError('observation set differs from registered cases')
    events = {}
    allowed = {case['candidate_sha256'] for case in root['cases']} | {digest(root['truth'])}
    for entry in record['measurements']:
        key = entry['sql'], entry['estimate_sha256'], entry['truth_sha256']
        if key in events:
            raise ValueError('duplicate cached replay event')
        if key[0] != root['sql'] or key[1] not in allowed or key[2] != digest(root['truth']):
            raise ValueError('cached replay event is outside registered vectors')
        events[key] = entry['event']
    audited, costs_by_plan, checked = set(), {}, {}
    for identity, case in cases.items():
        observed = observations[identity]
        if (observed['arm'] != case['arm'] or observed['candidate_sha256'] != case['candidate_sha256']
                or observed.get('native_key_sha256') != case.get('native_key_sha256')
                or observed.get('key_index') != case.get('key_index')):
            raise ValueError('case metadata differs from the registered vector')
        if observed['status'] not in ('verified', 'refused', 'invalid', 'unavailable'):
            raise ValueError('unknown measurement status')
        checked[identity] = {'status': observed['status']}
        if observed['status'] != 'verified':
            if 'measured' in observed:
                raise ValueError('unsuccessful case contains a successful measurement')
            continue
        _, row, cards = _prepare(_item(root, case))
        keys = {arm: (root['sql'], digest(cards[arm]), digest(cards['truth'])) for arm in ('baseline', 'candidate', 'truth')}
        plans = {arm: events[key] for arm, key in keys.items()}
        measured = _measured(root, row, cards, plans, method)
        if measured != observed['measured']:
            raise ValueError('reported measurement differs from audited replay events')
        _parity(root, case, measured)
        for arm, plan in measured['plan_digests'].items():
            if costs_by_plan.setdefault(plan, measured['true_costs'][arm]) != measured['true_costs'][arm]:
                raise ValueError('identical physical plans have different true costs')
        audited.update(keys.values())
        checked[identity]['measured'] = measured
    if audited != set(events):
        raise ValueError('cached replay events are not completely audited')
    return checked


def build_protocol(source_protocol, source_records, *, expected_source_roots=512, expected_roots=9,
                   expected_keys_per_root=14, expected_cohorts=(4, 5)):
    roots = source_protocol['roots']
    if (len(roots) != expected_source_roots or source_protocol['root_count'] != expected_source_roots
            or source_protocol['case_count'] != 3 * expected_source_roots
            or set(source_records) != set(range(1, expected_source_roots + 1))
            or len({root['uid'] for root in roots}) != len(roots)):
        raise ValueError('sealed source denominator differs')
    chosen = {'improvement': [], 'regression': []}
    for index, root in enumerate(roots, 1):
        record = source_records[index]
        observations = {value['arm']: value for value in record['observations']}
        cases = {case['arm']: case for case in root['cases']}
        if (root['status'] != 'verified' or record['uid'] != root['uid'] or len(record['observations']) != 3
                or len(root['cases']) != 3 or set(observations) != set(REFERENCE_ARMS) or set(cases) != set(REFERENCE_ARMS)
                or any(value['status'] != 'verified' for value in observations.values())):
            raise ValueError('sealed source references are incomplete')
        for arm in REFERENCE_ARMS:
            if observations[arm]['candidate_sha256'] != cases[arm]['candidate_sha256']:
                raise ValueError('sealed source candidate fingerprint differs')
        costs = observations['joint_high_error']['measured']['true_costs']
        if not all(common._number(value) and value > 0 for value in costs.values()):
            raise ValueError('sealed source cost is invalid')
        if costs['candidate'] < .95 * costs['baseline']:
            chosen['improvement'].append(index)
        elif costs['candidate'] > 1.05 * costs['baseline']:
            chosen['regression'].append(index)
    if tuple(len(indices) for indices in chosen.values()) != expected_cohorts:
        raise ValueError('cost-selected cohort denominators differ')
    selected, manifest, all_sources, all_groups, cache_keys = [], [], set(), set(), 0
    for cohort, indices in chosen.items():
        for source_index in indices:
            original = roots[source_index - 1]
            tables = set(parse_sql(original['sql']).tables)
            proper, aliases = [], set()
            for key in sorted(original['truth']):
                parsed = parse_subquery(key, None)
                semantic = _semantic_key(parsed)
                if semantic in aliases:
                    raise ValueError('source contains same-semantic native aliases')
                aliases.add(semantic)
                if not set(parsed.tables) <= tables:
                    raise ValueError('native key escapes its root')
                if 2 <= len(parsed.tables) and set(parsed.tables) < tables:
                    proper.append(key)
            eligible = sorted(original['high_error_keys'])
            if (len(eligible) != expected_keys_per_root or eligible != proper
                    or any(not common.high_error(original['baseline'][key], original['truth'][key]) for key in eligible)):
                raise ValueError('eligible proper native keys differ from preflight')
            sources = set(original['legacy_sources'])
            if (not sources or len(sources) != len(original['legacy_sources']) or sources & all_sources
                    or original['source_group'] in all_groups):
                raise ValueError('selected source lineage overlaps or is missing')
            all_sources.update(sources)
            all_groups.add(original['source_group'])
            by_arm = {case['arm']: case for case in original['cases']}
            expected_joint = dict(original['baseline'])
            expected_joint.update({key: float(original['truth'][key]) for key in eligible})
            expected_refs = {'baseline': original['baseline'], 'joint_high_error': expected_joint,
                             'full_truth': {key: float(value) for key, value in original['truth'].items()}}
            if any(by_arm[arm]['candidate'] != expected_refs[arm] for arm in REFERENCE_ARMS):
                raise ValueError('sealed reference vector differs from its intervention')
            cases, key_rows = [], []

            def add(arm, key, candidate, key_index=None):
                fingerprint = digest(candidate)
                key_hash = sha256(key.encode()).hexdigest() if key is not None else None
                case = {'case_id': arm + (':' + key_hash if key_hash else ''), 'arm': arm,
                        'native_key_sha256': key_hash, 'key_index': key_index,
                        'candidate': candidate, 'candidate_sha256': fingerprint}
                _prepare(_item(original, case))
                cases.append(case)
                manifest.append({'root': original['uid'], 'arm': arm, 'native_key_sha256': key_hash,
                                 'candidate_sha256': fingerprint})

            for case in original['cases']:
                if case['candidate_sha256'] != digest(case['candidate']):
                    raise ValueError('source reference vector hash differs')
                add(case['arm'], None, dict(case['candidate']))
            for key_index, key in enumerate(eligible, 1):
                key_rows.append({'key_index': key_index, 'native_key': key, 'native_key_sha256': sha256(key.encode()).hexdigest(),
                    'join_width': len(parse_subquery(key, None).tables),
                    'error_direction': 'under' if original['baseline'][key] < original['truth'][key] else 'over',
                    'baseline': original['baseline'][key], 'truth': original['truth'][key]})
                candidate = dict(original['baseline'])
                candidate[key] = float(original['truth'][key])
                add('single_truth', key, candidate, key_index)
            for key_index, key in enumerate(eligible, 1):
                candidate = dict(expected_joint)
                candidate[key] = original['baseline'][key]
                add('joint_leave_one_out', key, candidate, key_index)
            candidate_hashes = {case['candidate_sha256'] for case in cases}
            if len(candidate_hashes) != len(cases):
                raise ValueError('registered diagnostic vectors overlap')
            cache_keys += len(candidate_hashes | {digest(original['truth'])})
            selected.append({**original, 'source_index': source_index, 'cohort': cohort, 'cases': cases, 'keys': key_rows,
                'reference_measured': {value['arm']: value['measured'] for value in source_records[source_index]['observations']}})
    if len(selected) != expected_roots:
        raise ValueError('selected root denominator differs')
    return {'root_count': len(selected), 'case_count': len(manifest), 'key_count': len(selected) * expected_keys_per_root,
            'source_pool_roots': expected_source_roots, 'roots': selected, 'manifest_sha256': digest(manifest),
            'selection_set_sha256': digest([roots[index - 1]['uid'] for index in sorted(sum(chosen.values(), []))]),
            'success_cache_keys': cache_keys}


def _load_source():
    common._check(PREFLIGHT, PREFLIGHT_SHA256)
    preflight = common._read_private(PREFLIGHT)
    for path, expected in preflight['input_sha256'].items():
        common._check(path, expected)
    common._check(SOURCE / 'summary.json', preflight['summary_sha256'])
    regpin = preflight['input_sha256'][str(SOURCE / 'registration.json')]
    vectorpin = preflight['input_sha256'][str(SOURCE / 'vectors.json')]
    _, value = workload._locked_vectors(SOURCE, regpin, vectorpin)
    index = common._read_private(SOURCE / 'results.json')
    if index['registration_sha256'] != regpin or index['vectors_sha256'] != vectorpin or len(index['roots']) != 512:
        raise ValueError('sealed source measurement index differs')
    records = {}
    for ordinal, item in enumerate(index['roots'], 1):
        if item['file'] != f'root-{ordinal:04d}.json':
            raise ValueError('sealed source result order differs')
        common._check(SOURCE / item['file'], item['sha256'])
        record = common._read_private(SOURCE / item['file'])
        if record['registration_sha256'] != regpin or record['vectors_sha256'] != vectorpin:
            raise ValueError('sealed source record provenance differs')
        _audit_record(value['protocol']['roots'][ordinal - 1], record)
        records[ordinal] = record
    return preflight, value['protocol'], records


def _protocol():
    preflight, source, records = _load_source()
    protocol = build_protocol(source, records)
    if (protocol['case_count'] != 279 or protocol['key_count'] != 126 or protocol['success_cache_keys'] != 288
            or protocol['manifest_sha256'] != preflight['candidate_rule']['planned_vector_manifest_sha256']
            or protocol['selection_set_sha256'] != preflight['selection']['selection_set_sha256']):
        raise ValueError('planned vectors differ from the locked preflight')
    return protocol


def _bindings():
    common._check(PREFLIGHT, PREFLIGHT_SHA256)
    preflight = common._read_private(PREFLIGHT)
    original = common._read_private(SOURCE / 'registration.json')['bindings']
    files = {**original['files'], **preflight['input_sha256'], str(PREFLIGHT): PREFLIGHT_SHA256,
             str(SOURCE / 'summary.json'): preflight['summary_sha256']}
    results = common._read_private(SOURCE / 'results.json')
    files.update({str(SOURCE / row['file']): row['sha256'] for row in results['roots']})
    sources = {**original['sources'], **{str(PROJECT / name): common._hash(PROJECT / name) for name in
        ('price_repro/tools/wsp_plan_subset_probe.py', 'price_repro/tests/test_wsp_plan_subset_probe.py')}}
    for path, expected in {**files, **sources}.items():
        common._check(path, expected)
    return {'files': files, 'sources': sources, 'runtime': original['runtime']}


@torch.no_grad()
def register(directory):
    protocol, bindings = _protocol(), _bindings()
    directory = Path(directory).resolve()
    directory.mkdir(mode=0o700, exist_ok=False)
    return common._write(directory / 'registration.json', {'schema': 1, 'policy': POLICY, 'bindings': bindings,
        'preflight_sha256': PREFLIGHT_SHA256, 'protocol_sha256': digest(protocol),
        'manifest_sha256': protocol['manifest_sha256'], 'selection_set_sha256': protocol['selection_set_sha256']})


def load_registration(directory, fingerprint):
    common._check(Path(directory) / 'registration.json', fingerprint)
    registered = common._read_private(Path(directory) / 'registration.json')
    if registered['schema'] != 1 or registered['policy'] != POLICY or registered['preflight_sha256'] != PREFLIGHT_SHA256:
        raise ValueError('registered subset policy differs')
    if registered['bindings'] != _bindings():
        raise ValueError('registered input, source or runtime bindings differ')
    for group in ('files', 'sources'):
        for path, expected in registered['bindings'][group].items():
            common._check(path, expected)
    return registered


@torch.no_grad()
def vectors(directory, registration_sha256):
    registered, protocol = load_registration(directory, registration_sha256), _protocol()
    if (digest(protocol) != registered['protocol_sha256'] or protocol['manifest_sha256'] != registered['manifest_sha256']
            or protocol['selection_set_sha256'] != registered['selection_set_sha256']):
        raise ValueError('vectors differ from their registration')
    return common._write(Path(directory) / 'vectors.json', {'registration_sha256': registration_sha256, 'protocol': protocol})


def _locked_vectors(directory, registration_sha256, vectors_sha256):
    registered = load_registration(directory, registration_sha256)
    value = workload._stage(directory, 'vectors.json', vectors_sha256, registration_sha256)
    protocol = _protocol()
    if value['protocol'] != protocol or digest(protocol) != registered['protocol_sha256']:
        raise ValueError('locked vectors differ from sealed source evidence')
    return registered, protocol


@torch.no_grad()
def measure_protocol(client, protocol, write_root):
    assert not torch.is_grad_enabled()
    if native_replay_method(client.deployment) is None or client.deployment.get('deployment_manifest_sha256') != ENGINE_SHA256:
        raise ValueError('pinned V7 replay engine required')
    for index, root in enumerate(protocol['roots'], 1):
        cache, observations = _ReplayCache(ENGINE_SHA256), []
        for case in root['cases']:
            observed = {key: case[key] for key in ('case_id', 'arm', 'native_key_sha256', 'key_index', 'candidate_sha256')}
            rows, refused, reasons = _native_rows(client, (_item(root, case),), allow_frozen=False, cache=cache, record_cache=True)
            if refused:
                if refused != 1 or rows:
                    raise ValueError('ambiguous native refusal')
                observed.update(status='refused', reasons=dict(reasons))
            else:
                if len(rows) != 1:
                    raise ValueError('native audit result is incomplete')
                _parity(root, case, rows[0])
                observed.update(status='verified', measured=rows[0])
            observations.append(observed)
        record = {'uid': root['uid'], 'cohort': root['cohort'], 'observations': observations,
            'measurements': [{'sql': key[0], 'estimate_sha256': key[1], 'truth_sha256': key[2], 'event': event}
                             for key, event in sorted(cache.measurements.items())], 'deployment': client.deployment}
        _audit_record(root, record)
        write_root(index, record)


@torch.no_grad()
def measure(directory, registration_sha256, vectors_sha256):
    directory = Path(directory)
    registered, protocol = _locked_vectors(directory, registration_sha256, vectors_sha256)
    if any(directory.glob('root-*.json')) or (directory / 'results.json').exists():
        raise ValueError('measurement output already exists')
    files = []

    def write_root(index, record):
        record.update(registration_sha256=registration_sha256, vectors_sha256=vectors_sha256)
        name = f'root-{index:04d}.json'
        files.append({'file': name, 'sha256': common._write(directory / name, record)})
        print(json.dumps({'completed': index, 'expected': protocol['root_count'],
                          'statuses': dict(Counter(row['status'] for row in record['observations']))}), flush=True)

    with export._tpcds({'runtime': registered['bindings']['runtime']}) as client:
        measure_protocol(client, protocol, write_root)
    return common._write(directory / 'results.json', {'registration_sha256': registration_sha256,
        'vectors_sha256': vectors_sha256, 'roots': files})


def summarize_records(protocol, records):
    if set(records) - set(range(1, protocol['root_count'] + 1)):
        raise ValueError('unregistered root result')
    rows, key_effects = [], []
    for root_index, root in enumerate(protocol['roots'], 1):
        checked = _audit_record(root, records[root_index]) if root_index in records else {}
        joint = checked.get('joint_high_error', {})
        joint_cost = joint['measured']['true_costs']['candidate'] if joint.get('status') == 'verified' else None
        by_key = {}
        for case in root['cases']:
            observed = checked.get(case['case_id'], {'status': 'unavailable'})
            row = {'root_index': root_index, 'cohort': root['cohort'], 'arm': case['arm'], 'status': observed['status']}
            if observed['status'] == 'verified':
                value = observed['measured']
                costs = value['true_costs']
                row.update(cost_ratio=costs['candidate'] / costs['baseline'], p_error=costs['candidate'] / costs['truth'],
                    delta_baseline_pct=100 * (costs['candidate'] / costs['baseline'] - 1),
                    plan_changed=value['plan_changed'], improvement_gt_5pct=costs['candidate'] < .95 * costs['baseline'],
                    regression_gt_5pct=costs['candidate'] > 1.05 * costs['baseline'], p_error_below_one=costs['candidate'] < costs['truth'])
                if case['arm'] == 'joint_leave_one_out' and joint_cost is not None:
                    row.update(delta_joint_pct=100 * (costs['candidate'] / joint_cost - 1),
                               improvement_over_joint_gt_5pct=costs['candidate'] < .95 * joint_cost)
            rows.append(row)
            if case['key_index'] is not None:
                by_key.setdefault(case['key_index'], {})[case['arm']] = (observed, row)
        reference = root['reference_measured']
        for key in root['keys']:
            single, single_row = by_key[key['key_index']]['single_truth']
            loo, loo_row = by_key[key['key_index']]['joint_leave_one_out']
            plans = {'baseline': reference['baseline']['plan_digests']['baseline'],
                     'joint': reference['joint_high_error']['plan_digests']['candidate'],
                     'truth': reference['full_truth']['plan_digests']['truth'],
                     'single': single.get('measured', {}).get('plan_digests', {}).get('candidate'),
                     'leave_one_out': loo.get('measured', {}).get('plan_digests', {}).get('candidate')}
            key_effects.append({'root_index': root_index, 'source_panel_index': root['source_index'], 'cohort': root['cohort'],
                **{name: key[name] for name in ('key_index', 'join_width', 'error_direction', 'baseline', 'truth')},
                'single_status': single['status'], 'leave_one_out_status': loo['status'],
                'single_delta_baseline_pct': single_row.get('delta_baseline_pct'),
                'loo_delta_joint_pct': loo_row.get('delta_joint_pct'), 'plans': plans})
    groups = {}
    for cohort in ('overall', 'improvement', 'regression'):
        members = [row for row in rows if cohort == 'overall' or row['cohort'] == cohort]
        arms = {}
        for arm in ARMS:
            arm_rows = [row for row in members if row['arm'] == arm]
            verified = [row for row in arm_rows if row['status'] == 'verified']
            counts = Counter(row['status'] for row in arm_rows)
            metrics = {'n': len(verified), **{key: common._quantiles([row[key] for row in verified if key in row])
                for key in ('cost_ratio', 'p_error', 'delta_baseline_pct', 'delta_joint_pct')},
                **{key: sum(row.get(key, False) for row in verified) for key in
                   ('plan_changed', 'improvement_gt_5pct', 'regression_gt_5pct', 'p_error_below_one', 'improvement_over_joint_gt_5pct')}}
            relative_verified = sum('delta_joint_pct' in row for row in verified)
            complete = len(verified) == len(arm_rows) and (arm != 'joint_leave_one_out' or relative_verified == len(arm_rows))
            arms[arm] = {'coverage': {'expected': len(arm_rows), 'attempted': counts['verified'] + counts['refused'],
                **{status: counts[status] for status in ('verified', 'refused', 'invalid', 'unavailable')}},
                'verified_only': metrics, 'all_registered': metrics if complete else None}
            if arm == 'joint_leave_one_out':
                arms[arm]['relative_joint_coverage'] = {'expected': len(arm_rows), 'verified': relative_verified,
                                                       'unavailable': len(arm_rows) - relative_verified}
        groups[cohort] = {'roots_expected': sum(cohort == 'overall' or root['cohort'] == cohort for root in protocol['roots']),
                         'cases_expected': len(members), 'arms': arms}
    return {'scope': POLICY['scope'], 'source_pool_roots': protocol['source_pool_roots'], 'groups': groups, 'key_effects': key_effects}


@torch.no_grad()
def summary(directory, registration_sha256, vectors_sha256, results_sha256):
    directory = Path(directory)
    _, protocol = _locked_vectors(directory, registration_sha256, vectors_sha256)
    results = workload._stage(directory, 'results.json', results_sha256, registration_sha256)
    if results['vectors_sha256'] != vectors_sha256 or len(results['roots']) != protocol['root_count']:
        raise ValueError('result index differs from registered vectors')
    records = {}
    for index, entry in enumerate(results['roots'], 1):
        if entry['file'] != f'root-{index:04d}.json':
            raise ValueError('result order differs')
        record = workload._stage(directory, entry['file'], entry['sha256'], registration_sha256)
        if record['vectors_sha256'] != vectors_sha256:
            raise ValueError('root evidence belongs to another vector lock')
        records[index] = record
    public = {'registration_sha256': registration_sha256, 'vectors_sha256': vectors_sha256,
              'results_sha256': results_sha256, **summarize_records(protocol, records)}
    path = directory / 'summary.json'
    if path.exists():
        if path.read_bytes() != common._bytes(public):
            raise ValueError('existing summary differs')
    else:
        common._write(path, public)
    return public


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('register', 'vectors', 'measure', 'summary'))
    parser.add_argument('--directory', type=Path, default=DEFAULT_OUTPUT)
    for stage in ('registration', 'vectors', 'results'):
        parser.add_argument('--' + stage + '-sha256')
    args = parser.parse_args()
    if args.command == 'register':
        result = register(args.directory)
    else:
        if not args.registration_sha256:
            parser.error('registration fingerprint required')
        if args.command == 'vectors':
            result = vectors(args.directory, args.registration_sha256)
        else:
            if not args.vectors_sha256:
                parser.error('vectors fingerprint required')
            if args.command == 'summary' and not args.results_sha256:
                parser.error('results fingerprint required')
            result = measure(args.directory, args.registration_sha256, args.vectors_sha256) if args.command == 'measure' else summary(
                args.directory, args.registration_sha256, args.vectors_sha256, args.results_sha256)
    print(json.dumps({'result': result}, ensure_ascii=False))


if __name__ == '__main__':
    main()
