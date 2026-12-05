"""Register and audit joint truth interventions on the original development roots."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat

import numpy as np
import torch

from cardest_doctor.framework.pg_audit import _audit_row, digest, native_replay_method
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.sql import parse_sql
from tools import wsp_same_db_export as export
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.runs.gate3_judge import _ReplayCache, _native_rows


PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / '.runtime/wsp-card'
SOURCE = RUNTIME / 'support-cost-v7-r2/costs.json'
SOURCE_SHA256 = '4034cec39d4d03090220bcd2ef242603ce33d7d3a55159a22761ebc6b6c98707'
ENGINE = RUNTIME / 'pg13-sports-v7/replay-engine.json'
ENGINE_SHA256 = '6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4'
PROVISION = RUNTIME / 'same-db-tpcds-v7-r1/provision_receipt.json'
PROVISION_SHA256 = 'b80f3a1acd3eb8f14492dc42545922306a539964f1b9bde2f77be4fad928f53a'
DEFAULT_OUTPUT = RUNTIME / 'joint-oracle-v7-r1'
ROOT_COUNT = 48
FOLDS = ('reference', 'probe')
ARMS = ('baseline', 'single_truth', 'joint_high_error', 'full_truth')
POLICY = {
    'scope': 'original development support roots only',
    'truth_floor': 10,
    'absolute_log_error_strictly_above': 2.0,
    'proper_multitable': 'at least two physical tables and a strict subset of the root tables',
    'single_truth': 'the two original slots; change exactly the original native key',
    'joint_high_error': 'change every qualifying native key, including all same-semantic aliases',
    'full_truth': 'replace every certified native key, including root and singletons',
    'cost_comparison': 'candidate native true cost / baseline native true cost',
    'p_error': 'native true cost / PostgreSQL selected full-truth reference plan cost',
    'improvement': 'candidate cost strictly below 0.95 times baseline cost',
    'regression': 'candidate cost strictly above 1.05 times baseline cost',
    'missing': 'retain registered denominators; publish verified-only metrics separately',
    'operations': 'retain existing live snapshot verification including row counts of 24 physical tables; interventions use EXPLAIN and fixed-plan recost with certified support truth; no new support-query truth counts, model fitting or API',
}
SOURCE_FILES = (
    'tools/wsp_joint_oracle_probe.py', 'tools/wsp_same_db_export.py',
    'tools/wsp_same_db_preflight.py', 'wsp_card/core/pg_judge.py',
    'wsp_card/runs/gate3_judge.py', 'wsp_card/runs/gate1_data.py',
    'cardest_doctor/framework/pilot_client.py', 'cardest_doctor/framework/pg_audit.py',
    'cardest_doctor/framework/parallel_finalize_replay.py',
    'cardest_doctor/framework/parallel_outer_gather_replay.py',
    'cardest_doctor/framework/parameterized_replay.py',
    'cardest_doctor/integration/audit_inputs.py', 'cardest_doctor/datasets.py',
    'tools/wsp_day6_holdout.py', 'price/sql.py',
)


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _write(path, value):
    path = Path(path)
    data = _bytes(value)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as out:
        out.write(data)
    return _hash(path)


def _read_private(path):
    path = Path(path)
    mode = path.lstat()
    if not stat.S_ISREG(mode.st_mode) or mode.st_uid != os.getuid() or mode.st_mode & 0o077:
        raise ValueError('owner-only regular evidence file required')
    return json.loads(path.read_bytes())


def _check(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or _hash(path) != expected:
        raise ValueError('registered file fingerprint differs')


def _number(value, *, integer=False):
    return (type(value) in ((int,) if integer else (int, float))
            and math.isfinite(value) and value >= 0)


def high_error(baseline, truth):
    """Use the registered floor and strict log-distance boundary."""
    if not _number(baseline) or not _number(truth, integer=True):
        raise ValueError('invalid baseline or certified truth')
    return abs(math.log(max(baseline, 10)) - math.log(max(truth, 10))) > 2.0


def _history(result, uid):
    values = {tuple(row['true_costs'][arm] for arm in ('baseline', 'truth'))
              for row in result.get('trials', ()) if row['uid'] == uid and row['status'] == 'verified'}
    if len(values) != 1:
        raise ValueError('historical root baseline and truth costs lack a unique reference')
    baseline, truth = values.pop()
    if not all(_number(value) and value > 0 for value in (baseline, truth)):
        raise ValueError('historical reference costs must be positive')
    return {'baseline': baseline, 'truth': truth}


def build_protocol(result, *, expected_roots=ROOT_COUNT):
    """Build all vectors before contacting PostgreSQL or choosing sensitive roots."""
    if len(result['roots']) != expected_roots:
        raise ValueError('original root denominator differs')
    roots = []
    for uid, source in sorted(result['roots'].items()):
        if not isinstance(uid, str) or not uid or source['fold'] not in FOLDS:
            raise ValueError('invalid original root identity or fold')
        sql, root_key, native = source['sql'], source['root_key'], source['native']
        query = parse_sql(sql)
        tables, semantic = set(query.tables), _semantic_key(query)
        if not native or root_key not in native or _semantic_key(parse_sql(native[root_key])) != semantic:
            raise ValueError('original native root differs from its SQL')
        baseline, truth, upper, pg = {}, {}, {}, {}
        proper, groups = [], {}
        for key, statement in sorted(native.items()):
            parsed = parse_sql(statement)
            if _semantic_key(parse_subquery(key, None)) != _semantic_key(parsed):
                raise ValueError('native key and certified observation SQL disagree')
            obs = result['observations'][statement]
            if (not _number(obs['baseline']) or not _number(obs['truth'], integer=True)
                    or not _number(obs['upper'], integer=True) or not _number(obs['pg'])
                    or max(obs['baseline'], obs['truth']) > obs['upper']):
                raise ValueError('invalid certified input vector')
            baseline[key], truth[key], upper[key], pg[key] = float(obs['baseline']), obs['truth'], obs['upper'], obs['pg']
            member_tables = set(parsed.tables)
            if key != root_key and len(member_tables) >= 2 and member_tables < tables:
                proper.append(key)
                groups.setdefault(_semantic_key(parsed), []).append(key)
        if source.get('baseline_vector_sha256', digest(baseline)) != digest(baseline):
            raise ValueError('original baseline vector differs')
        if source.get('truth_vector_sha256', digest(truth)) != digest(truth):
            raise ValueError('original truth vector differs')
        qualifying = set()
        for keys in groups.values():
            if len({(baseline[key], truth[key]) for key in keys}) != 1:
                raise ValueError('same-semantic native aliases have inconsistent observations')
            if high_error(baseline[keys[0]], truth[keys[0]]):
                qualifying.update(keys)
        selected = source['selected_keys']
        if len(selected) > 2 or len(set(selected)) != len(selected) or any(key not in proper for key in selected):
            raise ValueError('original slots must be distinct proper multitable keys')
        joint = dict(baseline)
        joint.update({key: float(truth[key]) for key in qualifying})
        cases = [{'arm': 'baseline', 'slot': None, 'candidate': dict(baseline), 'selected_keys': []}]
        for slot in (1, 2):
            key = selected[slot - 1] if slot <= len(selected) else None
            candidate = None if key is None else dict(baseline, **{key: float(truth[key])})
            cases.append({'arm': 'single_truth', 'slot': slot, 'candidate': candidate,
                          'selected_keys': [] if key is None else [key]})
        cases.extend((
            {'arm': 'joint_high_error', 'slot': None, 'candidate': joint, 'selected_keys': sorted(qualifying)},
            {'arm': 'full_truth', 'slot': None, 'candidate': {key: float(value) for key, value in truth.items()},
             'selected_keys': sorted(truth)},
        ))
        for case in cases:
            candidate = case['candidate']
            case['candidate_sha256'] = digest(candidate) if candidate is not None else None
            case['changed_keys'] = [] if candidate is None else sorted(key for key in baseline if baseline[key] != candidate[key])
        _prepare(AuditItem(uid, 'support', 'root', sql, root_key, truth, baseline, baseline, upper))
        roots.append({'uid': uid, 'fold': source['fold'], 'sql': sql, 'root_key': root_key,
                      'table_count': len(tables),
                      'baseline': baseline, 'truth': truth, 'upper': upper, 'pg': pg,
                      'proper_keys': sorted(proper), 'high_error_keys': sorted(qualifying),
                      'historical_costs': _history(result, uid), 'cases': cases})
    if len({root['sql'] for root in roots}) != expected_roots:
        raise ValueError('original roots must have distinct SQL')
    return {'root_count': expected_roots, 'single_slots': expected_roots * 2,
            'case_count': expected_roots * 5, 'roots': roots}


def _bindings():
    _check(PROVISION, PROVISION_SHA256)
    provision = json.loads(PROVISION.read_bytes())
    _check(ENGINE, ENGINE_SHA256)
    engine_spec = json.loads(ENGINE.read_bytes())
    engine_files = dict(provision['binary_sha256'])
    engine_files.update({str(ENGINE.parent / 'pg13-replay' / name): value
                         for name, value in engine_spec['sha256'].items()})
    for path, expected in engine_files.items():
        _check(path, expected)
    inputs = {str(SOURCE.resolve()): SOURCE_SHA256, str(PROVISION.resolve()): _hash(PROVISION),
              str(ENGINE.resolve()): ENGINE_SHA256}
    sources = {str((PROJECT / 'price_repro' / name).resolve()): _hash(PROJECT / 'price_repro' / name)
               for name in SOURCE_FILES}
    return {'inputs': inputs, 'sources': sources, 'engine_files': engine_files,
            'runtime': str(PROVISION.parent.resolve()), 'engine_sha256': ENGINE_SHA256}


def register(directory):
    directory = Path(directory).resolve()
    _check(SOURCE, SOURCE_SHA256)
    payload = json.loads(SOURCE.read_bytes())
    protocol = build_protocol(payload['result'], expected_roots=ROOT_COUNT)
    bindings = _bindings()
    directory.mkdir(mode=0o700, exist_ok=False)
    return _write(directory / 'registration.json', {'schema': 1, 'policy': POLICY,
                                                   'bindings': bindings, 'protocol': protocol})


def load_registration(directory, fingerprint):
    directory = Path(directory).resolve()
    _check(directory / 'registration.json', fingerprint)
    registration = _read_private(directory / 'registration.json')
    if registration.get('schema') != 1 or registration.get('policy') != POLICY:
        raise ValueError('registered intervention policy differs')
    for group in ('inputs', 'sources', 'engine_files'):
        for path, expected in registration['bindings'][group].items():
            _check(path, expected)
    source = json.loads(SOURCE.read_bytes())
    if build_protocol(source['result'], expected_roots=ROOT_COUNT) != registration['protocol']:
        raise ValueError('registered vectors differ from the certified source')
    return registration


def _item(root, candidate):
    return AuditItem(root['uid'], 'support', 'root', root['sql'], root['root_key'],
                     root['truth'], root['baseline'], candidate, root['upper'])


def _validate_costs(root, measured, costs_by_plan):
    costs, plans = measured['true_costs'], measured['plan_digests']
    if any(not _number(value) or value <= 0 for value in costs.values()):
        raise ValueError('native costs must be finite and positive')
    if any(costs[arm] != root['historical_costs'][arm] for arm in ('baseline', 'truth')):
        raise ValueError('native baseline or truth reference differs from history')
    for arm in ('baseline', 'candidate', 'truth'):
        if costs_by_plan.setdefault(plans[arm], costs[arm]) != costs[arm]:
            raise ValueError('identical physical plans have different native costs')


@torch.no_grad()
def measure_protocol(client, protocol, write_root):
    assert not torch.is_grad_enabled()
    if native_replay_method(client.deployment) is None:
        raise ValueError('registered native replay capability required')
    engine = client.deployment['deployment_manifest_sha256']
    if engine != ENGINE_SHA256:
        raise ValueError('live replay engine differs from registration')
    for index, root in enumerate(protocol['roots'], 1):
        cache, observations, costs_by_plan = _ReplayCache(engine), [], {}
        for case in root['cases']:
            observation = {'arm': case['arm'], 'slot': case['slot'],
                           'candidate_sha256': case['candidate_sha256']}
            candidate = case['candidate']
            if candidate is None:
                observation.update(status='unavailable', reason='missing_original_slot')
            else:
                rows, refused, reasons = _native_rows(client, (_item(root, candidate),), allow_frozen=False,
                                                     cache=cache, record_cache=True)
                if refused:
                    if refused != 1 or rows:
                        raise ValueError('ambiguous native refusal')
                    observation.update(status='refused', reasons=dict(reasons))
                else:
                    if len(rows) != 1:
                        raise ValueError('native audit returned incomplete evidence')
                    _validate_costs(root, rows[0], costs_by_plan)
                    if case['arm'] == 'full_truth' and (rows[0]['plan_digests']['candidate'] != rows[0]['plan_digests']['truth']
                            or rows[0]['true_costs']['candidate'] != rows[0]['true_costs']['truth']):
                        raise ValueError('full-truth candidate differs from its native reference')
                    if not case['changed_keys'] and (rows[0]['plan_digests']['candidate'] != rows[0]['plan_digests']['baseline']
                            or rows[0]['true_costs']['candidate'] != rows[0]['true_costs']['baseline']):
                        raise ValueError('unchanged candidate differs from baseline')
                    observation.update(status='verified', measured=rows[0])
            observations.append(observation)
        measurements = [{'sql': key[0], 'estimate_sha256': key[1], 'truth_sha256': key[2], 'event': event}
                        for key, event in sorted(cache.measurements.items())]
        write_root(index, {'uid': root['uid'], 'fold': root['fold'], 'observations': observations,
                           'deployment': dict(client.deployment), 'measurements': measurements})


def run(directory, fingerprint):
    directory = Path(directory).resolve()
    registration = load_registration(directory, fingerprint)
    if any(directory.glob('root-*.json')) or (directory / 'results.json').exists():
        raise ValueError('measurement directory already contains results')
    roots = []

    def write_root(index, evidence):
        name = f'root-{index:04d}.json'
        evidence['registration_sha256'] = fingerprint
        digest_value = _write(directory / name, evidence)
        with os.fdopen(os.open(directory / (name + '.sha256'), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as pin:
            pin.write(digest_value + '\n')
        roots.append({'file': name, 'sha256': digest_value})
        print(json.dumps({'roots_completed': index, 'roots_expected': ROOT_COUNT,
                          'case_statuses': dict(Counter(row['status'] for row in evidence['observations']))}), flush=True)

    with torch.no_grad():
        assert not torch.is_grad_enabled()
        with export._tpcds({'runtime': registration['bindings']['runtime']}) as client:
            measure_protocol(client, registration['protocol'], write_root)
    if len(roots) != ROOT_COUNT:
        raise ValueError('root denominator changed during measurement')
    return _write(directory / 'results.json', {'registration_sha256': fingerprint, 'roots': roots})


def _verified_row(root, case, observation, events, method, costs_by_plan):
    _, row, cards = _prepare(_item(root, case['candidate']))
    plans = {arm: events[root['sql'], digest(cards[arm]), digest(cards['truth'])]
             for arm in ('baseline', 'candidate', 'truth')}
    identities, costs = _audit_row(row, {'subqueries': list(root['truth']), 'cards': cards, 'plans': plans}, method=method)
    measured = observation['measured']
    if measured['plan_digests'] != identities or measured['true_costs'] != costs:
        raise ValueError('summary observation differs from complete replay events')
    _validate_costs(root, measured, costs_by_plan)
    return {'status': 'verified', 'cost_ratio': costs['candidate'] / costs['baseline'],
            'baseline_p_error': costs['baseline'] / costs['truth'],
            'candidate_p_error': costs['candidate'] / costs['truth'],
            'plan_changed': identities['baseline'] != identities['candidate'],
            'improvement_gt_5pct': costs['candidate'] < .95 * costs['baseline'],
            'regression_gt_5pct': costs['candidate'] > 1.05 * costs['baseline']}


def _quantiles(values):
    return None if not values else {'n': len(values),
        **{f'p{q}': float(v) for q, v in zip((0, 50, 90, 95, 99, 100),
                                             np.percentile(values, (0, 50, 90, 95, 99, 100)), strict=True)}}


def _arm_summary(rows):
    statuses = Counter(row['status'] for row in rows)
    verified = [row for row in rows if row['status'] == 'verified']
    metrics = {'n': len(verified), 'cost_ratio': _quantiles([row['cost_ratio'] for row in verified]),
               'baseline_p_error': _quantiles([row['baseline_p_error'] for row in verified]),
               'candidate_p_error': _quantiles([row['candidate_p_error'] for row in verified]),
               'candidate_p_error_below_1': sum(row['candidate_p_error'] < 1 for row in verified),
               'baseline_p_error_below_1': sum(row['baseline_p_error'] < 1 for row in verified),
               'plan_changes': sum(row['plan_changed'] for row in verified),
               'improvements_gt_5pct': sum(row['improvement_gt_5pct'] for row in verified),
               'regressions_gt_5pct': sum(row['regression_gt_5pct'] for row in verified)}
    complete = bool(rows) and len(verified) == len(rows)
    return {'coverage': {'expected': len(rows), 'verified': len(verified), 'refused': statuses['refused'],
                         'attempted': len(verified) + statuses['refused'], 'invalid': 0,
                         'unavailable': statuses['unavailable']}, 'full_coverage': complete,
            'joint_no_eligible_keys': sum(row['no_eligible_keys'] for row in rows),
            'joint_eligible_roots': sum(row['arm'] == 'joint_high_error' and not row['no_eligible_keys'] for row in rows),
            'changed_native_key_count': _quantiles([row['changed_key_count'] for row in rows]),
            'verified_only': metrics, 'all_registered': metrics if complete else None}


def summarize_records(protocol, records):
    """Reconstruct verified results from full cached events, retaining every slot."""
    rows = []
    for index, root in enumerate(protocol['roots'], 1):
        evidence = records.get(index)
        observations, events, method = {}, {}, None
        if evidence is not None:
            if evidence['uid'] != root['uid'] or evidence['fold'] != root['fold']:
                raise ValueError('root evidence identity differs')
            method = native_replay_method(evidence['deployment'])
            if method is None or evidence['deployment'].get('deployment_manifest_sha256') != ENGINE_SHA256:
                raise ValueError('root evidence replay deployment differs')
            for entry in evidence['measurements']:
                key = entry['sql'], entry['estimate_sha256'], entry['truth_sha256']
                if key in events:
                    raise ValueError('duplicate cached replay event')
                events[key] = entry['event']
            for observation in evidence['observations']:
                key = observation['arm'], observation['slot']
                if key in observations:
                    raise ValueError('duplicate case evidence')
                observations[key] = observation
            if set(observations) != {(case['arm'], case['slot']) for case in root['cases']}:
                raise ValueError('root evidence does not cover original cases')
        costs_by_plan = {}
        for case in root['cases']:
            observation = observations.get((case['arm'], case['slot']))
            row = {'root_index': index, 'fold': root['fold'], 'table_count': root['table_count'], 'arm': case['arm'],
                   'no_eligible_keys': case['arm'] == 'joint_high_error' and not root['high_error_keys'],
                   'changed_key_count': len(case['changed_keys'])}
            if observation is None:
                row.update(status='unavailable')
            else:
                if observation['candidate_sha256'] != case['candidate_sha256']:
                    raise ValueError('case vector fingerprint differs')
                status = observation['status']
                if case['candidate'] is None and status != 'unavailable':
                    raise ValueError('missing original slot was measured')
                if status == 'verified':
                    row.update(_verified_row(root, case, observation, events, method, costs_by_plan))
                elif status in ('refused', 'unavailable'):
                    row.update(status=status)
                else:
                    raise ValueError('unknown case status')
            rows.append(row)
    def group(members):
        complete_roots = {row['root_index'] for row in members
                          if all(item['status'] == 'verified' for item in members if item['root_index'] == row['root_index'])}
        return {'roots_expected': len({row['root_index'] for row in members}),
                        'arms': {arm: _arm_summary([row for row in members if row['arm'] == arm]) for arm in ARMS},
                        'paired_complete_roots': {'n': len(complete_roots),
                            'arms': {arm: _arm_summary([row for row in members
                                     if row['arm'] == arm and row['root_index'] in complete_roots]) for arm in ARMS}}}
    result = {}
    for fold in (*FOLDS, 'overall'):
        members = [row for row in rows if fold == 'overall' or row['fold'] == fold]
        result[fold] = {**group(members), 'table_counts': {
            str(width): group([row for row in members if row['table_count'] == width])
            for width in sorted({row['table_count'] for row in members})}}
    return {'policy': POLICY, 'groups': result}


def summary(directory, fingerprint):
    directory = Path(directory).resolve()
    registration = load_registration(directory, fingerprint)
    records = {}
    for index in range(1, ROOT_COUNT + 1):
        path = directory / f'root-{index:04d}.json'
        if path.exists():
            expected = (directory / (path.name + '.sha256')).read_text().strip()
            _check(path, expected)
            record = _read_private(path)
            if record['registration_sha256'] != fingerprint:
                raise ValueError('root result belongs to another registration')
            records[index] = record
    complete = len(records) == ROOT_COUNT and (directory / 'results.json').exists()
    if complete:
        result = _read_private(directory / 'results.json')
        expected_files = [{'file': f'root-{index:04d}.json', 'sha256': _hash(directory / f'root-{index:04d}.json')}
                          for index in range(1, ROOT_COUNT + 1)]
        if result != {'registration_sha256': fingerprint, 'roots': expected_files}:
            raise ValueError('completed root index differs')
    public = {'registration_sha256': fingerprint, 'measurement_complete': complete,
              **summarize_records(registration['protocol'], records)}
    if not complete:
        return public
    path = directory / 'summary.json'
    if path.exists():
        if path.read_bytes() != _bytes(public):
            raise ValueError('existing aggregate summary differs')
        return public
    _write(path, public)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('register', 'run', 'summary'))
    parser.add_argument('--directory', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--registration-sha256')
    args = parser.parse_args()
    if args.command != 'register' and not args.registration_sha256:
        parser.error('supply the locked registration SHA-256')
    if args.command == 'register':
        print(json.dumps({'registration_sha256': register(args.directory)}))
    elif args.command == 'run':
        print(json.dumps({'results_sha256': run(args.directory, args.registration_sha256)}))
    else:
        public = summary(args.directory, args.registration_sha256)
        print(json.dumps({'registration_sha256': public['registration_sha256'],
                          'coverage': {arm: public['groups']['overall']['arms'][arm]['coverage'] for arm in ARMS}}))


if __name__ == '__main__':
    main()
