from copy import deepcopy
from unittest.mock import Mock, call

import pytest

from cardest_doctor.framework import pg_audit as audit
from cardest_doctor.framework.parallel_outer_gather_replay import (
    OUTER_GATHER_REPLAY_PIN, OUTER_GATHER_REPLAY_SETTING, OUTER_GATHER_REPLAY_WITNESS,
    outer_gather_replay_selector,
)
from cardest_doctor.framework.pilot_client import PilotClient


def _plan():
    seq = {"Node Type": "Seq Scan", "Alias": "outer_t", "Parallel Aware": True}
    gather = {"Node Type": "Gather", "Parent Relationship": "Outer", "Workers Planned": 2,
              "Single Copy": False, "Plans": [seq]}
    index = {"Node Type": "Index Scan", "Alias": "inner_t", "Index Name": "i",
             "Parent Relationship": "Inner", "Parallel Aware": False}
    join = {"Node Type": "Nested Loop", "Join Type": "Inner", "Parallel Aware": False,
            "Plans": [gather, index]}
    return {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Simple", "Plans": [join]}


def _deep_plan(depth):
    """Add arbitrary serial outer Hash Join ancestors above the old target."""
    plan = _plan()
    subtree = plan['Plans'][0]
    subtree['Inner Unique'] = True
    for index in range(depth):
        subtree['Parent Relationship'] = 'Outer'
        scan = {'Node Type': 'Seq Scan', 'Alias': f'hash_inner_{index}',
                'Parent Relationship': 'Outer', 'Parallel Aware': False}
        inner = {'Node Type': 'Hash', 'Parent Relationship': 'Inner',
                 'Parallel Aware': False, 'Plans': [scan]}
        subtree = {'Node Type': 'Hash Join', 'Join Type': 'Inner', 'Parallel Aware': False,
                   'Hash Cond': f'(outer_t.k = hash_inner_{index}.k)', 'Plans': [subtree, inner]}
    plan['Plans'] = [subtree]
    return plan


def _nested(plan):
    node = plan['Plans'][0]
    while node['Node Type'] == 'Hash Join':
        node = node['Plans'][0]
    assert node['Node Type'] == 'Nested Loop'
    return node


def _client():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {OUTER_GATHER_REPLAY_PIN: 'synthetic-native-pin'}
    return client


def _audit_evidence(event):
    cards = {'root_key': 'q', 'baseline': {'q': 20.}, 'candidate': {'q': 20.}, 'truth': {'q': 25}}
    plans = {source: deepcopy(event) for source in ('baseline', 'candidate', 'truth')}
    plans['truth']['selection_card_hash'] = audit.digest(cards['truth'])
    for phase in ('selected', 'repeat'):
        plans['truth'][phase]['Plan']['Total Cost'] = event['true_cost']
    return {'baseline': 20., 'candidate': 20., 'truth': 25}, {
        'subqueries': ['q'], 'cards': cards, 'plans': plans}


def test_outer_gather_selector_requires_one_witnessed_parallel_sequential_scan():
    plan = _plan()
    assert outer_gather_replay_selector(plan) == "outer_t:2"
    join = plan["Plans"][0]
    join["Plans"][1]["Parallel Aware"] = True
    assert outer_gather_replay_selector(plan) is None
    join["Plans"][1]["Parallel Aware"] = False
    join["Plans"][0]["Single Copy"] = True
    assert outer_gather_replay_selector(plan) is None
    join["Plans"][0]["Single Copy"] = False
    join["Plans"][0]["Plans"][0]["Node Type"] = "Index Scan"
    assert outer_gather_replay_selector(plan) is None


def test_outer_gather_is_recosted_in_savepoint_and_keeps_physical_tree():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {OUTER_GATHER_REPLAY_PIN: "test"}
    selected = {"Plan": dict(_plan(), **{"Total Cost": 12.0})}
    recost = {"Plan": dict(_plan(), **{"Total Cost": 18.0})}
    natural = deepcopy(recost)
    natural["Plan"]["Plans"][0]["Plans"][0] = {"Node Type": "Seq Scan", "Alias": "outer_t"}
    client.explain = Mock(side_effect=[selected, selected, natural, recost])

    result = client.measure("SELECT count(*) FROM outer_t JOIN inner_t ON outer_t.k=inner_t.k",
                            {"q": 20.0}, {"q": 25})

    assert result[OUTER_GATHER_REPLAY_WITNESS] == "outer_t:2"
    assert result["true_cost"] == 18.0
    assert client.cursor.execute.call_args_list == [
        call("SAVEPOINT cardest_v4_replay"),
        call("SELECT set_config(%s, %s, true)", (OUTER_GATHER_REPLAY_SETTING, "outer_t:2")),
        call("ROLLBACK TO SAVEPOINT cardest_v4_replay"),
        call("RELEASE SAVEPOINT cardest_v4_replay"),
    ]


@pytest.mark.parametrize('depth', [0, 1, 3, 5])
def test_selector_accepts_any_registered_serial_outer_depth_without_mutation(depth):
    plan = _deep_plan(depth)
    original = deepcopy(plan)
    assert outer_gather_replay_selector(plan) == 'outer_t:2'
    assert plan == original


@pytest.mark.parametrize('depth', [0, 3])
@pytest.mark.parametrize('explicit_root,explicit_scan', [(False, False), (True, False), (False, True), (True, True)])
def test_optional_single_child_outer_relationship_preserves_old_and_native_layouts(depth, explicit_root, explicit_scan):
    plan = _deep_plan(depth)
    if explicit_root:
        plan['Plans'][0]['Parent Relationship'] = 'Outer'
    if explicit_scan:
        _nested(plan)['Plans'][0]['Plans'][0]['Parent Relationship'] = 'Outer'
    assert outer_gather_replay_selector(plan) == 'outer_t:2'


@pytest.mark.parametrize('depth', [0, 1, 3, 5])
@pytest.mark.parametrize('workers', [1, 2, 1024])
def test_original_worker_count_is_preserved_at_each_outer_depth(depth, workers):
    plan = _deep_plan(depth)
    _nested(plan)['Plans'][0]['Workers Planned'] = workers
    original = deepcopy(plan)
    assert outer_gather_replay_selector(plan) == f'outer_t:{workers}'
    assert plan == original


@pytest.mark.parametrize('workers', [0, -1, 1025, True, False, 1., 2., '2', None])
def test_selector_rejects_invalid_worker_types_or_out_of_range_values(workers):
    plan = _deep_plan(3)
    _nested(plan)['Plans'][0]['Workers Planned'] = workers
    before = deepcopy(plan)
    assert outer_gather_replay_selector(plan) is None
    assert plan == before


@pytest.mark.parametrize('alias', ['', 'has space', 'bad:alias', 'bad,alias', '1bad', 'x' * 64, None, 7])
def test_selector_alias_must_remain_one_valid_postgresql_identifier(alias):
    plan = _deep_plan(3)
    _nested(plan)['Plans'][0]['Plans'][0]['Alias'] = alias
    assert outer_gather_replay_selector(plan) is None


@pytest.mark.parametrize('alias', ['_relation', 'a$b', 'x' * 63])
def test_selector_accepts_valid_identifier_boundaries(alias):
    plan = _deep_plan(5)
    _nested(plan)['Plans'][0]['Plans'][0]['Alias'] = alias
    assert outer_gather_replay_selector(plan) == alias + ':2'


@pytest.mark.parametrize('defect', [
    'root_type', 'root_strategy', 'root_partial_mode', 'root_children', 'root_parallel',
    'root_child_relationship', 'ancestor_type', 'ancestor_join_type', 'ancestor_parallel',
    'ancestor_arity', 'ancestor_outer_relationship', 'ancestor_inner_relationship', 'ancestor_inner_path',
    'ancestor_outer_relationship_missing', 'ancestor_inner_relationship_missing',
    'nested_join_type', 'nested_parallel', 'nested_arity', 'nested_outer_relationship',
    'nested_inner_relationship', 'nested_inner_path', 'gather_merge', 'gather_single_copy',
    'gather_children', 'scan_type', 'scan_serial', 'scan_children', 'scan_wrapper',
    'scan_child_relationship', 'second_gather', 'second_gather_merge', 'other_parallel_node',
    'duplicate_target_alias', 'duplicate_other_alias',
])
def test_selector_rejects_structures_outside_the_exact_outer_gather_contract(defect):
    plan = _deep_plan(3)
    ancestor, nested = plan['Plans'][0], _nested(plan)
    gather, inner = nested['Plans']
    scan = gather['Plans'][0]
    if defect == 'root_type':
        plan['Node Type'] = 'Group'
    elif defect == 'root_strategy':
        plan['Strategy'] = 'Hashed'
    elif defect == 'root_partial_mode':
        plan['Partial Mode'] = 'Finalize'
    elif defect == 'root_children':
        plan['Plans'].append({'Node Type': 'Seq Scan', 'Alias': 'extra'})
    elif defect == 'root_parallel':
        plan['Parallel Aware'] = True
    elif defect == 'root_child_relationship':
        ancestor['Parent Relationship'] = 'Inner'
    elif defect == 'ancestor_type':
        ancestor['Node Type'] = 'Merge Join'
    elif defect == 'ancestor_join_type':
        ancestor['Join Type'] = 'Left'
    elif defect == 'ancestor_parallel':
        ancestor['Parallel Aware'] = True
    elif defect == 'ancestor_arity':
        ancestor['Plans'].append({'Node Type': 'Seq Scan', 'Alias': 'extra'})
    elif defect == 'ancestor_outer_relationship':
        ancestor['Plans'][0]['Parent Relationship'] = 'Inner'
    elif defect == 'ancestor_inner_relationship':
        ancestor['Plans'][1]['Parent Relationship'] = 'Outer'
    elif defect == 'ancestor_outer_relationship_missing':
        ancestor['Plans'][0].pop('Parent Relationship')
    elif defect == 'ancestor_inner_relationship_missing':
        ancestor['Plans'][1].pop('Parent Relationship')
    elif defect == 'ancestor_inner_path':
        ancestor['Plans'].reverse()
        ancestor['Plans'][0]['Parent Relationship'] = 'Outer'
        ancestor['Plans'][1]['Parent Relationship'] = 'Inner'
    elif defect == 'nested_join_type':
        nested['Join Type'] = 'Left'
    elif defect == 'nested_parallel':
        nested['Parallel Aware'] = True
    elif defect == 'nested_arity':
        nested['Plans'].pop()
    elif defect == 'nested_outer_relationship':
        gather['Parent Relationship'] = 'Inner'
    elif defect == 'nested_inner_relationship':
        inner['Parent Relationship'] = 'Outer'
    elif defect == 'nested_inner_path':
        nested['Plans'].reverse()
        inner['Parent Relationship'] = 'Outer'
        gather['Parent Relationship'] = 'Inner'
    elif defect == 'gather_merge':
        gather['Node Type'] = 'Gather Merge'
    elif defect == 'gather_single_copy':
        gather['Single Copy'] = True
    elif defect == 'gather_children':
        gather['Plans'].append({'Node Type': 'Seq Scan', 'Alias': 'extra'})
    elif defect == 'scan_type':
        scan['Node Type'] = 'Index Scan'
    elif defect == 'scan_serial':
        scan['Parallel Aware'] = False
    elif defect == 'scan_children':
        scan['Plans'] = [{'Node Type': 'Seq Scan', 'Alias': 'extra'}]
    elif defect == 'scan_wrapper':
        gather['Plans'] = [{'Node Type': 'Result', 'Plans': [scan]}]
    elif defect == 'scan_child_relationship':
        scan['Parent Relationship'] = 'Inner'
    elif defect in ('second_gather', 'second_gather_merge'):
        ancestor['Plans'][1]['Node Type'] = 'Gather' if defect == 'second_gather' else 'Gather Merge'
    elif defect == 'other_parallel_node':
        ancestor['Plans'][1]['Plans'][0]['Parallel Aware'] = True
    elif defect == 'duplicate_target_alias':
        inner['Alias'] = scan['Alias']
    else:
        ancestor['Plans'][1]['Plans'][0]['Alias'] = inner['Alias']
    before = deepcopy(plan)
    assert outer_gather_replay_selector(plan) is None
    assert plan == before


@pytest.mark.parametrize('depth', [0, 1, 3, 5])
def test_deep_witness_restores_same_plan_with_one_scoped_guc_and_passes_audit(depth):
    client = _client()
    selected = {'Plan': dict(_deep_plan(depth), **{'Total Cost': 12.})}
    recost = deepcopy(selected)
    recost['Plan']['Total Cost'] = 18.
    natural = {'Plan': {'Node Type': 'Seq Scan', 'Alias': 'outer_t', 'Total Cost': 15.}}
    client.explain = Mock(side_effect=[selected, deepcopy(selected), natural, recost])
    result = client.measure('SELECT count(*) FROM synthetic_fixture', {'q': 20.}, {'q': 25})
    assert result[OUTER_GATHER_REPLAY_WITNESS] == 'outer_t:2'
    assert audit._physical(result['selected']['Plan']) == audit._physical(result['recost']['Plan'])
    assert client.cursor.execute.call_args_list == [
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (OUTER_GATHER_REPLAY_SETTING, 'outer_t:2')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
    ]
    assert all('max_parallel_workers' not in str(entry) and 'Parallel(' not in str(entry)
               for entry in client.explain.call_args_list)
    scalar, evidence = _audit_evidence(result)
    identities, costs = audit._audit_row(scalar, evidence, method=audit.METHOD_V7)
    assert len(set(identities.values())) == 1
    assert costs == {'baseline': 18., 'candidate': 18., 'truth': 18.}


@pytest.mark.parametrize('depth', [1, 3, 5])
def test_deep_gather_attempt_still_rejects_inner_unique_mismatch(depth):
    client = _client()
    target = dict(_deep_plan(depth), **{'Total Cost': 12.})
    forced = deepcopy(target)
    _nested(forced)['Inner Unique'] = False
    forced['Total Cost'] = 18.
    natural = {'Node Type': 'Seq Scan', 'Alias': 'outer_t', 'Total Cost': 15.}
    state = {'selector': None, 'calls': 0}

    def execute(statement, parameters=None):
        if statement == 'SELECT set_config(%s, %s, true)':
            assert parameters[0] == OUTER_GATHER_REPLAY_SETTING
            state['selector'] = parameters[1]
        elif statement == 'ROLLBACK TO SAVEPOINT cardest_v4_replay':
            state['selector'] = None

    def explain(sql, cards, hint=''):
        state['calls'] += 1
        if state['calls'] <= 2:
            return {'Plan': deepcopy(target)}
        return {'Plan': deepcopy(forced if state['selector'] else natural)}

    client.cursor.execute.side_effect = execute
    client.explain = Mock(side_effect=explain)
    with pytest.raises(audit.AuditError, match='all fixed-plan attempts') as error:
        client.measure('SELECT count(*) FROM synthetic_fixture', {'q': 20.}, {'q': 25})
    path = 'root' + '.0' * (depth + 1) + '.Inner Unique'
    assert error.value.private_detail['differences'] == [[path, [True, False]]]
    assert error.value.private_detail['settings'] == [[OUTER_GATHER_REPLAY_SETTING, 'outer_t:2']]
    assert state['selector'] is None
    calls = client.cursor.execute.call_args_list
    assert len(calls) >= 4 and len(calls) % 4 == 0
    assert all(entry == expected for start in range(0, len(calls), 4) for entry, expected in zip(calls[start:start + 4], [
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (OUTER_GATHER_REPLAY_SETTING, 'outer_t:2')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
    ], strict=True))


@pytest.mark.parametrize('where', ['setting', 'explain'])
def test_gather_guc_and_savepoint_are_restored_on_errors(where):
    client = _client()
    plan = _deep_plan(5)
    if where == 'setting':
        def execute(statement, parameters=None):
            if statement == 'SELECT set_config(%s, %s, true)':
                raise RuntimeError('synthetic setting failure')
        client.cursor.execute.side_effect = execute
    client.explain = Mock(side_effect=RuntimeError('synthetic explain failure'))
    with pytest.raises(RuntimeError, match='synthetic'):
        client._try_outer_gather('SELECT count(*) FROM synthetic_fixture', {'q': 25}, '',
                                 audit._physical(plan), 'outer_t:2')
    assert client.cursor.execute.call_args_list == [
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (OUTER_GATHER_REPLAY_SETTING, 'outer_t:2')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
    ]


@pytest.mark.parametrize('tamper', ['physical', 'workers_physical', 'selector', 'parallel_hint', 'worker_hint',
                                   'worker_global_hint', 'worker_cap_witness'])
def test_deep_witness_does_not_authorize_physical_or_global_worker_changes(tamper):
    selected = {'Plan': dict(_deep_plan(3), **{'Total Cost': 18.})}
    event = {'selected': selected, 'repeat': deepcopy(selected), 'recost': deepcopy(selected),
             'true_cost': 18., 'selection_card_hash': audit.digest({'q': 20.}),
             'recost_card_hash': audit.digest({'q': 25}), 'fixing_hint': '',
             OUTER_GATHER_REPLAY_WITNESS: 'outer_t:2'}
    if tamper == 'physical':
        _nested(event['recost']['Plan'])['Inner Unique'] = False
    elif tamper == 'workers_physical':
        _nested(event['recost']['Plan'])['Plans'][0]['Workers Planned'] = 1
    elif tamper == 'selector':
        event[OUTER_GATHER_REPLAY_WITNESS] = 'outer_t:1'
    elif tamper == 'parallel_hint':
        event['fixing_hint'] = '/*+ Parallel(outer_t 1) */'
    elif tamper == 'worker_hint':
        event['fixing_hint'] = '/*+ Set(max_parallel_workers_per_gather 1) */'
    elif tamper == 'worker_global_hint':
        event['fixing_hint'] = '/*+ Set(max_parallel_workers 1) */'
    else:
        event[audit.FINALIZE_WORKER_CAP_WITNESS] = 1
    scalar, evidence = _audit_evidence(event)
    with pytest.raises(audit.AuditError):
        audit._audit_row(scalar, evidence, method=audit.METHOD_V7)
