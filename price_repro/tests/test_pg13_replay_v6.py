from copy import deepcopy
from unittest.mock import Mock, call

from cardest_doctor.framework.parallel_finalize_replay import (
    FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_SETTING, FINALIZE_REPLAY_WITNESS, finalize_workers,
)
from cardest_doctor.framework.pilot_client import PilotClient


def _parallel_plan():
    partial = {'Node Type': 'Aggregate', 'Strategy': 'Plain', 'Partial Mode': 'Partial',
               'Plans': [{'Node Type': 'Seq Scan', 'Alias': 't', 'Parallel Aware': True}]}
    gather = {'Node Type': 'Gather', 'Workers Planned': 2, 'Single Copy': False, 'Plans': [partial]}
    return {'Node Type': 'Aggregate', 'Strategy': 'Plain', 'Partial Mode': 'Finalize', 'Plans': [gather]}


def test_finalize_replay_requires_the_witnessed_direct_parallel_path():
    plan = _parallel_plan()
    assert finalize_workers(plan) == 2
    gone = deepcopy(plan)
    gone['Plans'][0].update({'Node Type': 'Gather Merge'})
    assert finalize_workers(gone) is None
    gone['Plans'][0].update({'Node Type': 'Gather', 'Single Copy': True})
    assert finalize_workers(gone) is None
    gone['Plans'][0].update({'Single Copy': False, 'Workers Planned': True})
    assert finalize_workers(gone) is None


def test_pilot_recosts_witnessed_finalize_tree_with_original_workers():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {FINALIZE_REPLAY_PIN: 'test'}
    target = _parallel_plan()
    serial = {'Node Type': 'Aggregate', 'Strategy': 'Plain', 'Partial Mode': 'Simple',
              'Plans': [{'Node Type': 'Seq Scan', 'Alias': 't'}]}
    selected = {'Plan': dict(target, **{'Total Cost': 12.0})}
    recost = {'Plan': dict(target, **{'Total Cost': 24.0})}
    client.explain = Mock(side_effect=[selected, selected, {'Plan': serial}, recost])
    event = client.measure('SELECT count(*) FROM t', {'q': 20}, {'q': 50})
    assert event[FINALIZE_REPLAY_WITNESS] == 2
    assert event['true_cost'] == 24.0
    assert client.cursor.execute.call_args_list == [
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (FINALIZE_REPLAY_SETTING, '2')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
    ]


def test_finalize_replay_restores_witnessed_merge_materialization_in_same_savepoint():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {FINALIZE_REPLAY_PIN: 'test'}
    target = _parallel_plan()
    partial = target['Plans'][0]['Plans'][0]
    outer = partial['Plans'][0]
    outer['Parent Relationship'] = 'Outer'
    inner = {'Node Type': 'Index Only Scan', 'Alias': 'y', 'Parent Relationship': 'Outer'}
    join = {'Node Type': 'Merge Join', 'Plans': [
        outer, {'Node Type': 'Materialize', 'Parent Relationship': 'Inner', 'Plans': [inner]},
    ]}
    partial['Plans'] = [join]

    missing = deepcopy(target)
    missing['Plans'][0]['Plans'][0]['Plans'][0]['Plans'][1] = dict(inner, **{'Parent Relationship': 'Inner'})
    recost = {'Plan': target}
    client.explain = Mock(side_effect=[{'Plan': missing}, recost])
    result, evidence = client._try_finalize('SELECT count(*) FROM t JOIN y ON t.k=y.k', {'q': 50}, '', target, 2)

    assert result == recost
    assert evidence == {FINALIZE_REPLAY_WITNESS: 2, 'merge_material_inner_replay': 'y'}
    assert client.cursor.execute.call_args_list == [
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (FINALIZE_REPLAY_SETTING, '2')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
        call('SAVEPOINT cardest_v4_replay'),
        call('SELECT set_config(%s, %s, true)', (FINALIZE_REPLAY_SETTING, '2')),
        call('SELECT set_config(%s, %s, true)', ('cardest_doctor.replay_merge_material_inner', 'y')),
        call('ROLLBACK TO SAVEPOINT cardest_v4_replay'),
        call('RELEASE SAVEPOINT cardest_v4_replay'),
    ]
