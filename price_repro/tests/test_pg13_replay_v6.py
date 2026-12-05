from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
from unittest.mock import Mock, call

import pytest

from cardest_doctor.framework.pg_audit import AuditError, _physical
from cardest_doctor.framework.parallel_finalize_replay import (
    FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_SETTING, FINALIZE_REPLAY_WITNESS, finalize_workers,
)
from cardest_doctor.framework.pilot_client import PilotClient, _physical_diffs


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


def test_native_seqscan_hint_loses_inner_unique_proof_and_remains_rejected(tmp_path):
    """Witness the current native limitation without accepting a different plan.

    This fixture isolates the uniqueness discrepancy found after Finalize replay
    restored the development plans. No research cluster or saved plan is read.
    The explicit bad SeqScan candidate must be rejected. Successful alternative
    replay candidates are checked separately.
    """
    directory = os.environ.get('CARDEST_PG13_REPLAY_BIN')
    if not directory:
        pytest.skip('requires the PostgreSQL 13.1 replay build and pg_hint_plan')
    binary = Path(directory).resolve()
    assert subprocess.check_output([binary/'postgres', '--version'], text=True).strip() == 'postgres (PostgreSQL) 13.1'
    data = tmp_path/'data'
    subprocess.run([binary/'initdb', '--no-locale', '-A', 'trust', '-D', data],
                   check=True, capture_output=True)
    sql = 'SELECT COUNT(*) FROM f ff JOIN d dd ON ff.k=dd.k'
    explain = 'EXPLAIN(VERBOSE,FORMAT JSON) ' + sql + ';'
    commands = [
        "LOAD 'pg_hint_plan';",
        'CREATE TABLE f(k int, v int);',
        'CREATE TABLE d(k int PRIMARY KEY, v int);',
        'INSERT INTO f SELECT i%100,i FROM generate_series(1,10000) i;',
        'INSERT INTO d SELECT i,i FROM generate_series(0,99) i;',
        'ANALYZE f;', 'ANALYZE d;',
        'SET max_parallel_workers_per_gather=0;',
        'SET enable_nestloop=off;', 'SET enable_mergejoin=off;',
        explain,
        '/*+ HashJoin(ff dd) Leading((ff dd)) */ ' + explain,
        '/*+ SeqScan(ff) */ ' + explain,
        '/*+ SeqScan(dd) */ ' + explain,
    ]
    run = subprocess.run([binary/'postgres', '--single', '-D', data, 'postgres'],
                         input='\n'.join(commands)+'\n', check=True, capture_output=True, text=True)
    # A standalone backend can report a SQL error while still exiting with zero.
    assert 'ERROR:' not in run.stderr, run.stderr
    decoder = json.JSONDecoder()
    plans = [decoder.raw_decode(run.stdout[match.start():])[0][0]['Plan']
             for match in re.finditer(r'\[\s*\{\s*"Plan"', run.stdout)]
    assert len(plans) == 4
    natural, leading, outer_scan, inner_scan = plans
    target, observed = _physical(natural), _physical(inner_scan)
    assert natural['Plans'][0]['Node Type'] == inner_scan['Plans'][0]['Node Type'] == 'Hash Join'
    assert natural['Plans'][0]['Inner Unique'] is True
    assert inner_scan['Plans'][0]['Inner Unique'] is False
    assert _physical(leading) == _physical(outer_scan) == target
    assert target != observed
    assert _physical_diffs(target, observed) == [['root.0.Inner Unique', [True, False]]]
    assert inner_scan['Total Cost'] > natural['Total Cost']

    # Feed the actual native mismatch to the client comparator. This tests its
    # rejection contract, rather than claiming every native hint fails here.
    selected, replay = {'Plan': natural}, {'Plan': inner_scan}
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {}
    estimates, truth = {'fixture': 100}, {'fixture': 200}
    client.explain = Mock(side_effect=lambda _sql, cards, hint='': selected if cards == estimates else replay)
    with pytest.raises(AuditError, match='changed the selected physical plan') as refused:
        client.measure(sql, estimates, truth)
    detail = refused.value.private_detail
    assert detail['target'] == selected and detail['closest'] == replay
    assert detail['differences'] == [['root.0.Inner Unique', [True, False]]]
    assert _physical(detail['target']['Plan']) != _physical(detail['closest']['Plan'])
    client.cursor.execute.assert_not_called()
