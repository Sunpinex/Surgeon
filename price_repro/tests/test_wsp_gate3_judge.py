from contextlib import contextmanager
import json

import numpy as np
import pytest

from cardest_doctor.framework.pg_audit import AuditError, PATCH_PINS, digest
from price.data import Example
from price.sql import parse_sql
from wsp_card.core.subquery_data import render_count_sql
from wsp_card.runs.gate1_data import Gate1DataError, _Evidence, _Root, _audit
from wsp_card.runs.gate3_judge import FinalJudge, _standalone_sources


ROOT = 'SELECT COUNT(*) FROM alpha, beta WHERE alpha.id = beta.id'
ROOT_KEY = 'SELECT 1 FROM alpha, beta WHERE alpha.id = beta.id'
LEAF = 'SELECT COUNT(*) FROM alpha'
LEAF_KEY = 'SELECT 1 FROM alpha'


class Pilot:
    deployment = {**PATCH_PINS, 'preserve_hash_mem': True}

    def __init__(self, refuse=False):
        self.refuse = refuse

    def discover(self, sql):
        assert sql == ROOT
        return [ROOT_KEY, LEAF_KEY]

    def measure(self, sql, estimates, truth):
        assert sql == ROOT
        assert estimates[LEAF_KEY] == 3
        if self.refuse:
            raise AuditError('all fixed-plan attempts changed the selected physical plan')
        exact = estimates[ROOT_KEY] == truth[ROOT_KEY]
        node, cost = ('Seq Scan', 10.0) if exact else ('Index Scan', 12.0)
        selected = {'Plan': {'Node Type': node, 'Total Cost': 50.0}}
        recost = {'Plan': {'Node Type': node, 'Total Cost': cost}}
        return {'selected': selected, 'repeat': selected, 'recost': recost, 'true_cost': cost,
                'selection_card_hash': digest(estimates), 'recost_card_hash': digest(truth)}


def _fixture(*, refused=None, child=True, native_calls=None, deployments=None):
    calls = []

    @contextmanager
    def open_client(database):
        calls.append(database)
        client = Pilot(database == refused)
        if deployments is not None:
            client.deployment = {**client.deployment, 'test_snapshot': deployments.get(database, 'first')}
        if native_calls is None:
            yield client
            return

        class TracedClient:
            deployment = client.deployment

            def discover(self, sql):
                native_calls.append((database, 'discovery'))
                return client.discover(sql)

            def measure(self, sql, estimates, truth):
                native_calls.append((database, 'measurement', estimates[ROOT_KEY]))
                return client.measure(sql, estimates, truth)

        yield TracedClient()

    role = 'frozen_test'
    rows, examples, groups = {}, {}, {}
    for database in ('baseball', 'hockey', 'imdb'):
        root_id, leaf_id = f'{database}-private-root', f'{database}-private-leaf'
        rows[root_id] = _Evidence(root_id, database, ROOT, parse_sql(ROOT), 7, 8., 8., 100, 4)
        rows[leaf_id] = _Evidence(leaf_id, database, LEAF, parse_sql(LEAF), 3, 99., 3., 100, 3)
        examples[root_id] = Example(([], [], [], []), 7)
        split = role if database == 'baseball' else 'golden'
        native = {ROOT_KEY: root_id, LEAF_KEY: leaf_id}
        groups[database, 'root'] = (_audit(split, root_id, 'root', ROOT, ROOT_KEY, native, rows, allow_frozen=True),)
        if database == 'baseball':
            groups[database, 'subquery'] = (_audit(split, root_id, 'subquery', ROOT, ROOT_KEY, native, rows,
                                                   allow_frozen=True),) if child else ()
    logical = ('baseball-private-leaf', 'baseball-private-root', 'baseball-private-root')
    return FinalJudge('0' * 64, role, open_client, groups, rows, examples, logical, None, (), 40), calls


def test_final_judge_keeps_private_rows_local_and_pools_native_golden():
    judge, calls = _fixture()

    def candidate(batch):
        assert all(example.cardinality is None for example in batch)
        return np.full(len(batch), 4.0)

    result = judge.evaluate(candidate, batch_size=2, patch_bytes=300)
    assert result['status'] == 'verified' and calls == ['baseball', 'hockey', 'imdb']
    assert result['root']['p_error']['baseline']['p99'] == 1.2
    assert result['root']['p_error']['candidate']['p99'] == 1.0
    logical = result['logical_subquery']
    assert logical['q_error']['candidate']['n'] == 3
    assert logical['distinct_q_error']['candidate']['n'] == logical['multitable_q_error']['candidate']['n'] == 2
    assert result['golden']['p_error']['candidate']['n'] == 2
    assert result['golden']['safety']['passed'] is True
    assert 'private-root' not in json.dumps(result) and ROOT not in json.dumps(result)


def test_missing_child_and_refused_golden_have_explicit_incomplete_plan_coverage():
    judge, _ = _fixture(refused='imdb', child=False)
    result = judge.evaluate()
    assert result['status'] == 'incomplete' and result['root']['p_error']['candidate']['n'] == 1
    assert result['standalone_subquery']['p_error'] is None
    assert result['standalone_subquery']['native_coverage'] == {'expected': 1, 'selected': 0, 'verified': 0,
                                                               'replay_refusals': 0}
    assert result['golden']['p_error'] is None and result['golden']['safety']['plan_regression_rate'] is None
    assert result['golden']['native_coverage']['replay_refusals'] == 1


def test_candidate_bounds_are_checked_before_any_live_explain():
    judge, calls = _fixture()
    with pytest.raises(Gate1DataError, match='whole-table bound'):
        judge.evaluate(lambda batch: np.full(len(batch), 101.0))
    assert not calls


def test_baseline_replays_are_reused_on_attested_routes_but_candidates_are_measured_live():
    native_calls = []
    judge, route_calls = _fixture(native_calls=native_calls)
    original = judge.evaluate()
    databases = ['baseball', 'hockey', 'imdb']
    assert native_calls == [operation for database in databases for operation in (
        (database, 'discovery'), (database, 'measurement', 8.), (database, 'measurement', 4),
    )]

    native_calls.clear()
    first = judge.evaluate(lambda batch: np.full(len(batch), 6.0))
    second = judge.evaluate(lambda batch: np.full(len(batch), 6.0))
    assert route_calls == databases * 3
    one_arm = [('baseball', 'measurement', 6.), ('baseball', 'measurement', 6.),
               ('hockey', 'measurement', 6.), ('imdb', 'measurement', 6.)]
    assert native_calls == one_arm * 2
    assert first == second and first['root']['p_error']['baseline'] == original['root']['p_error']['baseline']


def test_changed_deployment_and_refused_replays_are_not_reused():
    native_calls, deployments = [], {}
    judge, _ = _fixture(refused='imdb', native_calls=native_calls, deployments=deployments)
    judge.evaluate()
    native_calls.clear()
    deployments['hockey'] = 'different'
    result = judge.evaluate(lambda batch: np.full(len(batch), 6.0))
    assert result['status'] == 'incomplete'
    assert ('baseball', 'discovery') not in native_calls
    assert ('hockey', 'discovery') in native_calls and ('hockey', 'measurement', 8.) in native_calls
    assert ('imdb', 'discovery') in native_calls and ('imdb', 'measurement', 8.) in native_calls


def test_standalone_uses_only_native_keys_with_exact_signed_inputs():
    parent = ROOT + ' AND alpha.id = 1'
    parent = parent.replace('alpha, beta', 'alpha, beta, gamma') + ' AND beta.id = gamma.id'
    signed_leaf = render_count_sql(parse_sql(LEAF))
    unsigned_leaf = 'SELECT 1 FROM beta'
    leaves = {'signed-leaf': signed_leaf, 'root-child': ROOT, 'parent': parent}
    evidence = {sid: _Evidence(sid, 'baseball', sql, parse_sql(sql), 3, 4., 4., 10, 5)
                for sid, sql in leaves.items()}
    parents = (_Root('baseball', 'root-a', 'parent', '', {}, ('signed-leaf', 'root-child', 'parent')), )

    class Discovery:
        def __init__(self):
            self.keys = [ROOT_KEY, LEAF_KEY, unsigned_leaf]

        def discover(self, sql):
            assert sql == ROOT
            return self.keys

    discovery = Discovery()

    @contextmanager
    def open_client(database):
        assert database == 'baseball'
        yield discovery

    assert not _standalone_sources(open_client, parents, evidence, None)
    discovery.keys.remove(unsigned_leaf)
    source, = _standalone_sources(open_client, parents, evidence, None)
    assert source.item.root_key == ROOT_KEY and source.item.uid == 'root-a'
    assert source.statement_by_native_key == {ROOT_KEY: 'root-child', LEAF_KEY: 'signed-leaf'}


def test_replay_refusal_reasons_are_aggregated_and_row_blind():
    from wsp_card.runs.gate3_judge import _safe_refusal_reason

    err_gather = AuditError('all fixed-plan attempts changed the selected physical plan')
    err_gather.private_detail = {
        'differences': [
            ['root.0.Node Type', ['Gather', 'Seq Scan']],
            ['root.0.Workers Planned', 'different'],
            ['root.0.Filter', 'alpha.secret_col = 42'],
        ],
        'hint': '/*+ SeqScan(alpha) */',
    }
    reason = _safe_refusal_reason(err_gather)
    assert reason == 'Node Type: Gather -> Seq Scan; Workers Planned: different'
    assert 'alpha' not in reason and 'secret_col' not in reason

    err_dirty = AuditError('all fixed-plan attempts changed the selected physical plan')
    err_dirty.private_detail = {
        'differences': [
            ['root.0.Node Type', ['SELECT * FROM secret', 'Hash Join']],
            ['root.0.Relation Name', 'baseball_secret_table'],
        ],
    }
    dirty_reason = _safe_refusal_reason(err_dirty)
    assert 'SELECT' not in dirty_reason and 'secret' not in dirty_reason and 'baseball' not in dirty_reason
    assert dirty_reason == 'Node Type: other -> Hash Join; Relation Name: different'

    # End-to-end FinalJudge emits replay_refusal_reasons only when refusals > 0 and keeps zero leaks.
    judge_ok, _ = _fixture()
    res_ok = judge_ok.evaluate()
    assert 'replay_refusal_reasons' not in res_ok['golden']

    judge_ref, _ = _fixture(refused='imdb')
    res_ref = judge_ref.evaluate()
    assert res_ref['golden']['replay_refusal_reasons'] == {'unspecified_plan_mismatch': 1}
    assert 'private-root' not in json.dumps(res_ref) and ROOT not in json.dumps(res_ref)

