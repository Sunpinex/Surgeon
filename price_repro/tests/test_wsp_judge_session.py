from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from price.data import Example
from wsp_card.agent import judge_session
from wsp_card.core.pg_judge import AuditItem
from wsp_card.runs.gate1_data import JudgeData, _AuditSource


_PARENT = 'SELECT COUNT(*) FROM aa AS a, bb AS b WHERE a.id = b.id'
_ROOT_KEY = 'SELECT 1 FROM aa AS a, bb AS b WHERE a.id = b.id'
_SINGLE_KEY = 'SELECT 1 FROM aa AS a'
_PATCH = 1024


class _Adapter:
    def __init__(self):
        self.layer = torch.nn.Linear(1, 1, bias=False)
        self.calls = []
        self.outputs = {}

    def get_surgical_targets(self):
        return {'layer': self.layer}

    def get_patchable_bottlenecks(self):
        return ['s']

    def predict_cardinalities(self, batch, *, hook_fns=None):
        assert all(example.cardinality is None for example in batch)
        self.calls.append((len(batch), hook_fns is not None))
        values = np.array([self.outputs.get(example.pg_estimate, 100) for example in batch], dtype=np.float64)
        if hook_fns:
            values = hook_fns['s'](torch.from_numpy(values)).numpy()
        return values


def _source(role, kind, index, statement, singleton, baseline):
    old = {_ROOT_KEY: baseline, _SINGLE_KEY: 3}
    item = AuditItem(f'{role}-{index}', role, kind, _PARENT, _ROOT_KEY,
                     {_ROOT_KEY: 100, _SINGLE_KEY: 3}, old, old, {_ROOT_KEY: 105, _SINGLE_KEY: 4})
    return _AuditSource(item, {_ROOT_KEY: statement, _SINGLE_KEY: singleton})


def _fixture():
    sources = {
        ('val_judge', 'baseball'): tuple(
            _source('val_judge', kind, i, f'val-{kind}', 'val-single', 20)
            for kind in ('root', 'subquery') for i in range(600)),
        ('golden', 'hockey'): tuple(_source('golden', 'root', i, 'gold-hockey', 'hockey-single', 100)
                                    for i in range(500)),
        ('golden', 'imdb'): tuple(_source('golden', 'root', i, 'gold-imdb', 'imdb-single', 100)
                                  for i in range(200)),
    }
    features = ([], [], [[1, 1, 1, 1]], [])
    examples = {name: Example(features, i) for i, name in enumerate(
        ('val-root', 'val-subquery', 'gold-hockey', 'gold-imdb'), start=1)}
    return JudgeData(sources, examples, '1' * 64)


class _Auditor:
    def __init__(self):
        self.calls = []
        self.regressions = 0
        self.incomplete = False
        self.val_root_candidate_p99 = 1.0

    def __call__(self, database, items, *, patch_bytes):
        expected = {'baseball': 1200, 'hockey': 500, 'imdb': 200}[database]
        assert len(items) == expected and patch_bytes == 1024
        assert all(item.candidate[_SINGLE_KEY] == 3 for item in items)
        assert all(item.candidate[_ROOT_KEY] <= item.upper_bounds[_ROOT_KEY] for item in items)
        self.calls.append(database)
        groups = {}
        for kind, count in Counter(item.kind for item in items).items():
            if self.incomplete and database == 'baseball' and kind == 'subquery':
                count -= 1
            regressions = self.regressions if database == 'hockey' else 0
            base_metric = {'n': count, **{field: 1.0 for field in ('p50', 'p90', 'p95', 'p99', 'max')}}
            cand_metric = dict(base_metric)
            if database == 'baseball' and kind == 'root' and self.val_root_candidate_p99 > 1.0:
                cand_metric['p99'] = self.val_root_candidate_p99
                cand_metric['max'] = self.val_root_candidate_p99
            groups[kind] = {'queries': count, 'plan_regressions': regressions, 'plan_changes': regressions,
                            'p_error': {'baseline': base_metric, 'candidate': cand_metric}, 'private': _PARENT}
        return {'status': 'verified', 'server_version_num': 130001, 'groups': {items[0].split: groups},
                'private': _PARENT}


@pytest.fixture
def session(monkeypatch):
    data = _fixture()
    monkeypatch.setattr(judge_session, 'load_judge_data', lambda *args, **kwargs: data)
    adapter, auditor = _Adapter(), _Auditor()
    session = judge_session.JudgeSession(Path('/formal'), Path('/weights'), adapter, auditor=auditor, batch_size=1)
    return session, adapter, auditor


def _patch(adapter):
    with torch.no_grad():
        adapter.layer.weight.add_(0.01)


def test_preview_is_aggregate_billed_once_and_restores_weights(session):
    judge, adapter, auditor = session
    before = adapter.layer.weight.detach().clone()
    assert judge.preview_rows == 2 and judge.judge_rows == 4
    receipt = judge.preview({'s': lambda cards: cards})
    assert receipt['status'] == 'verified' and receipt['forward_rows'] == 2
    assert adapter.calls == [(1, True), (1, True)] and not auditor.calls
    assert torch.equal(adapter.layer.weight, before)
    assert _PARENT not in json.dumps(receipt)

    def mutating_hook(cards):
        adapter.layer.weight.add_(1)
        return cards

    rejected = judge.preview({'s': mutating_hook})
    assert rejected['status'] == 'rejected' and rejected['forward_rows'] == 2
    assert torch.equal(adapter.layer.weight, before)
    assert judge.preview({'unknown': lambda cards: cards})['forward_rows'] == 0


def test_staged_static_merge_and_numeric_integrity_precede_any_pg(session):
    judge, adapter, auditor = session
    assert judge.evaluate(_PATCH)['forward_rows'] == 0
    _patch(adapter)
    assert judge.evaluate(500_000)['forward_rows'] == 0
    adapter.outputs[1] = np.nan
    receipt = judge.evaluate(_PATCH)
    assert receipt['status'] == 'rejected' and receipt['forward_rows'] == judge.judge_rows
    assert receipt['checks'] == {'numeric_integrity': False, 'validation_improved': False,
                                 'golden_safe': False, 'compact_static': True}
    assert len(adapter.calls) == judge.judge_rows and not auditor.calls
    adapter.outputs[1] = 106
    assert judge.evaluate(_PATCH)['checks']['numeric_integrity'] is False
    assert not auditor.calls


def test_strict_validation_and_global_golden_regression_gate(session):
    judge, adapter, auditor = session
    _patch(adapter)
    auditor.regressions = 6
    accepted = judge.evaluate(_PATCH)
    assert accepted['status'] == 'verified' and all(accepted['checks'].values())
    assert accepted['metrics']['golden']['queries'] == 700
    assert accepted['metrics']['golden']['regression_rate'] == 6 / 700
    assert auditor.calls == ['baseball', 'hockey', 'imdb']
    assert len(adapter.calls) == judge.judge_rows and _PARENT not in json.dumps(accepted)
    auditor.regressions = 7
    rejected = judge.evaluate(_PATCH)
    assert rejected['checks']['golden_safe'] is False
    auditor.regressions = 0
    adapter.outputs[2] = 20
    assert judge.evaluate(_PATCH)['checks']['validation_improved'] is False


def test_missing_native_rows_or_global_golden_p50_regression_rejects(session):
    judge, adapter, auditor = session
    _patch(adapter)
    auditor.incomplete = True
    blocked = judge.evaluate(_PATCH)
    assert blocked['checks']['validation_improved'] is False
    assert blocked['metrics']['validation']['subquery']['postgres_status'] == 'unverified'
    auditor.incomplete = False
    adapter.outputs[3] = 101
    assert judge.evaluate(_PATCH)['checks']['golden_safe'] is True
    adapter.outputs[3] = 102
    assert judge.evaluate(_PATCH)['checks']['golden_safe'] is False


def test_operator_route_attests_files_and_restores_pgpass(monkeypatch, tmp_path):
    config = SimpleNamespace(db='imdb', db_host=str(tmp_path / 'socket'), db_port=55448, db_user='operator')
    manifest = tmp_path / 'replay-engine.json'
    clone = tmp_path / 'snapshot-clone.json'
    passfile = tmp_path / 'pgpass'
    preflight = tmp_path / 'native-preflight.json'
    manifest.write_bytes(b'{}')
    clone.write_bytes(b'{}')
    passfile.write_bytes(b'test-only')
    preflight.write_text(json.dumps({
        'status': 'ready', 'pg_host': config.db_host, 'pg_port': config.db_port, 'pg_user': config.db_user,
        'engine_manifest_sha256': sha256(manifest.read_bytes()).hexdigest(),
        'snapshot_clone_sha256': sha256(clone.read_bytes()).hexdigest(),
    }))
    for path in (manifest, clone, preflight, passfile):
        path.chmod(0o600)
    route = judge_session.NativeJudgeRoute.from_runtime(config, tmp_path)
    assert (route.engine_manifest, route.engine_preflight, route.passfile) == (manifest, preflight, passfile)
    monkeypatch.setenv('DOCTOR_PG_ENGINE_MANIFEST', 'outer-manifest')
    monkeypatch.setenv('PGPASSFILE', 'outer-passfile')
    monkeypatch.setenv('PGPASSWORD', 'outer-password')
    monkeypatch.setenv('PGCONNECT_TIMEOUT', '18')
    with pytest.raises(RuntimeError), judge_session._engine_environment(route.engine_manifest, route.passfile):
        assert os.environ['DOCTOR_PG_ENGINE_MANIFEST'] == str(manifest)
        assert os.environ['PGPASSFILE'] == str(passfile) and 'PGPASSWORD' not in os.environ
        assert os.environ['PGCONNECT_TIMEOUT'] == '5'
        raise RuntimeError('simulated native failure')
    assert os.environ['DOCTOR_PG_ENGINE_MANIFEST'] == 'outer-manifest'
    assert os.environ['PGPASSFILE'] == 'outer-passfile' and os.environ['PGPASSWORD'] == 'outer-password'
    assert os.environ['PGCONNECT_TIMEOUT'] == '18'


def test_min_relative_improvement_blocks_trivial_validation_gains(session):
    judge, adapter, auditor = session
    # Fixture truth=100, baseline=20 (Q-error=5.0). Candidate=20.1 gives Q-error=4.975 (-0.5%).
    _patch(adapter)
    adapter.outputs[2] = 20.1
    assert judge.evaluate(_PATCH)['checks']['validation_improved'] is True

    with pytest.raises(ValueError, match='min_relative_improvement'):
        judge_session.JudgeSession(
            Path('/formal'), Path('/weights'), adapter, auditor=auditor, min_relative_improvement=1.0,
        )
    with pytest.raises(ValueError, match='min_relative_improvement'):
        judge_session.JudgeSession(
            Path('/formal'), Path('/weights'), adapter, auditor=auditor, min_relative_improvement=-0.01,
        )
    strict_judge = judge_session.JudgeSession(
        Path('/formal'), Path('/weights'), adapter, auditor=auditor, batch_size=1, min_relative_improvement=0.02,
    )
    _patch(adapter)
    # -0.5% gain fails the 2% threshold
    assert strict_judge.evaluate(_PATCH)['checks']['validation_improved'] is False
    # Candidate=21.0 gives Q-error=4.762 (-4.76%) and passes the 2% threshold
    adapter.outputs[2] = 21.0
    assert strict_judge.evaluate(_PATCH)['checks']['validation_improved'] is True
    # Regressing validation root Q-error P99 blocks approval under the strict gate
    adapter.outputs[1] = 10.0  # Q-error=10.0 > baseline 5.0
    assert strict_judge.evaluate(_PATCH)['checks']['validation_improved'] is False
    adapter.outputs[1] = 20.0  # restored
    # Regressing validation root P-error P99 also blocks approval under the strict gate
    auditor.val_root_candidate_p99 = 1.25
    assert strict_judge.evaluate(_PATCH)['checks']['validation_improved'] is False
    auditor.val_root_candidate_p99 = 1.0
    assert strict_judge.evaluate(_PATCH)['checks']['validation_improved'] is True


