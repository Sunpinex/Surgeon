"""Trusted, aggregate-only Day 3/4 validation and native plan judging."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import stat
from threading import RLock
from typing import Any

import numpy as np
import torch

from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.factorized import KEYS
from wsp_card.core.pg_judge import _q_error, _summary, audit_workload
from wsp_card.runs.gate1_data import Gate1DataError, load_judge_data


_MAX_PATCH_BYTES = 500_000
_LAYOUT = (
    ('val_judge', 'baseball', {'root': 600, 'subquery': 600}),
    ('golden', 'hockey', {'root': 500}),
    ('golden', 'imdb', {'root': 200}),
)
_CHECKS = ('numeric_integrity', 'validation_improved', 'golden_safe', 'compact_static')
_QUANTILES = ('p50', 'p90', 'p95', 'p99', 'max')
_NATIVE_ENV = RLock()


@dataclass(frozen=True)
class NativeJudgeRoute:
    """Operator-owned local PG configuration and its live snapshot verifier."""

    config: Any = field(repr=False)
    engine_manifest: Path
    verify_snapshot: Callable[[PilotClient], bool] = field(repr=False)
    engine_preflight: Path | None = None
    passfile: Path | None = field(default=None, repr=False)

    @classmethod
    def from_runtime(cls, config, runtime: Path) -> NativeJudgeRoute:
        """Use a private native-preflight receipt and certify live catalog identity."""
        runtime = Path(runtime).resolve(strict=True)
        preflight = runtime / 'native-preflight.json'
        manifest = runtime / 'replay-engine.json'
        _owner_file(preflight)
        _owner_file(manifest)
        receipt = json.loads(preflight.read_bytes())
        if (receipt.get('status') != 'ready' or (receipt.get('pg_host'), receipt.get('pg_port'), receipt.get('pg_user'))
                != (config.db_host, config.db_port, config.db_user)
                or receipt.get('engine_manifest_sha256') != sha256(manifest.read_bytes()).hexdigest()
                or receipt.get('snapshot_clone_sha256') != sha256((runtime / 'snapshot-clone.json').read_bytes()).hexdigest()):
            raise ValueError('native runtime receipt differs from its route or pinned artifacts')
        passfile = runtime / 'pgpass'
        if config.db == 'imdb':
            _owner_file(passfile)
        else:
            passfile = None

        def verify(client):
            return _verify_runtime_snapshot(client.cursor, runtime, config.db, receipt)

        return cls(config, manifest, verify, preflight, passfile)


def _owner_file(path):
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ValueError('native judge requires owner-only attestation and credential files')


def _catalog_hash(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _verify_runtime_snapshot(cursor, runtime, database, receipt):
    cursor.execute("SELECT current_database(), current_setting('data_directory'), "
                   "current_setting('server_version_num'), current_setting('transaction_read_only'), "
                   "current_setting('default_transaction_read_only'), current_setting('autovacuum')")
    db, data, version, transaction_read_only, default_read_only, autovacuum = cursor.fetchone()
    if ((db, version, transaction_read_only, default_read_only, autovacuum) != (database, '130001', 'on', 'on', 'off')
            or Path(data).resolve() != runtime / 'data'):
        return False
    if database == 'imdb':
        expected = receipt['native_planner_identity']
        cursor.execute('SELECT system_identifier::text FROM pg_control_system()')
        if cursor.fetchone() != (expected['engine_system_identifier'],):
            return False
        cursor.execute('SELECT name,setting FROM pg_settings WHERE name=ANY(%s) ORDER BY name',
                       (sorted(expected['planner_settings']),))
        if dict(cursor.fetchall()) != expected['planner_settings']:
            return False
        cursor.execute("SELECT c.relname,c.relfilenode,c.reltuples::text FROM pg_catalog.pg_class c "
                       "JOIN pg_catalog.pg_namespace n ON c.relnamespace=n.oid WHERE n.nspname='public' "
                       "AND c.relname=ANY(%s) ORDER BY 1", (sorted(KEYS),))
        return _catalog_hash(cursor.fetchall()) == expected['relation_catalog_fingerprint']

    expected = receipt['databases'][database]
    excluded = ['config_file', 'data_directory', 'hba_file', 'ident_file',
                'cardest_doctor.replay_v5', 'cardest_doctor.replay_index_outer',
                'cardest_doctor.replay_v6', 'cardest_doctor.replay_finalize_workers',
                'cardest_doctor.replay_finalize_keep_top_hash',
                'cardest_doctor.replay_v7', 'cardest_doctor.replay_nested_outer_gather']
    cursor.execute("SELECT name,CASE WHEN name='statement_timeout' THEN reset_val ELSE setting END "
                   "FROM pg_settings WHERE NOT (name=ANY(%s)) ORDER BY name", (excluded,))
    if _catalog_hash(cursor.fetchall()) != expected['planner_gucs_sha256']:
        return False
    cursor.execute("SELECT c.oid,c.relname,c.relkind,c.relpages,c.reltuples,c.relallvisible,c.reloptions "
                   "FROM pg_class c JOIN pg_namespace n ON c.relnamespace=n.oid "
                   "WHERE n.nspname='public' ORDER BY c.oid")
    if _catalog_hash(cursor.fetchall()) != expected['relation_catalog_sha256']:
        return False
    cursor.execute('SELECT starelid, staattnum, stainherit, stanullfrac, stawidth, stadistinct, '
                   'stakind1, stakind2, stakind3, stakind4, stakind5, '
                   'staop1, staop2, staop3, staop4, staop5, '
                   'stacoll1, stacoll2, stacoll3, stacoll4, stacoll5, '
                   'stanumbers1, stanumbers2, stanumbers3, stanumbers4, stanumbers5, '
                   'stavalues1::text, stavalues2::text, stavalues3::text, stavalues4::text, stavalues5::text '
                   'FROM pg_catalog.pg_statistic ORDER BY starelid, staattnum, stainherit')
    return _catalog_hash(cursor.fetchall()) == expected['statistics_catalog_sha256']


@contextmanager
def _engine_environment(path, passfile):
    with _NATIVE_ENV:
        settings = {'DOCTOR_PG_ENGINE_MANIFEST': path, 'PGPASSFILE': passfile, 'PGPASSWORD': None,
                    'PGCONNECT_TIMEOUT': '5'}
        previous = {key: os.environ.get(key) for key in settings}
        for key, value in settings.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def native_judge_clients(day1: Path, routes: Mapping[str, NativeJudgeRoute], *, verify_live=False) -> Callable:
    """Build a trusted client context for the pinned local judge routes.

    Each snapshot verifier receives the newly opened read-only client and must
    confirm the live data and planner configuration against operator evidence.
    """
    from wsp_card.runs.gate1_manual_verify import _check_judge_deployment, _hash

    bindings = dict(routes)
    if set(bindings) != {'baseball', 'hockey', 'imdb'}:
        raise ValueError('native judge routes must cover the three signed databases')

    @contextmanager
    def verified_client(database):
        route = bindings[database]
        config = route.config
        host = config.db_host
        if (config.db != database or not isinstance(host, str)
                or (host not in ('127.0.0.1', '::1') and not Path(host).is_absolute())):
            raise ValueError('native judge route must bind the expected local database')
        manifest = Path(route.engine_manifest).resolve(strict=True)
        preflight = Path(route.engine_preflight) if route.engine_preflight is not None else None
        _check_judge_deployment(Path(day1), database, manifest, config, preflight)
        fingerprint = _hash(manifest)
        with _engine_environment(manifest, route.passfile), closing(PilotClient(config)) as client:
            if (client.deployment.get('deployment_manifest_sha256') != fingerprint
                    or route.verify_snapshot(client) is not True):
                raise ValueError('live native judge snapshot does not match its pinned route')
            yield client

    if verify_live:
        for database in ('baseball', 'hockey', 'imdb'):
            try:
                with verified_client(database):
                    pass
            except Exception:
                raise ValueError(f'could not verify the live {database} PostgreSQL 13.1 judge') from None

    return verified_client


def native_auditor(day1: Path, routes: Mapping[str, NativeJudgeRoute], *, verify_live=False) -> Callable:
    """Build the aggregate-only validation auditor exposed to the Day 5 judge."""
    verified_client = native_judge_clients(day1, routes, verify_live=verify_live)

    def audit(database, items, *, patch_bytes):
        with verified_client(database) as client:
            groups = {}
            for kind in dict.fromkeys(item.kind for item in items):
                selected = tuple(item for item in items if item.kind == kind)
                report = audit_workload(client, selected, patch_bytes=patch_bytes, static_inference=True).public
                if report.get('status') != 'verified' or report.get('server_version_num') != 130001:
                    raise ValueError('native judge did not verify its original cohort kind')
                for role, verified in report['groups'].items():
                    groups.setdefault(role, {}).update(verified)
            return {'status': 'verified', 'server_version_num': 130001, 'groups': groups}

    return audit


@dataclass(frozen=True, repr=False)
class _Scope:
    role: str
    database: str
    counts: Mapping[str, int]
    exemplars: tuple

    @property
    def rows(self):
        return len(self.exemplars)


def _scope(data, role, database, counts):
    sources = data._group(role, database)
    items = tuple(source.item for source in sources)
    if (Counter(item.kind for item in items) != counts or any(item.split != role for item in items)
            or len({(item.kind, item.uid) for item in items}) != len(items)):
        raise Gate1DataError('signed judge cohort lacks its complete root and child counts')
    unique = sorted({sid for source in sources for sid in source.statement_by_native_key.values()
                     if sid in data._examples})
    examples = tuple(data._examples[sid] for sid in unique)
    if not examples or any(example.cardinality is not None for example in examples):
        raise Gate1DataError('judge requires nonempty feature-only model inputs')
    return _Scope(role, database, counts, examples)


def _q_values(items):
    return {arm: [_q_error(getattr(item, arm)[item.root_key], item.truth[item.root_key]) for item in items]
            for arm in ('baseline', 'candidate')}


def _aggregate_q(items, kinds):
    return {kind: {'q_error': {arm: _summary(values) for arm, values in _q_values(
        [item for item in items if item.kind == kind]).items()}} for kind in kinds}


def _positive_quantiles(group, expected):
    if type(group['n']) is not int or group['n'] != expected:
        raise ValueError('native audit metric coverage mismatch')
    values = []
    for key in _QUANTILES:
        value = group[key]
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError('native audit returned invalid P-error aggregates')
        values.append(float(value))
    if values != sorted(values):
        raise ValueError('native audit returned unordered P-error aggregates')
    return {'n': expected, **dict(zip(_QUANTILES, values, strict=True))}


def _native_summary(value, scope):
    if not isinstance(value, Mapping) or value.get('status') != 'verified' or value.get('server_version_num') != 130001:
        raise ValueError('native audit did not verify the signed scope')
    if value.get('sql_statement_timeouts', 0) or value.get('discovery_callback_timeouts', 0):
        raise ValueError('native audit timed out')
    groups = value['groups'][scope.role]
    if set(groups) != set(scope.counts):
        raise ValueError('native audit omitted a signed scope')
    verified = {}
    for kind, expected in scope.counts.items():
        row = groups[kind]
        regressions, changes = row['plan_regressions'], row['plan_changes']
        if (type(row['queries']) is not int or row['queries'] != expected or type(regressions) is not int
                or type(changes) is not int or not 0 <= regressions <= changes <= expected):
            raise ValueError('native audit returned incomplete or inconsistent counts')
        p_error = {arm: _positive_quantiles(row['p_error'][arm], expected) for arm in ('baseline', 'candidate')}
        verified[kind] = {'queries': expected, 'plan_regressions': regressions,
                          'plan_changes': changes, 'p_error': p_error}
    return verified


class JudgeSession:
    """Use signed validation vectors without disclosing a row or training on it."""

    def __init__(self, day1: Path, checkpoint: Path, adapter, *, auditor: Callable,
                 batch_size: int = 96, operator_dir: Path | None = None,
                 min_relative_improvement: float = 0.0):
        if not callable(auditor) or type(batch_size) is not int or batch_size < 1:
            raise ValueError('judge requires a trusted auditor and a positive batch size')
        if (isinstance(min_relative_improvement, bool)
                or not isinstance(min_relative_improvement, (int, float))
                or not isfinite(min_relative_improvement)
                or not 0.0 <= min_relative_improvement < 1.0):
            raise ValueError('min_relative_improvement must be a finite number in [0, 1)')
        self._data = load_judge_data(Path(day1), checkpoint=Path(checkpoint), operator_dir=operator_dir)
        self._scopes = tuple(_scope(self._data, *spec) for spec in _LAYOUT)
        self._adapter = adapter
        self._auditor = auditor
        self._batch_size = batch_size
        self._min_relative_improvement = float(min_relative_improvement)
        self._targets = {name: module.weight for name, module in adapter.get_surgical_targets().items()}
        if not self._targets:
            raise ValueError('judge adapter does not expose static intervention targets')
        self._hook_sites = self._targets.keys() | set(adapter.get_patchable_bottlenecks())
        self._original = {name: weight.detach().clone() for name, weight in self._targets.items()}
        self._lock = RLock()
        self.preview_rows = self._scopes[0].rows
        self.judge_rows = sum(scope.rows for scope in self._scopes)

    def _candidate(self, scope, hook_fns):
        # Reserve a fixed-sized call, but still complete every reserved batch
        # after malformed predictions. The assembler uses only staged results.
        prediction = {}
        valid = True
        for offset in range(0, scope.rows, self._batch_size):
            batch = scope.exemplars[offset:offset + self._batch_size]
            try:
                if hook_fns is None:
                    cards = np.asarray(self._adapter.predict_cardinalities(batch))
                else:
                    cards = np.asarray(self._adapter.predict_cardinalities(batch, hook_fns=hook_fns))
                if (cards.shape != (len(batch),) or cards.dtype.kind not in 'fiu'
                        or not np.isfinite(cards).all() or (cards < 0).any()):
                    valid = False
                else:
                    prediction.update(zip(map(id, batch), map(float, cards), strict=True))
            except Exception:
                # A user-facing tool receipt must not expose model internals.
                valid = False
        if not valid:
            return None
        try:
            return self._data.candidate_items(scope.role, scope.database,
                                              lambda examples: [prediction[id(example)] for example in examples],
                                              batch_size=self._batch_size)
        except (ValueError, KeyError):
            return None

    @torch.no_grad()
    def preview(self, hook_fns: Mapping[str, Callable]) -> dict:
        """Return only Baseball validation quantiles under a transient hook."""
        if (not isinstance(hook_fns, Mapping) or not hook_fns
                or set(hook_fns) - self._hook_sites or not all(map(callable, hook_fns.values()))):
            return {'status': 'rejected', 'numeric_integrity': False, 'forward_rows': 0, 'metrics': {}}
        with self._lock:
            weights = {name: tensor.detach().clone() for name, tensor in self._targets.items()}
            try:
                items = self._candidate(self._scopes[0], dict(hook_fns))
            finally:
                mutated = [name for name, tensor in self._targets.items() if not torch.equal(tensor, weights[name])]
                for name in mutated:
                    self._targets[name].copy_(weights[name])
            if items is None or mutated:
                return {'status': 'rejected', 'numeric_integrity': False,
                        'forward_rows': self.preview_rows, 'metrics': {}}
            return {'status': 'verified', 'numeric_integrity': True, 'forward_rows': self.preview_rows,
                    'metrics': {'validation': _aggregate_q(items, self._scopes[0].counts)}}

    @torch.no_grad()
    def evaluate(self, patch_bytes: int) -> dict:
        """Judge the static merge currently staged by the trusted operator."""
        checks = dict.fromkeys(_CHECKS, False)
        report = {'status': 'rejected', 'checks': checks, 'forward_rows': 0, 'metrics': {}}
        with self._lock:
            checks['compact_static'] = (type(patch_bytes) is int and 0 < patch_bytes < _MAX_PATCH_BYTES
                                        and any(not torch.equal(weight, self._original[name])
                                                for name, weight in self._targets.items())
                                        and all(bool(torch.isfinite(weight).all()) for weight in self._targets.values()))
            if not checks['compact_static']:
                return report
            report['forward_rows'] = self.judge_rows
            cohorts = tuple(self._candidate(scope, None) for scope in self._scopes)
            if any(items is None for items in cohorts):
                return report
            checks['numeric_integrity'] = True
            validation = _aggregate_q(cohorts[0], self._scopes[0].counts)
            golden_items = (*cohorts[1], *cohorts[2])
            golden_q = {arm: _summary(values) for arm, values in _q_values(golden_items).items()}
            golden = {'q_error': golden_q, 'by_database': {}}
            report['metrics'] = {'validation': validation, 'golden': golden}
            for scope, items in zip(self._scopes, cohorts, strict=True):
                if scope.role == 'golden':
                    target = golden['by_database'].setdefault(scope.database, _aggregate_q(items, scope.counts))
                else:
                    target = validation
                try:
                    groups = _native_summary(self._auditor(scope.database, items, patch_bytes=patch_bytes), scope)
                except Exception:
                    # Native exceptions can include signed SQL or planner keys.
                    for group in target.values():
                        group['postgres_status'] = 'unverified'
                    continue
                for kind, group in groups.items():
                    target[kind].update(group, postgres_status='verified')
            validation_complete = all(group.get('postgres_status') == 'verified' for group in validation.values())
            child = validation['subquery']['q_error']
            threshold = child['baseline']['p99'] * (1.0 - self._min_relative_improvement)
            root_non_regressing = True
            if validation_complete and self._min_relative_improvement > 0.0:
                root_q = validation['root']['q_error']
                root_p = validation['root']['p_error']
                root_non_regressing = (
                    root_q['candidate']['p99'] <= root_q['baseline']['p99']
                    and root_p['candidate']['p99'] <= root_p['baseline']['p99']
                )
            checks['validation_improved'] = (
                validation_complete and child['candidate']['p99'] < threshold and root_non_regressing
            )
            roots = [group['root'] for group in golden['by_database'].values()]
            if all(group.get('postgres_status') == 'verified' for group in roots):
                regression_count = sum(group['plan_regressions'] for group in roots)
                queries = sum(group['queries'] for group in roots)
                golden.update(queries=queries, plan_regressions=regression_count, regression_rate=regression_count / queries)
                checks['golden_safe'] = (queries == 700 and regression_count * 100 < queries
                                         and golden_q['candidate']['p50'] <= 1.01 * golden_q['baseline']['p50'])
                if validation_complete:
                    score = {'golden_regressions': regression_count, 'golden_count': queries,
                             'golden_q_p50_ratio': golden_q['candidate']['p50'] / golden_q['baseline']['p50']}
                    for group, metric, label in (('subquery', 'q_error', 'subquery_q_p99'),
                                                 ('root', 'p_error', 'root_p_p99'),
                                                 ('root', 'q_error', 'root_q_p99')):
                        values = validation[group][metric]
                        score[label] = values['candidate']['p99']
                        score['baseline_' + label] = values['baseline']['p99']
                    report['score'] = score
            if all(checks.values()):
                report['status'] = 'verified'
            return report
