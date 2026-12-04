"""Trusted aggregate-only Day 6 evaluation on the signed local PostgreSQL routes."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3

from torch import no_grad

from cardest_doctor.framework.pg_audit import AuditError, digest
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.sql import QueryError
from wsp_card.adapters import aligned_price_features
from wsp_card.agent.judge_session import native_judge_clients as build_final_auditor
from wsp_card.core.pg_judge import _groups, _q_error, _summary, audit_workload
from wsp_card.core.subquery_data import make_subquery_record, render_count_sql
from wsp_card.runs.gate1_data import (
    Gate1DataError, SupportRow, _POLICY, _audit, _copy_item, _evidence, _manifest, _predict_batches,
    _read_controls, _role_db, _roots, _sealed_db, _stats, _validation,
)


def _root_source(role, root, evidence):
    return _audit(role, root.uid, 'root', evidence[root.sid].sql, root.native_root_key,
                  root.native, evidence, allow_frozen=role == 'frozen_test')


def _proper_subqueries(roots, evidence):
    return tuple(sid for root in roots for sid in root.logical
                 if evidence[sid].width < evidence[root.sid].width)


def _standalone_sources(open_client, roots, evidence, schema):
    """Use the Day 1 widest-child order and exact signed inputs for every planner key."""
    by_sql = {row.sql: sid for sid, row in evidence.items()}
    selected, checked, sources = set(), {}, []
    with open_client('baseball') as client:
        for parent in roots:
            width = evidence[parent.sid].width
            proper = {sid for sid in parent.logical if 2 <= evidence[sid].width < width}
            for sid in sorted(proper, key=lambda sid: (-evidence[sid].width, evidence[sid].sql)):
                row = evidence[sid]
                semantic = _semantic_key(row.query)
                if semantic in selected:
                    continue
                if sid not in checked:
                    keys = client.discover(row.sql)
                    native, root_keys = {}, []
                    try:
                        for key in keys:
                            query = parse_subquery(key, schema)
                            if _semantic_key(query) == semantic:
                                root_keys.append(key)
                                native[key] = sid
                            elif (member := by_sql.get(render_count_sql(query))) is not None:
                                native[key] = member
                    except QueryError:
                        checked[sid] = None
                        continue
                    checked[sid] = (root_keys[0], native) if len(root_keys) == 1 and len(native) == len(keys) else None
                if checked[sid] is None:
                    continue
                root_key, native = checked[sid]
                sources.append(_audit('frozen_test', parent.uid, 'subquery', row.sql, root_key,
                                      native, evidence, allow_frozen=True))
                selected.add(semantic)
                break
    return tuple(sources)


def _audit_items(sources, predictions):
    return tuple(_copy_item(source.item, {
        key: predictions.get(sid, source.item.baseline[key]) for key, sid in source.statement_by_native_key.items()
    }) for source in sources)


@dataclass
class _ReplayCache:
    deployment_sha256: str
    discoveries: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)


class _ReplayClient:
    """Reuse exact-key baseline evidence while retaining the ordinary audit checks."""

    def __init__(self, client, cache, *, record):
        self.deployment = client.deployment
        self._client = client
        self._cache = cache
        self._pending = _ReplayCache(cache.deployment_sha256) if record else None

    def discover(self, sql):
        if sql in self._cache.discoveries:
            return list(self._cache.discoveries[sql])
        keys = self._client.discover(sql)
        if self._pending is not None:
            self._pending.discoveries[sql] = tuple(keys)
        return keys

    def measure(self, sql, estimates, truth):
        key = sql, digest(estimates), digest(truth)
        if key in self._cache.measurements:
            return self._cache.measurements[key]
        evidence = self._client.measure(sql, estimates, truth)
        if self._pending is not None:
            self._pending.measurements[key] = evidence
        return evidence

    def keep_verified(self):
        if self._pending is not None:
            self._cache.discoveries.update(self._pending.discoveries)
            self._cache.measurements.update(self._pending.measurements)


_SAFE_DIFF_KEY = re.compile(r"[A-Za-z_ ]{1,48}")
_SAFE_ENUM_KEYS = {"Node Type", "Inner Unique", "Join Type", "Parent Relationship", "Scan Direction", "child_count"}
_SAFE_ENUM_VALUE = re.compile(r"[A-Za-z0-9 _-]{1,32}")


def _safe_enum(value):
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return str(value)
    if isinstance(value, str) and _SAFE_ENUM_VALUE.fullmatch(value):
        return value
    return "other"


def _safe_refusal_reason(error) -> str:
    """Extract a row-blind, SQL-free structural summary from a fixed-plan AuditError."""
    detail = getattr(error, "private_detail", None)
    differences = detail.get("differences") if isinstance(detail, dict) else None
    if not isinstance(differences, list) or not differences:
        return "unspecified_plan_mismatch"
    tags = []
    for entry in differences:
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[0], str)):
            continue
        field_name = entry[0].rsplit(".", 1)[-1]
        if not _SAFE_DIFF_KEY.fullmatch(field_name):
            continue
        diff = entry[1]
        if field_name in _SAFE_ENUM_KEYS and isinstance(diff, (list, tuple)) and len(diff) == 2:
            tag = f"{field_name}: {_safe_enum(diff[0])} -> {_safe_enum(diff[1])}"
        else:
            tag = f"{field_name}: different"
        if tag not in tags:
            tags.append(tag)
        if len(tags) == 2:
            break
    return "; ".join(tags) if tags else "unspecified_plan_mismatch"


def _native_rows(client, items, *, allow_frozen, cache=None, record_cache=False):
    rows = []
    refused = 0
    refusal_reasons = Counter()
    for item in items:
        checked = _ReplayClient(client, cache, record=record_cache) if cache is not None else client
        try:
            rows.extend(audit_workload(checked, (item,), allow_frozen=allow_frozen).private_rows)
        except AuditError as error:
            if str(error) != 'all fixed-plan attempts changed the selected physical plan':
                raise
            refused += 1
            refusal_reasons[_safe_refusal_reason(error)] += 1
        else:
            if record_cache:
                checked.keep_verified()
    return rows, refused, refusal_reasons


def _scores(evidence, ids, predictions):
    return {arm: _summary([_q_error(values.get(sid, evidence[sid].baseline), evidence[sid].truth) for sid in ids])
            for arm, values in (('baseline', {}), ('candidate', predictions))}


def _native_metrics(items, rows, expected, refused, refusal_reasons=None):
    coverage = {'expected': expected, 'selected': len(items), 'verified': len(rows), 'replay_refusals': refused}
    extra = {'replay_refusal_reasons': dict(sorted(refusal_reasons.items()))} if refused and refusal_reasons else {}
    q_error = {arm: _summary([_q_error(getattr(item, arm)[item.root_key], item.truth[item.root_key])
                               for item in items]) for arm in ('baseline', 'candidate')} if items else None
    if not items or len(rows) != expected:
        return {'q_error': q_error, 'p_error': None, 'plan_changes': None, 'plan_regressions': None,
                'native_coverage': coverage, **extra}
    verified = _groups(rows)[items[0].split][items[0].kind]
    return {**verified, 'native_coverage': coverage, **extra}


@dataclass(frozen=True, repr=False)
class FinalJudge:
    """Hold signed rows locally and release only complete-coverage plan metrics and aggregate scores."""

    manifest_sha256: str
    role: str
    _open_client: object = field(repr=False)
    _groups: dict = field(repr=False)
    _evidence: dict = field(repr=False)
    _examples: dict = field(repr=False)
    _logical: tuple = field(repr=False)
    _controls: object = field(repr=False)
    _diagnostic_ids: tuple = field(repr=False)
    _baseball_bins: int
    _native_cache: dict = field(default_factory=dict, init=False, repr=False)

    @no_grad()
    def evaluate(self, predict_cardinalities=None, *, batch_size=96, patch_bytes=None):
        """Evaluate one fixed model arm. Omit the predictor to use the signed PRICE baseline."""
        if patch_bytes is not None and (type(patch_bytes) is not int or patch_bytes < 0):
            raise Gate1DataError('patch byte count must be a nonnegative integer')
        predictions = ({} if predict_cardinalities is None else _predict_batches(
            self._examples, sorted(self._examples), predict_cardinalities, batch_size))
        if any(cardinality > self._evidence[sid].upper for sid, cardinality in predictions.items()):
            raise Gate1DataError('candidate exceeds a certified whole-table bound')

        groups, golden_items, golden_rows, refusals, golden_reasons = {}, [], [], 0, Counter()
        root_count = len(self._groups['baseball', 'root'])
        record_cache = predict_cardinalities is None and not self._native_cache
        baseline_cache = {}
        for database in ('baseball', 'hockey', 'imdb'):
            try:
                with self._open_client(database) as client:
                    deployment = digest(client.deployment)
                    cache = self._native_cache.get(database)
                    if record_cache:
                        cache = baseline_cache[database] = _ReplayCache(deployment)
                    elif cache is not None and cache.deployment_sha256 != deployment:
                        cache = None
                    for kind in ('root', 'subquery') if database == 'baseball' else ('root',):
                        items = _audit_items(self._groups[database, kind], predictions)
                        rows, refused, reasons = _native_rows(
                            client, items, allow_frozen=self.role == 'frozen_test',
                            cache=cache, record_cache=record_cache,
                        )
                        groups[database, kind] = _native_metrics(
                            items, rows, root_count if database == 'baseball' else len(items), refused, reasons)
                        if database != 'baseball':
                            golden_items.extend(items)
                            golden_rows.extend(rows)
                            refusals += refused
                            golden_reasons.update(reasons)
            except Exception as error:
                raise Gate1DataError(f'live {database} final audit failed ({type(error).__name__})') from None

        golden = _native_metrics(golden_items, golden_rows, len(golden_items), refusals, golden_reasons)
        q_error = golden['q_error']
        p50_ratio = q_error['candidate']['p50'] / q_error['baseline']['p50']
        regression_count = golden['plan_regressions']
        regression_rate = regression_count / len(golden_items) if regression_count is not None else None
        golden['safety'] = {'p50_ratio': p50_ratio, 'plan_regression_rate': regression_rate,
                            'passed': (p50_ratio <= 1.01 and 100 * regression_count < len(golden_items))
                            if regression_count is not None else None}
        unique_proper = tuple(dict.fromkeys(self._logical))
        multitable = tuple(sid for sid in self._logical if self._evidence[sid].width >= 2)
        result = {
            'status': 'verified' if all(group['p_error'] is not None for group in groups.values()) else 'incomplete',
            'server_version_num': 130001,
            'role': self.role,
            'manifest_sha256': self.manifest_sha256,
            'root': groups['baseball', 'root'],
            'standalone_subquery': groups['baseball', 'subquery'],
            'logical_subquery': {
                'q_error': _scores(self._evidence, self._logical, predictions),
                'distinct_q_error': _scores(self._evidence, unique_proper, predictions),
                'multitable_q_error': _scores(self._evidence, multitable, predictions),
            },
            'golden': golden,
            'golden_domains': {database: groups[database, 'root'] for database in ('hockey', 'imdb')},
            'evaluated_join_predictions': len(self._examples),
            'patch_bytes': patch_bytes,
        }
        if self._controls is not None:
            result['signed_controls'] = self._control_errors(predictions)
        if record_cache:
            self._native_cache.update(baseline_cache)
        return result

    def _control_errors(self, predictions):
        negative = sorted({sid for pair in self._controls.negative for sid in (pair.left_id, pair.right_id)})
        return {label: {'q_error': _scores(self._evidence, sids, predictions) if sids else {},
                        'distinct_subqueries': len(sids)}
                for label, sids in (('positive', self._controls.positive), ('negative', negative))}

    @no_grad()
    def diagnose_controls(self, clean_adapter, *, batch_size=96, use_shared_shift=False):
        """Replay the fixed local Day 2 diagnosis and score the two held-out control cohorts."""
        from wsp_card.runs.gate1_manual_verify import _diagnose

        if self._controls is None or type(batch_size) is not int or batch_size < 1:
            raise Gate1DataError('control diagnosis requires a frozen cohort and a positive batch size')
        if use_shared_shift and (not self._controls.positive or not self._controls.negative):
            return {'status': 'incomplete', 'reason': 'absent_signed_control_class',
                    'positive_witnesses': len(self._controls.positive), 'negative_pairs': len(self._controls.negative)}
        rows = {}
        for sid in self._diagnostic_ids:
            row, example = self._evidence[sid], self._examples[sid]
            layout, vector = aligned_price_features(row.query, example, bins=self._baseball_bins, artifact_compat=True)
            record = make_subquery_record(sid, 0, row.query, true_cardinality=row.truth,
                                          aligned_feat_vec=vector, model_input=example, database=row.database)
            rows[sid] = SupportRow(sid, row.database, record, example, layout, row.truth, row.baseline,
                                   row.raw_price, row.upper, row.width)
        method = 'fixed_local_three_gate_control_cohort_diagnosis'
        if use_shared_shift:
            from wsp_card.runs.dev_fdkv_surgery import run_dev_honest_diagnostics
            negative = {sid for pair in self._controls.negative for sid in (pair.left_id, pair.right_id)}
            members = {'positive': [rows[sid].record.uid for sid in self._controls.positive],
                       'negative': [rows[sid].record.uid for sid in sorted(negative)]}
            diagnostics = run_dev_honest_diagnostics(clean_adapter, list(rows.values()), extra_clusters=members,
                                                     batch_size=batch_size)
            reports = {side: diagnostics[side] for side in members}
            method = 'fixed_local_control_coverage_0.80_coherence_0.15_shared_shift'
        else:
            reports, *_ = _diagnose(clean_adapter, rows, self._controls, batch_size)
        cohorts = {side: {
            'decision': report['decision'], 'reason_code': report['reason_code'],
            'evidence': {name: value for name, value in report['evidence'].items() if name != 'top_conflicting_subgraphs'},
        } for side, report in reports.items()}
        correct = (int(cohorts['negative']['decision'] == 'REJECT' and
                       cohorts['negative']['reason_code'] == 'INPUT_FEATURE_BLINDSPOT')
                   + int(cohorts['positive']['decision'] == 'GO'))
        return {'method': method, 'cohorts': cohorts,
                'correct_cohorts': correct, 'scored_cohorts': 2, 'cohort_accuracy': correct / 2}


def load_final_judge_data(day1: Path, *, checkpoint: Path, open_client, frozen=False, operator_dir=None,
                          independent_export=None, lock_sha256=None):
    """Build a local evaluator. Only an explicit operator call may open the frozen role."""
    if type(frozen) is not bool or not callable(open_client):
        raise Gate1DataError('final judge requires an explicit Boolean role choice and a trusted client opener')
    day1 = Path(day1)
    formal, manifest, fingerprint, certificate = _manifest(day1, Path(checkpoint), operator_dir)
    stats = _stats(day1, manifest, ('baseball', 'hockey', 'imdb'))
    role = 'frozen_test' if frozen else 'val_judge'
    controls = None
    diagnostic_ids = ()
    evaluation_manifest = manifest
    if independent_export is not None:
        if not frozen or lock_sha256 is None:
            raise Gate1DataError('an independent release requires a frozen role and a pinned registration')
        from tools.wsp_day6_holdout import verify_export
        fresh, evaluation_manifest, fingerprint, certificate = verify_export(
            day1, independent_export, checkpoint, lock_sha256)
    if frozen:
        seal = evaluation_manifest['frozen_seal']
        if (seal.get('format'), seal.get('cipher'), seal.get('verified_plaintext_roundtrip_in_memory')) != (
                'CMS AuthEnvelopedData DER', 'AES-256-GCM', True):
            raise Gate1DataError('frozen role does not use the signed authenticated seal format')
        source = _sealed_db(fresh if independent_export is not None else formal,
                            evaluation_manifest, certificate, 'frozen_test.sqlite.cms')
    else:
        source = _role_db(formal, manifest, role)

    try:
        with source as db:
            if dict(db.execute('SELECT key,value FROM metadata')) != {'role': role, 'estimate_policy': _POLICY}:
                raise Gate1DataError('final SQLite role or estimator policy differs from its signed declaration')
            evidence = _evidence(db, stats, role)
            roots = _roots(db, evidence, evaluation_manifest, role)
            if frozen:
                logical_ids = {sid for root in roots for sid in root.logical}
                diagnostic_ids = tuple(sorted(sid for sid in logical_ids if evidence[sid].width >= 2))
                controls = _read_controls(db, evaluation_manifest, role, set(diagnostic_ids))
                groups = {('baseball', 'root'): tuple(_root_source(role, root, evidence) for root in roots)}
                if independent_export is not None:
                    from tools.wsp_day6_holdout import read_standalone
                    groups['baseball', 'subquery'] = read_standalone(db, roots, evidence, stats['baseball'].schema)
            else:
                validation = _validation(db, manifest, roots, evidence, stats['baseball'].schema)
                groups = {('baseball', kind): tuple(row for row in validation if row.item.kind == kind)
                          for kind in ('root', 'subquery')}
        if frozen and independent_export is None:
            try:
                groups['baseball', 'subquery'] = _standalone_sources(open_client, roots, evidence, stats['baseball'].schema)
            except Exception as error:
                raise Gate1DataError(f'live standalone native-key discovery failed ({type(error).__name__})') from None
        logical = _proper_subqueries(roots, evidence)
        if not logical or not any(evidence[sid].width >= 2 for sid in logical):
            raise Gate1DataError('final role lacks proper logical subquery evidence')

        with _role_db(formal, manifest, 'golden') as db:
            golden = _evidence(db, stats, 'golden')
            golden_roots = _roots(db, golden, manifest, 'golden')
        quotas = manifest['golden_quota_counts']
        if Counter(root.database for root in golden_roots) != {'hockey': quotas['same_domain'], 'imdb': quotas['cross_domain']}:
            raise Gate1DataError('final Golden cohorts differ from signed domain quotas')
        if any(evidence[sid] != golden[sid] for sid in evidence.keys() & golden.keys()):
            raise Gate1DataError('signed roles disagree on shared statement evidence')
        evidence.update(golden)
        groups.update({(database, 'root'): tuple(_root_source('golden', root, evidence)
                                                for root in golden_roots if root.database == database)
                       for database in ('hockey', 'imdb')})
        needed = set(logical) | set(diagnostic_ids)
        for group in groups.values():
            needed.update(sid for row in group for sid in row.statement_by_native_key.values())
        examples = {sid: evidence[sid].example(stats[evidence[sid].database]) for sid in needed if evidence[sid].width >= 2}
    except (QueryError, sqlite3.Error):
        raise Gate1DataError('authenticated final role database could not be parsed') from None
    return FinalJudge(fingerprint, role, open_client, groups, evidence, examples, logical, controls, diagnostic_ids,
                      stats['baseball'].bins)
