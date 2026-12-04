"""Authenticated Day 1 inputs for the manual Day 2 fit and trusted judge."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from math import isfinite, log
from numbers import Real
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

from cardest_doctor.datasets import EXPECTED, STATS
from cardest_doctor.integration.audit_inputs import parse_subquery
from price.data import Example
from price.features import featurize
from price.sql import Query, parse_sql
from price.stats import DatabaseStats
from wsp_card.adapters import aligned_price_features
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.core.subquery_data import SubQueryRecord, make_subquery_record, render_count_sql


_PROJECT = Path(__file__).resolve().parents[2]
_POLICY = 'shared PostgreSQL standalone Plan Rows for singletons; raw PRICE for joins; exact truth for evaluation'
_ROLE_DATABASES = {'support': ('hockey',), 'golden': ('hockey', 'imdb'), 'val_judge': ('baseball',),
                   'frozen_test': ('baseball',)}


class Gate1DataError(ValueError):
    """Input or prediction rejected without exposing a private statement."""


@dataclass(frozen=True)
class SupportRow:
    statement_id: str
    database: str
    record: SubQueryRecord = field(repr=False)
    example: Example = field(repr=False)
    layout: str = field(repr=False)
    truth: int = field(repr=False)
    baseline: float = field(repr=False)
    raw_price: float | None = field(repr=False)
    upper_bound: int = field(repr=False)
    table_count: int


@dataclass(frozen=True)
class ControlPair:
    left_id: str
    right_id: str
    mean_l1: float
    truth_log_gap: float


@dataclass(frozen=True, repr=False)
class ControlLabels:
    positive: tuple[str, ...]
    negative: tuple[ControlPair, ...]


@dataclass(frozen=True)
class FitData:
    support: Mapping[str, SupportRow] = field(repr=False)
    golden_examples: tuple[Example, ...] = field(repr=False)
    golden_statement_ids: tuple[str, ...] = field(repr=False)
    golden_occurrences: tuple[int, ...] = field(repr=False)
    controls: ControlLabels | None = field(repr=False)
    manifest_sha256: str


@dataclass(frozen=True, repr=False)
class _Evidence:
    sid: str
    database: str
    sql: str
    query: Query
    pg_rows: int
    raw_price: float | None
    baseline: float
    upper: int
    truth: int

    @property
    def width(self):
        return len(self.query.tables)

    def example(self, stats):
        features = tuple(np.asarray(group, dtype=np.float32) for group in featurize(
            stats, self.query, artifact_compat=True))
        return Example(features, self.pg_rows)


@dataclass(frozen=True, repr=False)
class _Root:
    database: str
    uid: str
    sid: str
    native_root_key: str
    native: dict[str, str]
    logical: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class _AuditSource:
    item: AuditItem
    statement_by_native_key: Mapping[str, str]


def _copy_item(item: AuditItem, candidate: dict[str, float] | None = None) -> AuditItem:
    return replace(item, truth=dict(item.truth), baseline=dict(item.baseline),
                   candidate=dict(item.candidate) if candidate is None else candidate,
                   upper_bounds=dict(item.upper_bounds))


def _predict_batches(examples, needed, predict_cardinalities, batch_size):
    if type(batch_size) is not int or batch_size < 1 or not callable(predict_cardinalities):
        raise Gate1DataError('a callable candidate and positive batch size are required')
    predictions = {}
    for start in range(0, len(needed), batch_size):
        keys = needed[start:start + batch_size]
        values = np.asarray(predict_cardinalities([examples[sid] for sid in keys]))
        if (values.shape != (len(keys),) or values.dtype.kind not in 'fiu'
                or not np.isfinite(values).all() or (values < 0).any()):
            raise Gate1DataError('candidate returned an invalid join estimate batch')
        predictions.update(zip(keys, map(float, values), strict=True))
    return predictions


class JudgeData:
    """Trusted inputs for a judge. Model callbacks receive feature-only Examples."""

    def __init__(self, sources, examples, manifest_sha256):
        self._sources = sources
        self._examples = examples
        self.manifest_sha256 = manifest_sha256

    def _group(self, role, database):
        try:
            return self._sources[(role, database)]
        except KeyError:
            raise Gate1DataError('unknown or unavailable Day 2 judge role and database') from None

    def baseline_items(self, role: str, database: str) -> tuple[AuditItem, ...]:
        """Return private zero-patch vectors for the selected judge role/database."""
        return tuple(_copy_item(source.item) for source in self._group(role, database))

    def candidate_items(self, role: str, database: str,
                        predict_cardinalities: Callable[[Sequence[Example]], Sequence[Real]], *,
                        batch_size: int = 96) -> tuple[AuditItem, ...]:
        """Evaluate one candidate once per unique join, preserving shared PG singles."""
        group = self._group(role, database)
        needed = sorted({sid for source in group for sid in source.statement_by_native_key.values()
                         if sid in self._examples})
        predictions = _predict_batches(self._examples, needed, predict_cardinalities, batch_size)
        items = []
        for source in group:
            item = source.item
            candidate = {key: predictions.get(sid, item.baseline[key])
                         for key, sid in source.statement_by_native_key.items()}
            if any(candidate[key] > item.upper_bounds[key] for key in candidate):
                raise Gate1DataError('candidate exceeds a certified whole-table bound')
            revised = _copy_item(item, candidate)
            _prepare(revised)
            items.append(revised)
        return tuple(items)


def _digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _private(path, *, directory=False):
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise Gate1DataError('Day 1 inputs require an owner-only file or directory')


def _openssl(*arguments, payload=None):
    result = subprocess.run(['openssl', *arguments], input=payload, capture_output=True, check=False)
    if result.returncode:
        raise Gate1DataError('operator signature or authenticated role operation failed')
    return result.stdout


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Gate1DataError('duplicate field in authenticated Day 1 metadata')
    return result


def _read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_object)


def _check(path, pin):
    if not isinstance(pin, str) or path.is_symlink() or _digest(path) != pin:
        raise Gate1DataError('Day 1 input differs from its pinned digest')


def _manifest(day1, checkpoint, operator_dir):
    formal = day1 / 'formal'
    operator_dir = Path(operator_dir) if operator_dir is not None else day1.parent / 'operator-seal'
    certificate = operator_dir / 'certificate.pem'
    for directory in (formal, operator_dir):
        _private(directory, directory=True)
    for path in (certificate, formal / 'manifest.json', formal / 'manifest.sig'):
        _private(path)
    payload = (formal / 'manifest.json').read_bytes()
    manifest = json.loads(payload, object_pairs_hook=_object)
    if (manifest.get('schema'), manifest.get('status'), manifest.get('estimate_policy')) != (
            1, 'formal_roles_frozen', _POLICY):
        raise Gate1DataError('Day 1 signed role metadata has the wrong schema or policy')
    fingerprint = sha256(payload).hexdigest()
    completion = _read_json(day1 / 'formal-verification.json')
    if completion.get('passed') is not True or completion.get('split_manifest_sha256') != fingerprint:
        raise Gate1DataError('Day 1 completion receipt does not bind the signed split')
    _check(certificate, manifest['frozen_seal']['recipient_certificate_sha256'])
    with TemporaryDirectory(prefix='wsp-gate1-verify-') as directory:
        public = Path(directory) / 'certificate.pub'
        public.write_bytes(_openssl('x509', '-in', str(certificate), '-pubkey', '-noout'))
        _openssl('dgst', '-sha256', '-verify', str(public), '-signature', str(formal / 'manifest.sig'), payload=payload)
    _check(checkpoint, manifest['checkpoint_sha256'])
    return formal, manifest, fingerprint, certificate


def _stats(day1, manifest, databases):
    verified = {}
    if set(databases) & {'baseball', 'hockey'}:
        sports = day1 / 'pg/shared-pg-singleton-capacity.json'
        _check(sports, manifest['input_receipts']['sports_capacity_sha256'])
        preflight = day1 / 'pretrain-root-preflight.json'
        _check(preflight, _read_json(sports)['root_preflight_sha256'])
        sports_stats = _read_json(preflight)
    for database in databases:
        if database == 'imdb':
            files = {path.name: pin for path, pin in EXPECTED.items() if path.parent == STATS}
            location = _PROJECT / 'cardest_doctor_assets/input' / STATS
        else:
            files = sports_stats[database]['statistics_sha256']
            location = day1 / 'input' / database
        for filename, pin in files.items():
            _check(location / filename, pin)
        verified[database] = DatabaseStats.from_official(location)
    return verified


@contextmanager
def _role_db(formal, manifest, role):
    if role not in _ROLE_DATABASES or role == 'frozen_test':
        raise Gate1DataError('unsupported Day 2 role')
    path = formal / f'{role}.sqlite'
    _private(path)
    wal = path.with_name(path.name + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise Gate1DataError('signed role databases require checkpointed SQLite files')
    pin = manifest['selected_artifact_sha256'][path.name]
    _check(path, pin)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        if dict(db.execute('SELECT key,value FROM metadata')) != {'role': role, 'estimate_policy': _POLICY}:
            raise Gate1DataError('signed SQLite role or estimator policy differs')
        yield db
    _check(path, pin)


def _int(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    raise Gate1DataError('signed count or bound is not exact decimal evidence')


def _numeric(value):
    return type(value) in (int, float) and isfinite(value)


def _evidence(db, stats, role):
    evidence = {}
    for sid, database, sql, pg, raw, base, upper, truth in db.execute(
            'SELECT statement_id,database,sql,pg_plan_rows,raw_price,effective_estimate,whole_table_upper,count_decimal '
            'FROM estimates JOIN exact_truth USING(statement_id)'):
        if database not in _ROLE_DATABASES[role] or sid != sha256(database.encode() + b'\0' + sql.encode()).hexdigest():
            raise Gate1DataError('statement or database identity differs from the signed role')
        query = parse_sql(sql, stats[database].schema)
        bound, count = _int(upper), _int(truth)
        expected = pg if len(query.tables) == 1 else raw
        if (type(pg) is not int or pg < 0 or not _numeric(base) or base != expected
                or (raw is not None and not _numeric(raw)) or not 0 <= base <= bound or not 0 <= count <= bound):
            raise Gate1DataError('signed baseline or truth disagrees with the certified estimator policy')
        evidence[sid] = _Evidence(sid, database, sql, query, pg, raw, base, bound, count)
    if len(evidence) != db.execute('SELECT count(*) FROM estimates').fetchone()[0]:
        raise Gate1DataError('signed role is missing exact statement truth')
    return evidence


def _roots(db, evidence, manifest, role):
    logical, native, counts = defaultdict(list), defaultdict(dict), Counter()
    for database, uid, space, key, sid in db.execute(
            'SELECT database,root_uid,space,native_key,statement_id FROM members ORDER BY database,root_uid,space,ordinal'):
        if sid not in evidence or evidence[sid].database != database:
            raise Gate1DataError('signed root member does not identify a same-database statement')
        identity = database, uid
        if space == 'native' and isinstance(key, str) and key and key not in native[identity]:
            native[identity][key] = sid
        elif space == 'logical' and key is None:
            logical[identity].append(sid)
        else:
            raise Gate1DataError('signed root contains an invalid or duplicate native key')
        counts[space] += 1
    roots = []
    for database, uid, sid, key in db.execute('SELECT database,uid,statement_id,native_root_key FROM roots ORDER BY ordinal'):
        identity = database, uid
        attached_native, attached_logical = native.pop(identity, {}), logical.pop(identity, [])
        if attached_native.get(key) != sid or not attached_logical:
            raise Gate1DataError('signed query lacks complete native and logical evidence')
        roots.append(_Root(database, uid, sid, key, attached_native, tuple(attached_logical)))
    expected = manifest['role_counts'][role]
    if (native or logical or (len(roots), counts['logical'], counts['native'], len(evidence)) != (
            expected['roots'], expected['logical_member_occurrences'], expected['native_member_occurrences'],
            expected['unique_statements'])):
        raise Gate1DataError('signed role counts do not match the root and member vectors')
    return roots


@contextmanager
def _sealed_db(formal, manifest, certificate, name):
    key = certificate.with_name('key.pem')
    source = formal / name
    _private(key)
    _private(source)
    ciphertext = source.read_bytes()
    if sha256(ciphertext).hexdigest() != manifest['selected_artifact_sha256'][source.name]:
        raise Gate1DataError('authenticated role payload differs from the signed digest')
    clear = _openssl('cms', '-decrypt', '-binary', '-inform', 'DER', '-recip', str(certificate),
                     '-inkey', str(key), payload=ciphertext)
    with closing(sqlite3.connect(':memory:')) as db:
        if not hasattr(db, 'deserialize'):
            raise Gate1DataError('SQLite in-memory deserialization is required for the operator control workflow')
        db.deserialize(clear)
        del clear
        db.execute('PRAGMA query_only=ON')
        if db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
            raise Gate1DataError('authenticated role database failed integrity checks')
        yield db


def _read_controls(db, manifest, role, multitable):
    pos = tuple(sid for sid, in db.execute('SELECT statement_id FROM positive ORDER BY statement_id'))
    neg = tuple(ControlPair(*row) for row in db.execute(
        'SELECT left_id,right_id,mean_l1,truth_log_gap FROM negative ORDER BY left_id,right_id'))
    ends = {sid for pair in neg for sid in (pair.left_id, pair.right_id)}
    expected = manifest['hidden_control_counts'][role]
    if ((len(pos), len(neg), len(ends)) != (expected['positive_overestimate_subqueries'],
            expected['negative_collision_pairs'], expected['distinct_negative_subqueries'])
            or not (ends | set(pos)) <= multitable
            or any(pair.left_id == pair.right_id or not 0 <= pair.mean_l1 < 0.03
                   or not isfinite(pair.truth_log_gap) or not pair.truth_log_gap > log(10) for pair in neg)):
        raise Gate1DataError('authenticated control labels differ from their signed role scope')
    return ControlLabels(pos, neg)


def _controls(formal, manifest, certificate, support):
    with _sealed_db(formal, manifest, certificate, 'support_controls.sqlite.cms') as db:
        return _read_controls(db, manifest, 'support', {sid for sid, row in support.items() if row.table_count >= 2})


def load_fit_data(day1: Path, *, checkpoint: Path, operator_controls: bool = False,
                  operator_dir: Path | None = None) -> FitData:
    """Load support fitting inputs and weighted proper Golden representations only."""
    if type(operator_controls) is not bool:
        raise Gate1DataError('operator support control access requires a Boolean opt-in')
    day1 = Path(day1)
    formal, manifest, fingerprint, certificate = _manifest(day1, Path(checkpoint), operator_dir)
    stats = _stats(day1, manifest, ('hockey', 'imdb'))
    with _role_db(formal, manifest, 'support') as db:
        evidence = _evidence(db, stats, 'support')
        _roots(db, evidence, manifest, 'support')
    support = {}
    for sid, row in evidence.items():
        db_stats = stats[row.database]
        example = row.example(db_stats)
        layout, vector = aligned_price_features(row.query, example, bins=db_stats.bins, artifact_compat=True)
        record = make_subquery_record(sid, 0, row.query, true_cardinality=row.truth,
                                      aligned_feat_vec=vector, model_input=example, database=row.database)
        support[sid] = SupportRow(sid, row.database, record, example, layout, row.truth,
                                  row.baseline, row.raw_price, row.upper, row.width)
    with _role_db(formal, manifest, 'golden') as db:
        evidence = _evidence(db, stats, 'golden')
        roots = _roots(db, evidence, manifest, 'golden')
    counts = Counter()
    for root in roots:
        width = evidence[root.sid].width
        counts.update(sid for sid in set(root.logical) | set(root.native.values()) if evidence[sid].width < width)
    if not counts:
        raise Gate1DataError('signed Golden has no proper intermediate statements')
    ids = tuple(sorted(counts))
    examples = tuple(evidence[sid].example(stats[evidence[sid].database]) for sid in ids)
    labels = _controls(formal, manifest, certificate, support) if operator_controls else None
    return FitData(MappingProxyType(support), examples, ids, tuple(counts[sid] for sid in ids), labels, fingerprint)


def _audit(role, uid, kind, sql, root_key, native, evidence, *, allow_frozen=False):
    base = MappingProxyType({key: evidence[sid].baseline for key, sid in native.items()})
    item = AuditItem(uid, role, kind, sql, root_key,
                     MappingProxyType({key: evidence[sid].truth for key, sid in native.items()}), base, base,
                     MappingProxyType({key: evidence[sid].upper for key, sid in native.items()}))
    _prepare(item, allow_frozen=allow_frozen)
    return _AuditSource(item, MappingProxyType(native))


def _validation(db, manifest, roots, evidence, schema):
    by_sql = {row.sql: sid for sid, row in evidence.items()}
    by_uid = {root.uid: root for root in roots}
    vectors = defaultdict(dict)
    for kind, uid, key, base, candidate, bound, truth in db.execute(
            'SELECT kind,root_uid,native_key,baseline,candidate,upper_bound,count_decimal '
            'FROM val_audit_members JOIN val_audit_truth USING(kind,root_uid,native_key) ORDER BY native_key'):
        vectors[kind, uid][key] = base, candidate, _int(bound), _int(truth)
    if sum(map(len, vectors.values())) != db.execute('SELECT count(*) FROM val_audit_members').fetchone()[0]:
        raise Gate1DataError('signed validation is missing exact vector truth')
    items, parents, counts = [], [], Counter()
    fingerprints = {'root': sha256(), 'subquery': sha256()}
    for kind, uid, sql, root_key in db.execute('SELECT kind,root_uid,sql,native_root_key FROM val_audits ORDER BY rowid'):
        supplied = vectors.pop((kind, uid), {})
        if kind not in fingerprints or root_key not in supplied:
            raise Gate1DataError('signed validation lacks the native root estimate')
        native = {}
        for key, (base, candidate, bound, truth) in supplied.items():
            statement = sql if key == root_key else render_count_sql(parse_subquery(key, schema))
            sid = by_sql.get(statement)
            if sid is None or (base, candidate, bound, truth) != (
                    evidence[sid].baseline, evidence[sid].baseline, evidence[sid].upper, evidence[sid].truth):
                raise Gate1DataError('signed validation estimate does not resolve to its role statement')
            native[key] = sid
        if kind == 'root':
            if uid not in by_uid or by_uid[uid].native != native or by_uid[uid].native_root_key != root_key:
                raise Gate1DataError('signed parent validation order or native membership differs')
            parents.append(uid)
        source = _audit('val_judge', uid, kind, sql, root_key, native, evidence)
        serializable = asdict(_copy_item(source.item))
        fingerprints[kind].update((json.dumps(serializable, ensure_ascii=False, allow_nan=False,
                                             separators=(',', ':')) + '\n').encode())
        counts[kind] += 1
        items.append(source)
    expected = manifest['validation_inputs']
    if (vectors or parents != [root.uid for root in roots] or counts != {'root': len(roots), 'subquery': len(roots)}
            or len(roots) != expected['same_ordered_parent_roots']
            or fingerprints['root'].hexdigest() != expected['root_sha256']
            or fingerprints['subquery'].hexdigest() != expected['proper_subquery_sha256']):
        raise Gate1DataError('signed validation vectors do not match both ordered Day 1 digests')
    return tuple(items)


def load_judge_data(day1: Path, *, checkpoint: Path, operator_dir: Path | None = None) -> JudgeData:
    """Load private validation and Golden native vectors for the trusted judge."""
    day1 = Path(day1)
    formal, manifest, fingerprint, _ = _manifest(day1, Path(checkpoint), operator_dir)
    stats = _stats(day1, manifest, ('baseball', 'hockey', 'imdb'))
    sources, examples = {}, {}
    for role in ('val_judge', 'golden'):
        with _role_db(formal, manifest, role) as db:
            evidence = _evidence(db, stats, role)
            roots = _roots(db, evidence, manifest, role)
            if role == 'val_judge':
                groups = {'baseball': _validation(db, manifest, roots, evidence, stats['baseball'].schema)}
            else:
                groups = {database: tuple(_audit(role, root.uid, 'root', evidence[root.sid].sql,
                                                  root.native_root_key, root.native, evidence)
                                          for root in roots if root.database == database)
                          for database in _ROLE_DATABASES[role]}
                expected = manifest['golden_quota_counts']
                if (len(groups['hockey']), len(groups['imdb'])) != (expected['same_domain'], expected['cross_domain']):
                    raise Gate1DataError('signed Golden cohorts differ from the certified domain quotas')
        for database, group in groups.items():
            sources[role, database] = group
            for sid in {sid for source in group for sid in source.statement_by_native_key.values()}:
                if evidence[sid].width >= 2 and sid not in examples:
                    examples[sid] = evidence[sid].example(stats[database])
    return JudgeData(sources, examples, fingerprint)
