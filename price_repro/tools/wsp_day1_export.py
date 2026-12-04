"""Prepare private Day 1 role artifacts and authenticated frozen evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
from tempfile import TemporaryDirectory

from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.data import Example
from price.features import featurize
from price.sql import parse_sql
from price.stats import DatabaseStats
from wsp_card.adapters import aligned_price_features, price_pg_log_estimate
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.core.subquery_data import (
    filter_columns_signature, join_subgraph_signature, make_subquery_record, validation_controls,
)


_QUOTAS = {'support': 600, 'val_judge': 600, 'frozen_test': 600, 'golden_hockey': 500, 'golden_imdb': 200}
_PROTOCOL = 'shared PostgreSQL standalone Plan Rows for singletons; raw PRICE for joins; exact truth for evaluation'
_SPORT_STATES = {'prepared', 'native_numeric_rejected', 'logical_numeric_rejected'}


class ExportError(ValueError):
    """An export validation failure whose message contains no private evidence."""


@dataclass(frozen=True)
class Root:
    database: str
    uid: str
    sql: str
    native_root: str
    native: dict[str, str]
    logical: tuple[str, ...]


@dataclass(frozen=True)
class Estimate:
    truth: int
    pg: int
    raw_price: float | None
    upper: int
    effective: float | None

    @property
    def eligible(self):
        return self.effective is not None and 0 <= self.truth <= self.upper


def _sha256_file(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(path):
    if path.is_symlink() or not path.is_file():
        raise ExportError('missing or indirect prepared input')
    wal = path.with_name(path.name + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise ExportError('uncheckpointed SQLite journal cannot be attested by the main file')
    return _sha256_file(path)


@contextmanager
def _read_db(path):
    before = _snapshot(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        yield db, before
    if _snapshot(path) != before:
        raise ExportError('prepared source changed during the export')


def _decimal(value):
    if type(value) is int and value >= 0:
        return value
    if type(value) is str and value.isascii() and value.isdecimal():
        return int(value)
    raise ExportError('invalid exact cardinality or whole-table bound')


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _estimate(truth, pg, raw, upper, source_flag, singleton, *, stored_policy=None):
    truth, upper = _decimal(truth), _decimal(upper)
    if type(pg) is not int or pg < 0 or type(source_flag) is not int or source_flag not in (0, 1):
        raise ExportError('invalid prepared planner estimate or numeric gate')
    if truth > upper:
        raise ExportError('exact truth exceeds its certified whole-table bound')
    if raw is not None and not _number(raw):
        raise ExportError('prepared raw PRICE output is nonfinite')
    raw_valid = raw is not None and 0 <= raw <= upper
    chosen = pg if singleton else raw
    chosen_valid = chosen is not None and 0 <= chosen <= upper
    if stored_policy is None:
        if source_flag != raw_valid:
            raise ExportError('prepared raw PRICE validity flag differs from the stored vector')
    elif source_flag != chosen_valid or stored_policy != chosen:
        raise ExportError('prepared shared-PG policy disagrees with the recomputed vector')
    return Estimate(truth, pg, raw, upper, chosen if chosen_valid else None)


def _root(database, uid, region_sql, root_key, native_json, logical_json):
    native = json.loads(native_json)
    logical = json.loads(logical_json)
    if (not isinstance(uid, str) or not uid or not isinstance(region_sql, str) or not isinstance(native, dict)
            or native.get(root_key) != region_sql or not isinstance(logical, list) or not logical
            or not all(isinstance(key, str) and key and isinstance(sql, str) and sql
                       for key, sql in native.items())
            or not all(isinstance(sql, str) and sql for sql in logical) or len(logical) != len(set(logical))):
        raise ExportError('prepared role root lacks complete native and logical membership')
    return Root(database, uid, region_sql, root_key, native, tuple(logical))


def _read_sports(path, database, regions, expected_binding):
    with _read_db(path) as (db, digest):
        bindings = db.execute('SELECT value FROM binding').fetchall()
        if len(bindings) != 1 or json.loads(bindings[0][0]) != expected_binding:
            raise ExportError('Sports planner binding differs from verified source, snapshot or checkpoint')
        roots = defaultdict(list)
        for uid, region, sql, state, key, native, logical in db.execute(
                'SELECT uid,region,sql,status,root_key,native_json,logical_json FROM roots ORDER BY rowid'):
            if region in regions and state in _SPORT_STATES:
                roots[region].append(_root(database, uid, sql, key, native, logical))
        needed = {sql for collection in roots.values() for root in collection
                  for sql in (*root.native.values(), *root.logical)}
        estimates = {}
        raw_rows = db.execute('SELECT sql,truth,pg_rows,prediction,upper_bound,numeric_ok FROM predictions')
        for sql, truth, pg, raw, upper, ok in raw_rows:
            if sql in needed:
                estimates[sql] = _estimate(truth, pg, raw, upper, ok, len(parse_sql(sql).tables) == 1)
        if set(estimates) != needed:
            raise ExportError('Sports planner journal is missing member evidence')
    return roots, estimates, digest


def _read_imdb(path, receipt):
    if ('finetune-training candidate SQL only' not in receipt.get('scope', '')
            or receipt.get('status') != 'prospective_capacity_only'):
        raise ExportError('IMDB journal must be the nominated finetune-training candidate source')
    roots, estimates = [], {}
    with _read_db(path) as (db, digest):
        if digest != receipt.get('candidate_journal_sha256'):
            raise ExportError('IMDB candidate journal differs from its attested source')
        states = {}
        for uid, sql, state, key, native, logical, measured_q in db.execute(
                'SELECT root_id,sql,status,root_key,native_json,logical_json,live_original_q_error '
                'FROM roots ORDER BY source_line'):
            if not key or not native or not logical:
                continue
            roots.append(_root('imdb', uid, sql, key, native, logical))
            states[uid] = (state, measured_q)
        for sql, width, truth, pg, raw, effective, upper, ok in db.execute(
                'SELECT sql,width,truth,pg_rows,raw_price,policy_estimate,upper_bound,numeric_ok FROM predictions'):
            estimates[sql] = _estimate(truth, pg, raw, upper, ok, width == 1, stored_policy=effective)
        for root in roots:
            evidence = estimates.get(root.sql)
            _, q_error = states[root.uid]
            if evidence is None or (evidence.eligible and (
                    not _number(q_error) or not math.isclose(_q_error(evidence), q_error, rel_tol=1e-12))):
                raise ExportError('IMDB root Q-error does not match its bound baseline evidence')
    return roots, estimates, digest


def _q_error(evidence):
    quotient = max(1, evidence.effective) / max(1, evidence.truth)
    return max(quotient, 1 / quotient)


def _eligible(roots, estimates, band=None):
    accepted = []
    for root in roots:
        members = {sql for sql in (*root.native.values(), *root.logical)}
        if members - estimates.keys():
            raise ExportError('root is missing complete subquery evidence')
        if not all(estimates[sql].eligible for sql in members):
            continue
        if band is not None and not band[0] <= _q_error(estimates[root.sql]) <= band[1]:
            continue
        accepted.append(root)
    return accepted


def _band(receipt):
    low, high = receipt['p10'], receipt['p70']
    if not _number(low) or not _number(high) or not 1 <= low <= high:
        raise ExportError('invalid fixed Golden baseline Q-error interval')
    return low, high


def _rank(root, role, seed):
    return sha256(f'{seed}\x00{role}\x00{root.database}\x00{root.uid}'.encode()).digest(), root.uid


def _ranked(roots, role, limit, seed):
    if len({root.uid for root in roots}) != len(roots):
        raise ExportError(f'{role} contains duplicate prepared root identities')
    if len(roots) < limit:
        raise ExportError(f'{role} has {len(roots)} eligible roots and requires {limit}')
    return sorted(roots, key=lambda root: _rank(root, role, seed))


def _strict_json(pairs):
    item = dict(pairs)
    if len(item) != len(pairs):
        raise ExportError('duplicate field in the ordered val_judge input')
    return item


def _val_items(path, eligible_roots, limit, audit_receipt=None):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    items = []
    parents = []
    by_uid = {root.uid: root for root in eligible_roots}
    for line in payload.splitlines():
        item = AuditItem(**json.loads(line, object_pairs_hook=_strict_json))
        _prepare(item)
        parent = by_uid.get(item.uid)
        if parent is None or item.kind != 'subquery' or item.split != 'val_judge' or item.baseline != item.candidate:
            raise ExportError('val_judge item is not an eligible Baseball A baseline subquery')
        identity = _semantic_key(parse_sql(item.sql))
        if (len(parse_sql(item.sql).tables) >= len(parse_sql(parent.sql).tables)
                or not any(_semantic_key(parse_sql(sql)) == identity for sql in parent.logical)):
            raise ExportError('val_judge item is not a proper logical subquery of its selected parent')
        for native_key, value in item.baseline.items():
            if len(parse_subquery(native_key, None).tables) == 1 and not float(value).is_integer():
                raise ExportError('val_judge standalone singleton estimate is not a Plan Rows integer')
        items.append(item)
        parents.append(parent)
    if len(items) != limit or len({item.uid for item in items}) != limit:
        raise ExportError('val_judge audit input has incorrect count or duplicate parent roots')
    if audit_receipt is not None and (audit_receipt.get('input_sha256') != digest
            or audit_receipt.get('scope') != 'val_judge' or audit_receipt.get('status') != 'verified'
            or audit_receipt.get('server_version_num') != 130001):
        raise ExportError('val_judge audit receipt does not attest the ordered audit input')
    return parents, items, digest


def _root_items(path, parents, estimates, audit_receipt=None):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    items = [AuditItem(**json.loads(line, object_pairs_hook=_strict_json)) for line in payload.splitlines()]
    if [item.uid for item in items] != [root.uid for root in parents]:
        raise ExportError('parent and proper-subquery val_judge audit order differs')
    for item, root in zip(items, parents, strict=True):
        _prepare(item)
        if (item.kind != 'root' or item.split != 'val_judge' or item.sql != root.sql
                or item.root_key != root.native_root or set(item.baseline) != root.native.keys()):
            raise ExportError('parent val_judge audit input differs from the prepared root')
        for key, sql in root.native.items():
            evidence = estimates[sql]
            if (item.truth[key], item.baseline[key], item.candidate[key], item.upper_bounds[key]) != (
                    evidence.truth, evidence.effective, evidence.effective, evidence.upper):
                raise ExportError('parent val_judge vectors differ from attested estimates or truth')
    if audit_receipt is not None and (audit_receipt.get('input_sha256') != digest
            or audit_receipt.get('scope') != 'val_judge' or audit_receipt.get('status') != 'verified'
            or audit_receipt.get('server_version_num') != 130001):
        raise ExportError('val_judge root receipt does not attest the ordered parent input')
    return items, digest


def _statement_id(database, sql):
    return sha256(database.encode() + b'\0' + sql.encode()).hexdigest()


def _parse_cached(sql, parsed):
    if sql not in parsed:
        parsed[sql] = parse_sql(sql)
    return parsed[sql]


def _select_controlled(roots, role, limit, seed, estimates, stats):
    ranked = _ranked(roots, role, limit, seed)
    first_owner = {}
    for root in ranked:
        for sql in root.logical:
            first_owner.setdefault(sql, root)
    records, layouts, pg, logs, identities, statements = [], {}, {}, {}, {}, {}
    schema = stats.schema
    for sql, root in first_owner.items():
        query = parse_sql(sql, schema)
        if len(query.tables) < 2:
            continue
        evidence = estimates[sql]
        example = Example(featurize(stats, query, artifact_compat=True), evidence.pg)
        layout, vector = aligned_price_features(query, example, bins=stats.bins, artifact_compat=True)
        sid = _statement_id(root.database, sql)
        record = make_subquery_record(sid, 0, query, true_cardinality=evidence.truth,
                                      aligned_feat_vec=vector, model_input=example, database=root.database)
        records.append(record)
        layouts[record.uid], pg[record.uid] = layout, price_pg_log_estimate(example)
        logs[record.uid], identities[record.uid] = math.log(max(1, evidence.effective)), sid
        statements[record.uid] = sql
    controls = validation_controls(records, logs, alignment_layout_by_uid=layouts,
                                   pg_log_estimate_by_uid=pg, query_identity_by_uid=identities)

    chosen = {root.uid: root for root in ranked[:limit]}
    chosen_sql = {sql for root in chosen.values() for sql in root.logical}
    positive = controls.positive_overestimate_uids
    negative = controls.collision_pairs
    required_owners = {}
    # In every role, prefer the prespecified seeded order. Reserve witnesses
    # only when that order would leave a requested control class absent.
    if positive:
        existing = next((uid for uid in positive if statements[uid] in chosen_sql), positive[0])
        owner = first_owner[statements[existing]]
        required_owners[owner.uid] = owner
    if negative:
        existing = next((pair for pair in negative
                         if statements[pair.left_uid] in chosen_sql and statements[pair.right_uid] in chosen_sql),
                        negative[0])
        for uid in (existing.left_uid, existing.right_uid):
            owner = first_owner[statements[uid]]
            required_owners[owner.uid] = owner
    if len(required_owners) > limit:
        raise ExportError(f'{role} capacity cannot preserve the required control witnesses')
    for root in ranked:
        if len(required_owners) == limit:
            break
        required_owners.setdefault(root.uid, root)
    selected = [root for root in ranked if root.uid in required_owners]
    selected_sql = {sql for root in selected for sql in root.logical}
    labels = {
        'positive': [identities[uid] for uid in positive if statements[uid] in selected_sql],
        'negative': [(identities[pair.left_uid], identities[pair.right_uid], pair.mean_l1_distance, pair.true_log_gap)
                     for pair in negative if statements[pair.left_uid] in selected_sql
                     and statements[pair.right_uid] in selected_sql],
    }
    return selected, labels


def _check_isolation(roles, parsed):
    owners = {}
    signature_count = {}
    for role, roots in roles.items():
        signatures = set()
        for root in roots:
            query = _parse_cached(root.sql, parsed)
            root_members = {_parse_cached(sql, parsed) for sql in root.logical}
            if _semantic_key(query) not in {_semantic_key(child) for child in root_members}:
                raise ExportError('logical membership is missing its complete parent query')
            signatures.update(join_subgraph_signature(child, database=root.database) for child in root_members)
        for signature in signatures:
            if owners.setdefault(signature, role) != role:
                raise ExportError('database-namespaced logical subgraph crosses formal roles')
        signature_count[role] = len(signatures)
    return signature_count


_SCHEMA = '''
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE roots (
    ordinal INTEGER NOT NULL UNIQUE, database TEXT NOT NULL, uid TEXT NOT NULL,
    statement_id TEXT NOT NULL, native_root_key TEXT NOT NULL, PRIMARY KEY (database,uid)
);
CREATE TABLE members (
    database TEXT NOT NULL, root_uid TEXT NOT NULL, space TEXT NOT NULL, ordinal INTEGER NOT NULL,
    native_key TEXT, statement_id TEXT NOT NULL, join_subgraph_sig TEXT NOT NULL,
    filter_columns_sig TEXT NOT NULL, PRIMARY KEY (database,root_uid,space,ordinal)
);
CREATE TABLE estimates (
    statement_id TEXT PRIMARY KEY, database TEXT NOT NULL, sql TEXT NOT NULL, pg_plan_rows INTEGER NOT NULL,
    raw_price REAL, effective_estimate NOT NULL, whole_table_upper TEXT NOT NULL
);
CREATE TABLE exact_truth (statement_id TEXT PRIMARY KEY, count_decimal TEXT NOT NULL);
CREATE TABLE val_audits (
    kind TEXT NOT NULL, root_uid TEXT NOT NULL, sql TEXT NOT NULL, native_root_key TEXT NOT NULL,
    PRIMARY KEY (kind,root_uid)
);
CREATE TABLE val_audit_members (
    kind TEXT NOT NULL, root_uid TEXT NOT NULL, native_key TEXT NOT NULL, baseline NOT NULL,
    candidate NOT NULL, upper_bound TEXT NOT NULL, PRIMARY KEY (kind,root_uid,native_key)
);
CREATE TABLE val_audit_truth (
    kind TEXT NOT NULL, root_uid TEXT NOT NULL, native_key TEXT NOT NULL, count_decimal TEXT NOT NULL,
    PRIMARY KEY (kind,root_uid,native_key)
);
'''
_LABELS = '''
CREATE TABLE positive (statement_id TEXT PRIMARY KEY);
CREATE TABLE negative (left_id TEXT NOT NULL, right_id TEXT NOT NULL, mean_l1 REAL NOT NULL,
                       truth_log_gap REAL NOT NULL, PRIMARY KEY (left_id,right_id));
'''


def _label_tables(db, labels):
    db.executescript(_LABELS)
    db.executemany('INSERT INTO positive VALUES (?)', ((sid,) for sid in labels['positive']))
    db.executemany('INSERT INTO negative VALUES (?,?,?,?)', labels['negative'])


def _db_bytes(db):
    if hasattr(db, 'serialize'):
        return db.serialize()
    with TemporaryDirectory(prefix='wsp-sqlite-') as work:
        path = Path(work) / 'payload.sqlite'
        _write(path, b'')
        with closing(sqlite3.connect(path)) as temp:
            db.backup(temp)
        return path.read_bytes()


def _labels_db(labels):
    with closing(sqlite3.connect(':memory:')) as db:
        _label_tables(db, labels)
        db.commit()
        return _db_bytes(db)


def _role_db(role, roots, evidence_by_db, parsed, *, labels=None, val_items=()):
    counts = defaultdict(int)
    emitted = set()
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript(_SCHEMA)
        db.executemany('INSERT INTO metadata VALUES (?,?)', [('role', role), ('estimate_policy', _PROTOCOL)])
        for ordinal, root in enumerate(roots):
            database = root.database
            db.execute('INSERT INTO roots VALUES (?,?,?,?,?)', (ordinal, database, root.uid,
                       _statement_id(database, root.sql), root.native_root))
            for space, members in (('native', sorted(root.native.items())),
                                   ('logical', [(None, sql) for sql in root.logical])):
                for position, (native_key, sql) in enumerate(members):
                    query = _parse_cached(sql, parsed)
                    sid = _statement_id(database, sql)
                    db.execute('INSERT INTO members VALUES (?,?,?,?,?,?,?,?)', (
                        database, root.uid, space, position, native_key, sid,
                        join_subgraph_signature(query, database=database), filter_columns_signature(query),
                    ))
                    counts[space] += 1
                    if sid not in emitted:
                        evidence = evidence_by_db[database][sql]
                        if not evidence.eligible:
                            raise ExportError('an ineligible member reached a formal SQLite payload')
                        db.execute('INSERT INTO estimates VALUES (?,?,?,?,?,?,?)', (
                            sid, database, sql, evidence.pg, evidence.raw_price, evidence.effective, str(evidence.upper),
                        ))
                        db.execute('INSERT INTO exact_truth VALUES (?,?)', (sid, str(evidence.truth)))
                        emitted.add(sid)
        for item in val_items:
            db.execute('INSERT INTO val_audits VALUES (?,?,?,?)', (item.kind, item.uid, item.sql, item.root_key))
            for key in sorted(item.truth):
                db.execute('INSERT INTO val_audit_members VALUES (?,?,?,?,?,?)', (
                    item.kind, item.uid, key, item.baseline[key], item.candidate[key], str(item.upper_bounds[key]),
                ))
                db.execute('INSERT INTO val_audit_truth VALUES (?,?,?,?)', (item.kind, item.uid, key, str(item.truth[key])))
        if labels is not None:
            _label_tables(db, labels)
        db.commit()
        if db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
            raise ExportError('private SQLite output failed its integrity check')
        return _db_bytes(db), {'roots': len(roots), 'native_member_occurrences': counts['native'],
                               'logical_member_occurrences': counts['logical'], 'unique_statements': len(emitted)}


def _openssl(arguments, payload=None):
    result = subprocess.run(['openssl', *arguments], input=payload, capture_output=True, check=False)
    if result.returncode:
        raise ExportError('authenticated local OpenSSL operation failed')
    return result.stdout


def _private(path, is_directory=False):
    metadata = path.lstat()
    if ((not stat.S_ISDIR(metadata.st_mode) if is_directory else not stat.S_ISREG(metadata.st_mode))
            or metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) & 0o077):
        raise ExportError('operator seal requires owner-only regular key files and a private directory')


def _operator_key(directory):
    if not directory.exists():
        with TemporaryDirectory(prefix='.seal-key-', dir=directory.parent) as work:
            stage = Path(work) / 'keypair'
            stage.mkdir(mode=0o700)
            _openssl(['req', '-x509', '-newkey', 'rsa:3072', '-nodes', '-batch', '-days', '3650',
                      '-subj', '/CN=Surgeon WSP Day 1 operator seal/',
                      '-keyout', str(stage / 'key.pem'), '-out', str(stage / 'certificate.pem')])
            for name in ('key.pem', 'certificate.pem'):
                (stage / name).chmod(0o600)
            try:
                stage.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    _private(directory, is_directory=True)
    certificate, key = directory / 'certificate.pem', directory / 'key.pem'
    _private(certificate)
    _private(key)
    return certificate, key


def _seal(payload, certificate, key):
    sealed = _openssl(['cms', '-encrypt', '-binary', '-aes-256-gcm', '-outform', 'DER', str(certificate)], payload)
    recovered = _openssl(['cms', '-decrypt', '-binary', '-inform', 'DER', '-recip', str(certificate),
                          '-inkey', str(key)], sealed)
    if recovered != payload:
        raise ExportError('authenticated frozen artifact failed its in-memory verification')
    return sealed


def _write(path, payload):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _maybe_receipt(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def _verify_bytes(path, expected_digest):
    if _sha256_file(path) != expected_digest:
        raise ExportError('a nominated source no longer matches its attestation')


def _control_counts(labels):
    return {'positive_overestimate_subqueries': len(labels['positive']),
            'negative_collision_pairs': len(labels['negative']),
            'distinct_negative_subqueries': len({sid for row in labels['negative'] for sid in row[:2]})}


def run(day1, *, archive_b_source=False):
    base = day1.resolve(strict=True)
    output = base / 'formal'
    if output.exists() or output.is_symlink():
        raise ExportError('an immutable formal Day 1 bundle is already present')
    cap_path = base / 'pg' / 'shared-pg-singleton-capacity.json'
    sports = base / 'truth-sports'
    hockey_path, baseball_a_path, baseball_b_path = (sports / name for name in (
        'hockey-prepared.sqlite', 'baseball-prepared.sqlite', 'baseball-B-prepared.sqlite'))
    baseball_b_receipt_path = sports / 'baseball-B-qualification.json'
    imdb_receipt_path = base / 'truth-imdb' / 'shared-pg-native-capacity.json'
    imdb_path = base / 'truth-imdb' / 'shared-pg-native-candidates.sqlite'
    val_sub_path = base / 'pg' / 'formal-baseball-A-val-subquery-600-items.jsonl'
    val_root_path = base / 'pg' / 'formal-baseball-A-val-root-600-items.jsonl'
    capacity = json.loads(cap_path.read_bytes())
    baseball_b_receipt = json.loads(baseball_b_receipt_path.read_bytes())
    imdb_receipt = json.loads(imdb_receipt_path.read_bytes())
    preflight_path = base / 'pretrain-root-preflight.json'
    _verify_bytes(preflight_path, capacity['root_preflight_sha256'])
    preflight = json.loads(preflight_path.read_bytes())
    checkpoint = preflight['checkpoint_sha256']
    if any(value != checkpoint for value in (capacity['original_price_checkpoint_sha256'],
            baseball_b_receipt['checkpoint_sha256'], imdb_receipt['original_checkpoint_sha256'])):
        raise ExportError('prepared pools disagree on the frozen PRICE checkpoint')
    for database in ('hockey', 'baseball'):
        _verify_bytes(base / 'pg' / f'{database}-manifest.json', capacity[database]['planner_snapshot_manifest_sha256'])
        for name, digest in preflight[database]['statistics_sha256'].items():
            _verify_bytes(base / 'input' / database / name, digest)

    hockey_roots, hockey, hockey_digest = _read_sports(
        hockey_path, 'hockey', {'region', 'golden_structural_upper'}, capacity['hockey']['prepared_binding'])
    baseball_a_roots, baseball_a, a_digest = _read_sports(
        baseball_a_path, 'baseball', {'A'}, capacity['baseball']['prepared_binding'])
    baseball_b_roots, baseball_b, b_digest = _read_sports(
        baseball_b_path, 'baseball', {'B'}, capacity['baseball']['prepared_binding'])
    for path, digest in ((hockey_path, hockey_digest), (baseball_a_path, a_digest)):
        database = 'hockey' if path == hockey_path else 'baseball'
        attestations = capacity[database]['prepared_journal_artifacts']
        if not any(Path(name).name == path.name and receipt['sha256'] == digest
                   for name, receipt in attestations.items()):
            raise ExportError('Sports candidate journal does not match the audited capacity receipt')
    if (baseball_b_receipt['status'] != 'preseal_construction_qualified'
            or baseball_b_receipt['existing_baseball_A_preserved_sha256'] != a_digest
            or baseball_b_receipt['prepared_journal_sha256'].get(baseball_b_path.name) != b_digest
            or baseball_b_receipt['planner_snapshot_manifest_sha256'] != capacity['baseball']['planner_snapshot_manifest_sha256']):
        raise ExportError('Baseball B source attestation differs from the nominated immutable inputs')
    if any(baseball_a[sql] != baseball_b[sql] for sql in baseball_a.keys() & baseball_b.keys()):
        raise ExportError('Baseball candidate pools disagree on shared evidence')
    imdb_roots, imdb, imdb_digest = _read_imdb(imdb_path, imdb_receipt)
    evidence = {'hockey': hockey, 'baseball': baseball_a | baseball_b, 'imdb': imdb}

    a_eligible = _eligible(baseball_a_roots['A'], baseball_a)
    child_receipt = _maybe_receipt(base / 'pg' / 'formal-baseball-A-val-subquery-600-audit.json')
    root_receipt = _maybe_receipt(base / 'pg' / 'formal-baseball-A-val-root-600-audit.json')
    validation, val_child_items, val_child_digest = _val_items(val_sub_path, a_eligible, _QUOTAS['val_judge'], child_receipt)
    val_root_items, val_root_digest = _root_items(val_root_path, validation, baseball_a, root_receipt)
    sub_export = json.loads((base / 'pg' / 'formal-baseball-A-val-subquery-600-export.json').read_bytes())
    export_digest = sub_export.get('items_sha256') or sub_export.get('input_sha256')
    if export_digest != val_child_digest:
        raise ExportError('val_judge child audit input differs from its export receipt')
    seed = 42
    hockey_band = _band(capacity['root_interval_hockey_golden'])
    imdb_band = _band(imdb_receipt['original_fixed_q_interval'])
    support, development_labels = _select_controlled(
        _eligible(hockey_roots['region'], hockey), 'support', _QUOTAS['support'], seed, hockey,
        DatabaseStats.from_official(base / 'input' / 'hockey'))
    frozen, frozen_labels = _select_controlled(
        _eligible(baseball_b_roots['B'], baseball_b), 'frozen_test', _QUOTAS['frozen_test'], seed, baseball_b,
        DatabaseStats.from_official(base / 'input' / 'baseball'))
    golden_hockey = _ranked(_eligible(hockey_roots['golden_structural_upper'], hockey, hockey_band),
                           'golden_hockey', _QUOTAS['golden_hockey'], seed)[:_QUOTAS['golden_hockey']]
    golden_imdb = _ranked(_eligible(imdb_roots, imdb, imdb_band),
                         'golden_imdb', _QUOTAS['golden_imdb'], seed)[:_QUOTAS['golden_imdb']]
    roles = {'support': support, 'val_judge': validation, 'frozen_test': frozen, 'golden': golden_hockey + golden_imdb}
    parsed = {}
    signature_counts = _check_isolation(roles, parsed)

    certificate, key = _operator_key(base.parent / 'operator-seal')
    with TemporaryDirectory(prefix='.formal-stage-', dir=base) as staging:
        staging = Path(staging)
        artifacts, role_counts = {}, {}
        for role, roots in roles.items():
            payload, role_counts[role] = _role_db(
                role, roots, evidence, parsed, labels=frozen_labels if role == 'frozen_test' else None,
                val_items=(*val_child_items, *val_root_items) if role == 'val_judge' else (),
            )
            name = f'{role}.sqlite'
            if role == 'frozen_test':
                payload = _seal(payload, certificate, key)
                name += '.cms'
            _write(staging / name, payload)
            artifacts[name] = sha256(payload).hexdigest()
        dev_name = 'support_controls.sqlite.cms'
        dev_payload = _seal(_labels_db(development_labels), certificate, key)
        _write(staging / dev_name, dev_payload)
        artifacts[dev_name] = sha256(dev_payload).hexdigest()
        if archive_b_source:
            _verify_bytes(baseball_b_path, b_digest)
            name = 'baseball-B-prepared-source.sqlite.cms'
            payload = _seal(baseball_b_path.read_bytes(), certificate, key)
            _write(staging / name, payload)
            artifacts[name] = sha256(payload).hexdigest()
        receipt = {
            'schema': 1, 'status': 'formal_roles_frozen', 'estimate_policy': _PROTOCOL,
            'checkpoint_sha256': checkpoint,
            'role_counts': role_counts,
            'golden_quota_counts': {'same_domain': len(golden_hockey), 'cross_domain': len(golden_imdb)},
            'golden_baseline_q_error_bands': {'hockey': list(hockey_band), 'imdb_finetune_training': list(imdb_band)},
            'disjoint_logical_signature_counts': signature_counts,
            'hidden_control_counts': {'support': _control_counts(development_labels), 'frozen_test': _control_counts(frozen_labels)},
            'validation_inputs': {
                'proper_subquery_sha256': val_child_digest, 'root_sha256': val_root_digest,
                'same_ordered_parent_roots': len(validation),
                'child_audit_verified_at_freeze': child_receipt is not None,
                'root_audit_verified_at_freeze': root_receipt is not None,
            },
            'input_receipts': {
                'sports_capacity_sha256': _sha256_file(cap_path),
                'baseball_B_qualification_sha256': _sha256_file(baseball_b_receipt_path),
                'imdb_finetune_candidate_capacity_sha256': _sha256_file(imdb_receipt_path),
            },
            'source_journal_sha256': {'hockey': hockey_digest, 'baseball_A': a_digest,
                                      'baseball_B': b_digest, 'imdb_finetune_training': imdb_digest},
            'selected_artifact_sha256': artifacts,
            'frozen_seal': {'format': 'CMS AuthEnvelopedData DER', 'cipher': 'AES-256-GCM',
                            'recipient_certificate_sha256': _sha256_file(certificate),
                            'verified_plaintext_roundtrip_in_memory': True},
        }
        data = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
        _write(staging / 'manifest.json', data)
        _write(staging / 'manifest.sig', _openssl(['dgst', '-sha256', '-sign', str(key)], data))
        for name, digest in artifacts.items():
            _verify_bytes(staging / name, digest)
        staging.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day1', type=Path, default=Path('../.runtime/wsp-card/day1'))
    parser.add_argument('--archive-b-source', action='store_true', help='also seal the nominated whole B candidate journal')
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run(args.day1, archive_b_source=args.archive_b_source)
    except ExportError as error:
        parser.exit(1, f'Day 1 export rejected. {error}\n')
    except (OSError, KeyError, ValueError, TypeError, sqlite3.DatabaseError) as error:
        parser.exit(1, f'Day 1 export rejected. {type(error).__name__} in a private input or local dependency.\n')
    print(json.dumps({'status': receipt['status'], 'role_counts': receipt['role_counts'],
                      'manifest': str(args.day1 / 'formal' / 'manifest.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
