"""Preregister, generate and authenticate a new independent Baseball evaluation role."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import fcntl
from hashlib import sha256
import json
from math import isfinite, prod
import os
from pathlib import Path
import platform
import random
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.data import Example
from price.features import feature_token_keys, featurize
from price.sql import Column, Join, Predicate, Query, QueryError, parse_sql
from tools import wsp_day1_export as day1_export
from tools.wsp_prepare import estimate
from tools.wsp_truth import exact_count, load_snapshot, source_data
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql
from wsp_card.runs import gate1_data


TABLES = ('awardsshareplayers', 'batting', 'els_teamnames', 'pitching', 'teamsfranchises')
EDGES = (
    ('awardsshareplayers', 'playerid', 'batting', 'playerid'),
    ('awardsshareplayers', 'playerid', 'pitching', 'playerid'),
    ('batting', 'teamid', 'els_teamnames', 'teamid'),
    ('els_teamnames', 'franchid', 'teamsfranchises', 'id'),
)
# Endpoints are integer literals inside the released statistics domains. Each
# candidate has two primary filters and an additional filter on alternating rows.
FAMILIES = (
    (('batting', 'yearid', 1880, 2005), ('pitching', 'yearid', 1880, 2005)),
    (('batting', 'ab', 5, 400), ('pitching', 'so', 5, 160)),
    (('awardsshareplayers', 'pointswon', 1, 110), ('batting', 'yearid', 1880, 2005)),
    (('batting', 'yearid', 1880, 2005), ('pitching', 'so', 5, 160)),
)
EXTRAS = (('els_teamnames', 'id', 5, 300), ('batting', 'h', 2, 125))
QUOTA, CANDIDATES, CHUNK, BATCH = 600, 960, 12, 96
ROLE = 'frozen_test'
CIPHERTEXT = 'frozen_test.sqlite.cms'
ENGINE = '6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4'
_SOURCE = Path(__file__).resolve().parents[1]
_DEPENDENCIES = ('tools/wsp_day6_holdout.py', 'tools/wsp_day1_export.py', 'tools/wsp_prepare.py',
                 'tools/wsp_truth.py', 'wsp_card/core/subquery_data.py', 'wsp_card/core/pg_judge.py',
                 'wsp_card/runs/gate1_data.py', 'wsp_card/adapters/price_adapter.py',
                 'cardest_doctor/integration/audit_inputs.py', 'cardest_doctor/framework/pilot_client.py',
                 'price/stats.py', 'price/features.py', 'price/data.py', 'price/sql.py', 'price/workload.py',
                 'price/model.py', 'price/engine.py')


def _bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def _signed(directory, name, obj, key):
    payload = _bytes(obj)
    day1_export._write(directory / f'{name}.json', payload)
    sig = day1_export._openssl(['dgst', '-sha256', '-sign', str(key)], payload)
    day1_export._write(directory / f'{name}.sig', sig)
    return sha256(payload).hexdigest()


def _verified(directory, name, cert, expected=None):
    gate1_data._private(directory, directory=True)
    data, signature = directory / f'{name}.json', directory / f'{name}.sig'
    for path in (data, signature):
        gate1_data._private(path)
    payload = data.read_bytes()
    pin = sha256(payload).hexdigest()
    if expected is not None and pin != expected:
        raise ValueError('new holdout registration fingerprint mismatch')
    with TemporaryDirectory(prefix='wsp-holdout-signature-') as temp:
        public = Path(temp) / 'public.pem'
        public.write_bytes(day1_export._openssl(['x509', '-in', str(cert), '-pubkey', '-noout']))
        day1_export._openssl(['dgst', '-sha256', '-verify', str(public), '-signature', str(signature)], payload)
    return json.loads(payload, object_pairs_hook=gate1_data._object), pin


def _layout(day1):
    layout = gate1_data._read_json(day1 / 'pretrain-structural-capacity.json')['proposed_layout']['baseball']
    isolated = layout['golden_structural_upper']
    if (tuple(sorted(isolated['tables'])) != TABLES or isolated['roots_5_to_7'] != 0
            or set(TABLES) & (set(layout['A']['tables']) | set(layout['B']['tables']))):
        raise ValueError('source structure does not attest five unused Baseball tables')
    return layout


def _binding(day1, checkpoint, locked_files):
    _, signed, original, certificate = gate1_data._manifest(day1, checkpoint, None)
    capacity_file = day1 / 'pg/shared-pg-singleton-capacity.json'
    gate1_data._check(capacity_file, signed['input_receipts']['sports_capacity_sha256'])
    capacity = gate1_data._read_json(capacity_file)
    for path, pin in (
            ('pretrain-structural-capacity.json', capacity['structural_layout_sha256']),
            ('source-tables-verification.json', capacity['baseball']['source_table_receipt_sha256']),
            ('pg/baseball-manifest.json', capacity['baseball']['planner_snapshot_manifest_sha256'])):
        gate1_data._check(day1 / path, pin)
    _layout(day1)
    snapshot = gate1_data._read_json(day1 / 'source-tables-verification.json')['datasets']['baseball']
    deps = {name: day1_export._sha256_file(_SOURCE / name) for name in _DEPENDENCIES}
    inputs = {name: day1_export._sha256_file(day1 / name) for name in (
        'pretrain-structural-capacity.json', 'source-tables-verification.json', 'pg/baseball-manifest.json')}
    files = {}
    for name, supplied in sorted(locked_files.items()):
        path = Path(supplied).resolve(strict=True)
        files[name] = {'path': str(path), 'sha256': day1_export._sha256_file(path)}
    return {'original_roles_manifest_sha256': original, 'checkpoint_sha256': signed['checkpoint_sha256'],
            'source_receipts': inputs, 'source_csv': {t: snapshot[t]['sha256'] for t in TABLES},
            'method_files': deps, 'locked_files': files, 'runtime_versions': {
                'python': platform.python_version(), 'torch': str(torch.__version__),
                'sqlite': sqlite3.sqlite_version, 'numpy': np.__version__}}, certificate


def preregister(day1, output, checkpoint, *, locked_files, acceptance, deployment_sha256=ENGINE, seed):
    """Sign the sampling design and prior model/acceptance decisions before drawing any SQL."""
    day1, output, checkpoint = Path(day1).resolve(), Path(output).resolve(), Path(checkpoint).resolve()
    if (output.exists() or output.is_relative_to(day1) or deployment_sha256 != ENGINE or not acceptance
            or not locked_files or type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError('registration needs a fresh destination, locked evaluation, fixed seed and V7 engine')
    bindings, certificate = _binding(day1, checkpoint, locked_files)
    plan = {'schema': 1, 'status': 'preregistered', 'bindings': bindings, 'seed': seed,
            'engine_manifest_sha256': ENGINE, 'acceptance': acceptance,
            'sampling': {'database': 'baseball', 'tables': TABLES, 'edges': EDGES, 'predicate_families': FAMILIES,
                         'extra_predicates': EXTRAS, 'quota': QUOTA, 'maximum_draws': CANDIDATES,
                         'root_width': 5, 'generator': 'independent per-index SHA-256 seeded Python MT19937',
                         'selection': 'first 600 unique representable roots with bounded estimates and a distinct proper native child',
                         'estimates': 'shared standalone PG Plan Rows for singletons; raw official PRICE for joins',
                         'qualification': 'root and independent child coverage only; no Q-error or witness selection',
                         'standalone': 'widest first, canonical SQL tie break, unique and fully bound native vectors',
                         'truth': 'exact offline SQLite on verified official CSV rows', 'inference': 'PRICE CPU, 1 thread',
                         'controls': 'score standard validation_controls after sampling; missing classes fail diagnostic acceptance; seal and measure all arms',
                         'capacity_failure': 'stop below the paired quota; never reseed or substitute',
                         'infrastructure_failure': 'abort without a capacity verdict; same signed configuration may resume'}}
    output.mkdir(mode=0o700)
    return _signed(output, 'preregistration', plan, certificate.with_name('key.pem'))


def _read_lock(day1, output, checkpoint, pin):
    if not isinstance(pin, str) or len(pin) != 64:
        raise ValueError('an independently retained registration fingerprint is required')
    certificate = day1.parent / 'operator-seal/certificate.pem'
    registered, _ = _verified(output, 'preregistration', certificate, pin)
    files = {name: row['path'] for name, row in registered['bindings']['locked_files'].items()}
    live, certificate = _binding(day1, checkpoint, files)
    if (registered['bindings'] != live or registered['status'] != 'preregistered'
            or registered['engine_manifest_sha256'] != ENGINE):
        raise ValueError('registered source, method or approved model has changed')
    return registered, certificate


def _draw(index, seed, tables, edges, families, extras):
    """Pure generator, also used with an unrelated synthetic schema in tests."""
    token = sha256(f'wsp-day6-baseball-isolated-v1:{seed}:{index}'.encode()).digest()
    rng = random.Random(int.from_bytes(token, 'big'))
    specs = list(families[index % len(families)])
    if (index // len(families)) % 2:
        specs.append(extras[(index // (2 * len(families))) % len(extras)])
    filters = tuple(Predicate(Column(table, name), rng.choice(('<=', '>=')), rng.randint(low, high))
                    for table, name, low, high in specs)
    joins = tuple(Join(Column(t, c), Column(u, d)) for t, c, u, d in edges)
    return Query(tuple(tables), joins, filters)


def _native(client, sql, query, schema):
    root_key = None
    native = {}
    for key in client.discover(sql):
        child = parse_subquery(key, schema)
        if not set(child.tables) <= set(query.tables):
            raise ValueError('native discovery escaped the source relation set')
        if _semantic_key(child) == _semantic_key(query):
            if root_key is not None:
                raise QueryError('ambiguous planner root')
            root_key = key
            native[key] = sql
        else:
            native[key] = render_count_sql(child)
    if root_key is None:
        raise QueryError('missing planner root')
    return root_key, native


def _standalone(root, client, stats, selected, discoveries):
    candidates = [sql for sql in root.logical if 2 <= len(parse_sql(sql).tables) < len(parse_sql(root.sql).tables)]
    available = set(root.logical) | set(root.native.values())
    for sql in sorted(candidates, key=lambda s: (-len(parse_sql(s).tables), s)):
        query = parse_sql(sql, stats.schema)
        semantic = _semantic_key(query)
        if semantic in selected:
            continue
        if sql not in discoveries:
            try:
                discoveries[sql] = _native(client, sql, query, stats.schema)
            except QueryError:
                discoveries[sql] = None
        descriptor = discoveries[sql]
        if descriptor is not None and set(descriptor[1].values()) <= available:
            return sql, semantic, descriptor
    return None


def _add_evidence(roots, estimates, unencodable, client, truth, scales, stats, adapter):
    pending = sorted({sql for root in roots for sql in (*root.logical, *root.native.values())} - estimates.keys())
    for offset in range(0, len(pending), BATCH):
        rows = []
        for sql in pending[offset:offset+BATCH]:
            query = parse_sql(sql, stats.schema)
            width = len(query.tables)
            if width > 1:
                join_cols, _, _, filter_cols = feature_token_keys(query, artifact_compat=True)
                columns = [stats.columns.get(c.table, {}).get(c.name) for c in (*join_cols, *filter_cols)]
                edges = [tuple(sorted((j.left, j.right), key=lambda c: (c.table, c.name))) for j in query.joins]
                # Registered predicates are numeric ranges; their PRICE encoding and
                # every native equijoin need released histograms and fanouts.
                if any(c is None or not c.edges for c in columns) or any(edge not in stats.fanouts for edge in edges):
                    estimates[sql] = None
                    unencodable.add(sql)
                    continue
                features = featurize(stats, query, artifact_compat=True)
            exact = exact_count(truth, query, scales, 3.0)
            if exact is None:
                exact = exact_count(truth, query, scales, 120.0)
            if exact is None:
                raise RuntimeError('exact offline aggregation exceeded its time budget')
            pg = estimate(client.cursor, query)
            upper = prod(stats.sizes[table] for table in query.tables)
            if width == 1:
                estimates[sql] = day1_export._estimate(exact, pg, None, upper, 0, True)
            else:
                rows.append((sql, exact, Example(features, pg), upper))
        if rows:
            guesses = adapter.predict_cardinalities([row[2] for row in rows])
            for (sql, exact, example, upper), guess in zip(rows, guesses, strict=True):
                raw = float(guess)
                if not isfinite(raw):
                    estimates[sql] = None
                    continue
                estimates[sql] = day1_export._estimate(exact, example.pg_estimate, raw, upper,
                                                       int(0 <= raw <= upper), False)


def _audit_item(uid, sql, descriptor, estimates):
    key, native = descriptor
    truth = {k: estimates[s].truth for k, s in native.items()}
    base = {k: estimates[s].effective for k, s in native.items()}
    upper = {k: estimates[s].upper for k, s in native.items()}
    return AuditItem(uid, ROLE, 'subquery', sql, key, truth, base, base, upper)


def _select(queries, *, quota, client, truth, scales, stats, adapter):
    selected, parents, children, seen_children = set(), [], [], set()
    estimates, unencodable, discoveries, counts = {}, set(), {}, Counter()
    for start in range(0, len(queries), CHUNK):
        batch = []
        for query in queries[start:start+CHUNK]:
            counts['buffered_draws'] += 1
            identity = _semantic_key(query)
            if identity in selected:
                batch.append(('duplicate_root', None))
                continue
            selected.add(identity)
            logical = tuple(render_count_sql(q) for q in connected_subqueries(query))
            sql = logical[-1]
            try:
                root_key, native = _native(client, sql, parse_sql(sql, stats.schema), stats.schema)
            except QueryError:
                batch.append(('unsupported_native', None))
                continue
            uid = day1_export._statement_id('baseball', sql)
            batch.append((None, day1_export.Root('baseball', uid, sql, root_key, native, logical)))
        _add_evidence([root for _, root in batch if root is not None], estimates, unencodable,
                      client, truth, scales, stats, adapter)
        for rejection, root in batch:
            counts['examined'] += 1
            if rejection:
                counts[rejection] += 1
                continue
            members = set(root.logical) | set(root.native.values())
            if members & unencodable:
                counts['unsupported_features'] += 1
                continue
            if any(estimates[s] is None or not estimates[s].eligible for s in members):
                counts['ineligible_estimates'] += 1
                continue
            child = _standalone(root, client, stats, seen_children, discoveries)
            if child is None:
                counts['no_distinct_native_child'] += 1
                continue
            sql, semantic, desc = child
            seen_children.add(semantic)
            parents.append(root)
            children.append(_audit_item(root.uid, sql, desc, estimates))
            if len(parents) == quota:
                break
        if len(parents) == quota:
            break
        if (start + CHUNK) % 60 == 0:
            print(json.dumps({'phase': 'qualifying', 'examined': counts['examined'], 'eligible': len(parents)}), flush=True)
    return parents, children, estimates, dict(counts)


def export(day1, output, checkpoint, *, expected_lock_sha256, open_client, device='cpu'):
    """Generate the first registered cohort in memory and publish only a signed encrypted role."""
    day1, output, checkpoint = Path(day1).resolve(), Path(output).resolve(), Path(checkpoint).resolve()
    if device != 'cpu':
        raise ValueError('preregistered baseline inference uses CPU')
    plan, certificate = _read_lock(day1, output, checkpoint, expected_lock_sha256)
    key = certificate.with_name('key.pem')
    if any((output / name).exists() for name in ('formal', 'unqualified')):
        raise FileExistsError('registration already has a terminal outcome')
    gate1_data._private(key)
    lock_path = output / 'generation.lock'
    with os.fdopen(os.open(lock_path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((output / name).exists() for name in ('formal', 'unqualified')):
            raise FileExistsError('registration already has a terminal outcome')
        try:
            return _export(day1, output, checkpoint, expected_lock_sha256, open_client, plan, certificate, key, device)
        except Exception as exc:
            # Preserve the reason class without exposing a planner message or private SQL.
            raise RuntimeError(f'registered generation interrupted ({type(exc).__name__}); the same lock may resume') from None


def _export(day1, output, checkpoint, expected_lock_sha256, open_client, plan, certificate, key, device):
    _, original, _, _ = gate1_data._manifest(day1, checkpoint, None)
    stats = gate1_data._stats(day1, original, ('baseball',))['baseball']
    verified = gate1_data._read_json(day1 / 'source-tables-verification.json')['datasets']['baseball']
    if any(verified[t]['rows'] != stats.sizes[t] for t in TABLES):
        raise ValueError('source and official statistics disagree on whole-table sizes')
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    if not all(hasattr(sqlite3.Connection, method) for method in ('serialize', 'deserialize')):
        raise ValueError('in-memory SQLite role serialization and deserialization are required')
    with open_client('baseball') as client, closing(sqlite3.connect(':memory:')) as truth:
        truth.execute('PRAGMA temp_store=MEMORY')
        if client.deployment.get('deployment_manifest_sha256') != plan['engine_manifest_sha256']:
            raise ValueError('generation requires the preregistered native judge')
        marker = output / 'generation-started.json'
        if marker.exists():
            gate1_data._private(marker)
            if gate1_data._read_json(marker) != {'preregistration_sha256': expected_lock_sha256}:
                raise ValueError('generation marker belongs to another registration')
        else:
            day1_export._write(marker, _bytes({'preregistration_sha256': expected_lock_sha256}))
        queries = [_draw(i, plan['seed'], TABLES, EDGES, FAMILIES, EXTRAS) for i in range(CANDIDATES)]
        sources = source_data(day1 / 'source-tables/baseball', [SimpleNamespace(query=q) for q in queries], stats, verified)
        load_snapshot(truth, sources)
        scales = sources[2]
        del sources
        parents, children, estimates, counts = _select(queries, quota=QUOTA, client=client, truth=truth,
                                                       scales=scales, stats=stats, adapter=adapter)
    complete = len(parents) == len(children) == QUOTA
    outcome = {'status': 'qualified' if complete else 'insufficient_capacity', 'selection_counts': counts,
               'eligible_roots': len(parents), 'distinct_standalone': len(children), 'metric_coverage_complete': complete,
               'preregistration_sha256': expected_lock_sha256}
    if not complete:
        outcome.update(diagnostic_complete=None, missing_diagnostic_classes=None, controls=None)
        with TemporaryDirectory(prefix='.qualification-', dir=output) as work:
            stage = Path(work) / 'unqualified'
            stage.mkdir(mode=0o700)
            _signed(stage, 'qualification', outcome, key)
            stage.rename(output / 'unqualified')
        return outcome
    # The established control labeller is called only after the cohort is closed.
    # Its requested size equals the entire input; witness ownership cannot replace a row.
    labelled, labels = day1_export._select_controlled(parents, ROLE, QUOTA, plan['seed'], estimates, stats)
    if {root.uid for root in labelled} != {root.uid for root in parents}:
        raise RuntimeError('diagnostic labelling changed the selected parent cohort')
    witnesses = day1_export._control_counts(labels)
    missing = _missing_classes(witnesses)
    outcome.update(controls=witnesses, diagnostic_complete=not missing, missing_diagnostic_classes=missing)
    _read_lock(day1, output, checkpoint, expected_lock_sha256)
    clear, row_counts = day1_export._role_db(ROLE, parents, {'baseball': estimates}, {}, labels=labels, val_items=children)
    cipher = day1_export._seal(clear, certificate, key)
    del clear
    manifest = {'schema': 1, 'status': 'independent_role_frozen', 'estimate_policy': day1_export._PROTOCOL,
                'source_registration_sha256': expected_lock_sha256, 'checkpoint_sha256': plan['bindings']['checkpoint_sha256'],
                'role_counts': {ROLE: row_counts}, 'standalone_subqueries': len(children), 'selection_counts': counts,
                'diagnostic_complete': not missing, 'missing_diagnostic_classes': missing,
                'hidden_control_counts': {ROLE: witnesses}, 'selected_artifact_sha256': {CIPHERTEXT: sha256(cipher).hexdigest()},
                'frozen_seal': {'format': 'CMS AuthEnvelopedData DER', 'cipher': 'AES-256-GCM',
                                'recipient_certificate_sha256': day1_export._sha256_file(certificate),
                                'verified_plaintext_roundtrip_in_memory': True}}
    with TemporaryDirectory(prefix='.publish-', dir=output) as work:
        stage = Path(work) / 'formal'
        stage.mkdir(mode=0o700)
        day1_export._write(stage / CIPHERTEXT, cipher)
        fingerprint = _signed(stage, 'manifest', manifest, key)
        _verified(stage, 'manifest', certificate, fingerprint)
        gate1_data._check(stage / CIPHERTEXT, manifest['selected_artifact_sha256'][CIPHERTEXT])
        outcome['manifest_sha256'] = fingerprint
        _signed(stage, 'qualification', outcome, key)
        stage.rename(output / 'formal')
    return outcome


def _missing_classes(counts):
    if (any(type(v) is not int or v < 0 for v in counts.values())
            or bool(counts['negative_collision_pairs']) != bool(counts['distinct_negative_subqueries'])):
        raise ValueError('invalid signed diagnostic counts')
    return [label for label, count in (('positive', counts['positive_overestimate_subqueries']),
                                       ('negative', counts['negative_collision_pairs'])) if count == 0]


def verify_export(day1, output, checkpoint, expected_lock_sha256):
    """Authenticate an independent role without decrypting it or inspecting old frozen payloads."""
    day1, output, checkpoint = Path(day1).resolve(), Path(output).resolve(), Path(checkpoint).resolve()
    plan, cert = _read_lock(day1, output, checkpoint, expected_lock_sha256)
    if (output / 'unqualified').exists():
        raise ValueError('new cohort failed registered qualification')
    formal = output / 'formal'
    outcome, _ = _verified(formal, 'qualification', cert)
    if outcome.get('status') != 'qualified' or outcome.get('preregistration_sha256') != expected_lock_sha256:
        raise ValueError('new cohort failed registered qualification')
    manifest, fingerprint = _verified(formal, 'manifest', cert, outcome['manifest_sha256'])
    seal = manifest['frozen_seal']
    witnesses = manifest['hidden_control_counts'][ROLE]
    missing = _missing_classes(witnesses)
    diagnosis_complete = not missing
    if (manifest['schema'] != 1 or manifest['status'] != 'independent_role_frozen'
            or manifest['source_registration_sha256'] != expected_lock_sha256
            or (seal['format'], seal['cipher'], seal['verified_plaintext_roundtrip_in_memory']) !=
            ('CMS AuthEnvelopedData DER', 'AES-256-GCM', True)
            or not (outcome['eligible_roots'] == outcome['distinct_standalone'] == QUOTA)
            or outcome['metric_coverage_complete'] is not True or outcome['controls'] != witnesses
            or not (manifest['missing_diagnostic_classes'] == outcome['missing_diagnostic_classes'] == missing)
            or manifest['diagnostic_complete'] is not diagnosis_complete or outcome['diagnostic_complete'] is not diagnosis_complete
            or manifest['checkpoint_sha256'] != plan['bindings']['checkpoint_sha256']
            or manifest['estimate_policy'] != day1_export._PROTOCOL or manifest['role_counts'][ROLE]['roots'] != QUOTA
            or manifest['standalone_subqueries'] != QUOTA or manifest['frozen_seal']['recipient_certificate_sha256']
            != day1_export._sha256_file(cert) or set(manifest['selected_artifact_sha256']) != {CIPHERTEXT}):
        raise ValueError('independent role does not match registered source, quota or signer')
    gate1_data._private(formal / CIPHERTEXT)
    gate1_data._check(formal / CIPHERTEXT, manifest['selected_artifact_sha256'][CIPHERTEXT])
    return formal, manifest, fingerprint, cert


def read_standalone(db, roots, evidence, schema):
    """Reconstruct fully signed frozen child vectors, preserving the selected parent order."""
    by_sql = {e.sql: sid for sid, e in evidence.items()}
    counts = [db.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in ('val_audit_members', 'val_audit_truth')]
    vectors = {}
    for kind, uid, key, base, candidate, upper, truth in db.execute(
            'SELECT kind,root_uid,native_key,baseline,candidate,upper_bound,count_decimal '
            'FROM val_audit_members JOIN val_audit_truth USING(kind,root_uid,native_key)'):
        if kind != 'subquery':
            raise ValueError('unexpected independent audit kind')
        vectors.setdefault(uid, {})[key] = base, candidate, gate1_data._int(upper), gate1_data._int(truth)
    if counts != [sum(map(len, vectors.values()))] * 2:
        raise ValueError('incomplete independent child native truth')
    rows = list(db.execute('SELECT kind,root_uid,sql,native_root_key FROM val_audits ORDER BY rowid'))
    sources, seen = [], set()
    for root, (kind, uid, sql, key) in zip(roots, rows, strict=True):
        sid = by_sql[sql]
        child = evidence[sid]
        identity = _semantic_key(child.query)
        if (uid != root.uid or kind != 'subquery' or sid not in root.logical or identity in seen
                or not 2 <= child.width < evidence[root.sid].width):
            raise ValueError('invalid ordered proper independent subquery')
        native = {}
        for k, vector in vectors.pop(uid, {}).items():
            member = sid if k == key else by_sql[render_count_sql(parse_subquery(k, schema))]
            row = evidence[member]
            if vector != (row.baseline, row.baseline, row.upper, row.truth):
                raise ValueError('standalone native evidence differs from signed frozen statements')
            native[k] = member
        sources.append(gate1_data._audit(ROLE, uid, kind, sql, key, native, evidence, allow_frozen=True))
        seen.add(identity)
    if vectors:
        raise ValueError('standalone native vectors contain extra parents')
    return tuple(sources)


def verify_preparation(output, prepared, checkpoint, day1, expected_lock_sha256):
    """Bind the operator's exact preparation and rehearsal to the independent registration."""
    registration, _ = _read_lock(Path(day1), Path(output), Path(checkpoint), expected_lock_sha256)
    files = registration['bindings']['locked_files']
    for name in ('precommit', 'rehearsal'):
        path = (Path(prepared) / f'{name}.json').resolve(strict=True)
        if files[name] != {'path': str(path), 'sha256': day1_export._sha256_file(path)}:
            raise ValueError('independent registration belongs to a different preparation or rehearsal')


def _prepared(prepared):
    from wsp_card.runs.gate3_run_final import _complete, _verified_plan
    prepared = Path(prepared).resolve(strict=True)
    precommit = prepared / 'precommit.json'
    rehearsal = prepared / 'rehearsal.json'
    for path in (precommit, rehearsal):
        gate1_data._private(path)
    info = gate1_data._read_json(precommit)
    args = SimpleNamespace(**{k: Path(v) for k, v in info['inputs'].items()}, output=prepared,
                           device=info['device'], batch_size=info['batch_size'], timeout_ms=info['timeout_ms'])
    info = _verified_plan(args)
    audited = gate1_data._read_json(rehearsal)
    if (not getattr(args, 'new_holdout', None) or not info.get('acceptance') or audited['status'] != 'rehearsed'
            or audited['precommit_sha256'] != day1_export._sha256_file(precommit)
            or set(audited['arms']) != set(info['arms']) or set(audited['lambda_sweep']) != set(info['lambda_sweep'])
            or not _complete(audited['arms'], audited['lambda_sweep'])):
        raise ValueError('a complete matching registered development rehearsal is required')
    files = {'precommit': precommit, 'rehearsal': rehearsal}
    for group in ('arms', 'lambda_sweep'):
        for name, artifact in info[group].items():
            path = (prepared / artifact['file']).resolve(strict=True)
            gate1_data._check(path, artifact['sha256'])
            files[f'{group}/{name}'] = path
    return args, files, info['acceptance']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--export', action='store_true')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--expected-lock')
    cli = parser.parse_args()
    args, files, acceptance = _prepared(cli.prepared)
    if cli.register:
        if cli.seed is None or cli.expected_lock is not None:
            parser.error('registration requires --seed')
        if cli.seed != acceptance.get('sampling_seed'):
            parser.error('registration seed must match the prepared experiment')
        pin = preregister(args.day1, args.new_holdout, args.checkpoint, locked_files=files,
                          acceptance=acceptance, seed=cli.seed)
        result = {'status': 'preregistered', 'preregistration_sha256': pin}
    else:
        if not cli.expected_lock or cli.seed is not None:
            parser.error('export requires --expected-lock')
        from wsp_card.runs.gate3_run_final import _native_inputs
        verify_preparation(args.new_holdout, args.output, args.checkpoint, args.day1, cli.expected_lock)
        result = export(args.day1, args.new_holdout, args.checkpoint, expected_lock_sha256=cli.expected_lock,
                        open_client=_native_inputs(args))
    print(json.dumps(result, sort_keys=True), flush=True)
    return int(result['status'] == 'insufficient_capacity')


if __name__ == '__main__':
    raise SystemExit(main())
