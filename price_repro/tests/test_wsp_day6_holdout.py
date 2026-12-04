"""Development-only synthetic tables, planner and model; no historical sports rows."""
from contextlib import closing, contextmanager
from hashlib import sha256
import sqlite3

import pytest

from price.sql import Column, Predicate, Query, parse_sql
from price.stats import DatabaseStats
from tools import wsp_day6_holdout as h
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql
from wsp_card.runs import gate1_data


TABLES = ('oak', 'pine', 'ash', 'elm', 'fir')
EDGES = (('oak', 'k', 'pine', 'k'), ('pine', 'k', 'ash', 'k'),
         ('pine', 'club', 'elm', 'club'), ('elm', 'area', 'fir', 'area'))
FAMILIES = ((('oak', 'v', 1, 7), ('ash', 'v', 1, 7)),)
EXTRAS = (('pine', 'v', 1, 7),)


class Planner:
    cursor = None
    deployment = {'deployment_manifest_sha256': h.ENGINE}

    def discover(self, sql):
        return [render_count_sql(q) for q in connected_subqueries(parse_sql(sql))]


class Model:
    def predict_cardinalities(self, examples):
        return [3.0] * len(examples)


def _fixture(tmp_path, monkeypatch):
    day1 = tmp_path / 'original'
    src = day1 / 'source-tables/baseball'
    src.mkdir(parents=True)
    rows = 'k|club|area|v\n' + ''.join(f'{i % 4}|{i % 3}|{i % 3}|{i}\n' for i in range(8))
    verified = {}
    for name in TABLES:
        (src / f'{name}.csv').write_text(rows)
        verified[name] = {'sha256': sha256(rows.encode()).hexdigest(), 'rows': 8}
    (day1 / 'source-tables-verification.json').write_bytes(h._bytes({'datasets': {'baseball': verified}}))
    checkpoint = tmp_path / 'weights'
    checkpoint.write_bytes(b'synthetic')
    cert, _ = h.day1_export._operator_key(tmp_path / 'operator-seal')
    manifest = {'checkpoint_sha256': h.day1_export._sha256_file(checkpoint)}
    monkeypatch.setattr(h.gate1_data, '_manifest', lambda *a: (None, manifest, 'old', cert))
    monkeypatch.setattr(h, '_layout', lambda p: None)
    (day1 / 'pretrain-structural-capacity.json').write_bytes(b'fixture')
    (day1 / 'pg').mkdir()
    (day1 / 'pg/baseball-manifest.json').write_bytes(b'fixture')
    digest = h.day1_export._sha256_file
    caps = day1 / 'pg/shared-pg-singleton-capacity.json'
    caps.write_bytes(h._bytes({'structural_layout_sha256': digest(day1 / 'pretrain-structural-capacity.json'),
                               'baseball': {'source_table_receipt_sha256': digest(day1 / 'source-tables-verification.json'),
                                            'planner_snapshot_manifest_sha256': digest(day1 / 'pg/baseball-manifest.json')}}))
    manifest['input_receipts'] = {'sports_capacity_sha256': digest(caps)}
    q = parse_sql('SELECT * FROM oak,pine,ash,elm,fir WHERE oak.k=pine.k AND pine.k=ash.k AND '
                  'pine.club=elm.club AND elm.area=fir.area AND oak.v<=5 AND ash.v>=1 AND pine.v>=1')
    from price.stats import ColumnStats
    colstats = ColumnStats([0.0, 4.0, 8.0], [4.0, 4.0], 8)
    cols = {t: {c: colstats for c in ('k', 'club', 'area', 'v')} for t in TABLES}
    joins = {tuple(sorted((j.left, j.right), key=lambda c: (c.table, c.name))): ([2, 2], [2, 2])
             for child in connected_subqueries(q) for j in child.joins}
    stats = DatabaseStats(2, {t: 8 for t in TABLES}, cols, joins)
    monkeypatch.setattr(h.gate1_data, '_stats', lambda *a: {'baseball': stats})
    monkeypatch.setattr(h.PRICEAdapter, 'from_checkpoint', lambda *args, **kwargs: Model())
    monkeypatch.setattr(h, 'estimate', lambda *a: 1)
    for name, value in [('TABLES', TABLES), ('EDGES', EDGES), ('FAMILIES', FAMILIES), ('EXTRAS', EXTRAS),
                        ('QUOTA', 3), ('CANDIDATES', 10)]:
        monkeypatch.setattr(h, name, value)
    @contextmanager
    def open_client(database):
        assert database == 'baseball'
        yield Planner()
    return day1, checkpoint, stats, open_client


def test_registered_sampling_has_no_model_or_truth_dependency():
    first = [h._draw(i, 2026, TABLES, EDGES, FAMILIES, EXTRAS) for i in range(12)]
    assert first == [h._draw(i, 2026, TABLES, EDGES, FAMILIES, EXTRAS) for i in range(12)]
    assert first != [h._draw(i, 2027, TABLES, EDGES, FAMILIES, EXTRAS) for i in range(12)]
    assert all(set(q.tables) == set(TABLES) and len(q.joins) == 4 for q in first)


def test_lock_authentication_and_capacity_failure_are_terminal(tmp_path, monkeypatch):
    day1, ckpt, _, open_client = _fixture(tmp_path, monkeypatch)
    output = tmp_path / 'fresh'
    monkeypatch.setattr(h, 'CANDIDATES', 2)
    pins = {'precommit': tmp_path / 'precommit'}
    pins['precommit'].write_bytes(b'fixed model decisions')
    lock = h.preregister(day1, output, ckpt, locked_files=pins, acceptance={'p99': 'decrease'}, seed=2026)
    assert not (output / 'generation-started.json').exists()
    with pytest.raises(ValueError, match='fingerprint'):
        h.export(day1, output, ckpt, expected_lock_sha256='0'*64, open_client=open_client)
    pins['precommit'].write_bytes(b'altered')
    with pytest.raises(ValueError, match='has changed'):
        h.export(day1, output, ckpt, expected_lock_sha256=lock, open_client=open_client)
    pins['precommit'].write_bytes(b'fixed model decisions')
    outcome = h.export(day1, output, ckpt, expected_lock_sha256=lock, open_client=open_client)
    assert outcome['status'] == 'insufficient_capacity' and outcome['eligible_roots'] == 2
    assert outcome['metric_coverage_complete'] is False and outcome['diagnostic_complete'] is None
    assert outcome['controls'] is None and outcome['missing_diagnostic_classes'] is None
    with pytest.raises(FileExistsError, match='terminal'):
        h.export(day1, output, ckpt, expected_lock_sha256=lock, open_client=open_client)
    assert not (output / 'formal').exists()


def test_encrypted_independent_role_rebinds_distinct_native_children(tmp_path, monkeypatch):
    day1, ckpt, stats, opener = _fixture(tmp_path, monkeypatch)
    # The released encoder omits filters on join columns. The synthetic planner
    # returns the same estimate for each query. Moving the key threshold beyond
    # all values creates a real collision witness with zero exact rows.
    draw = h._draw
    def collision_draw(i, seed, tables, edges, families, extras):
        query = draw(i, seed, tables, edges, families, extras)
        return Query(query.tables, query.joins, (Predicate(Column('oak', 'k'), '>=', (0, 2, 4)[i % 3]),))
    monkeypatch.setattr(h, '_draw', collision_draw)
    monkeypatch.setattr(Model, 'predict_cardinalities',
                        lambda self, xs: [500.0 if len(x.features[2]) == 5 else 3.0 for x in xs])
    output = tmp_path / 'fresh'
    pin = h.preregister(day1, output, ckpt, locked_files={'synthetic_arm': ckpt}, acceptance={'p99': 'decrease'}, seed=10)
    result = h.export(day1, output, ckpt, expected_lock_sha256=pin, open_client=opener)
    assert result['status'] == 'qualified' and result['distinct_standalone'] == 3
    assert result['diagnostic_complete'] is True and result['missing_diagnostic_classes'] == []
    assert result['controls']['positive_overestimate_subqueries'] >= 1
    assert result['controls']['negative_collision_pairs'] >= 1
    formal, manifest, fingerprint, cert = h.verify_export(day1, output, ckpt, pin)
    assert result['manifest_sha256'] == fingerprint
    assert b'SELECT COUNT' not in (formal / h.CIPHERTEXT).read_bytes()
    with gate1_data._sealed_db(formal, manifest, cert, h.CIPHERTEXT) as db:
        evidence = gate1_data._evidence(db, {'baseball': stats}, h.ROLE)
        roots = gate1_data._roots(db, evidence, manifest, h.ROLE)
        children = h.read_standalone(db, roots, evidence, stats.schema)
        assert [c.item.uid for c in children] == [r.uid for r in roots]
        assert len({c.item.sql for c in children}) == len(roots)
        for item in children:
            assert item.item.split == h.ROLE and len(tuple(item.statement_by_native_key)) > 1
        with closing(sqlite3.connect(':memory:')) as damaged:
            damaged.deserialize(db.serialize())
            damaged.execute('UPDATE val_audit_members SET baseline=999999')
            with pytest.raises(ValueError, match='differs'):
                h.read_standalone(damaged, roots, evidence, stats.schema)


@pytest.mark.parametrize('operation', ['estimate', 'featurize', 'exact_count'])
def test_infrastructure_retry_preserves_registration_and_keeps_private_sql_out_of_errors(tmp_path, monkeypatch, operation):
    day1, ckpt, _, opener = _fixture(tmp_path, monkeypatch)
    output = tmp_path / 'fresh'
    pin = h.preregister(day1, output, ckpt, locked_files={'test': ckpt}, acceptance={'p99': 'decrease'}, seed=3)
    good = getattr(h, operation)

    def unavailable(*args, **kwargs):
        raise ValueError('sensitive synthetic SQL')

    monkeypatch.setattr(h, operation, unavailable)
    with pytest.raises(RuntimeError, match='same lock may resume') as caught:
        h.export(day1, output, ckpt, expected_lock_sha256=pin, open_client=opener)
    assert 'sensitive' not in str(caught.value) and not (output / 'formal').exists()
    assert (output / 'generation-started.json').is_file()
    monkeypatch.setattr(h, operation, good)
    result = h.export(day1, output, ckpt, expected_lock_sha256=pin, open_client=opener)
    assert result['status'] == 'qualified' and result['preregistration_sha256'] == pin
    assert result['metric_coverage_complete'] is True and result['diagnostic_complete'] is False
    assert 'positive' in result['missing_diagnostic_classes']
    formal, manifest, fingerprint, cert = h.verify_export(day1, output, ckpt, pin)
    assert manifest['missing_diagnostic_classes'] == result['missing_diagnostic_classes']
    assert result['manifest_sha256'] == fingerprint
    with gate1_data._sealed_db(formal, manifest, cert, h.CIPHERTEXT) as db:
        assert db.execute('SELECT count(*) FROM roots').fetchone() == (3,)
        assert db.execute('SELECT count(*) FROM val_audits').fetchone() == (3,)
        assert db.execute('SELECT count(*) FROM positive').fetchone() == (0,)
        distinct = db.execute('SELECT DISTINCT pg_plan_rows, effective_estimate, raw_price FROM estimates')
        # Singletons have shared PG estimates. The synthetic model supplies the join estimates.
        assert set(distinct) == {(1, 1, None), (1, 3., 3.)}
    assert result['selection_counts']['examined'] == 3
    with pytest.raises(FileExistsError, match='terminal'):
        h.export(day1, output, ckpt, expected_lock_sha256=pin, open_client=opener)


@pytest.mark.parametrize('kind', ['unsupported_native', 'unsupported_features', 'ineligible_estimates'])
def test_query_ineligibility_counts_are_distinct_from_infrastructure_failures(tmp_path, monkeypatch, kind):
    day1, ckpt, stats, opener = _fixture(tmp_path, monkeypatch)
    if kind == 'unsupported_native':
        monkeypatch.setattr(Planner, 'discover', lambda *a: [])
    elif kind == 'unsupported_features':
        stats.fanouts.clear()
    else:
        monkeypatch.setattr(Model, 'predict_cardinalities', lambda self, xs: [float('inf')] * len(xs))
    output = tmp_path / 'fresh'
    pin = h.preregister(day1, output, ckpt, locked_files={'test': ckpt}, acceptance={'p99': 'decrease'}, seed=48)
    result = h.export(day1, output, ckpt, expected_lock_sha256=pin, open_client=opener)
    counts = result['selection_counts']
    assert result['status'] == 'insufficient_capacity' and result['eligible_roots'] == 0
    assert counts['examined'] == h.CANDIDATES == counts[kind] + counts.get('duplicate_root', 0)
    assert result['controls'] is None and not (output / 'formal').exists()
