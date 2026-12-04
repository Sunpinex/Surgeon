from contextlib import closing
import shutil
import sqlite3
import stat

import pytest

from tools.wsp_day1_export import (
    Estimate, ExportError, Root, _check_isolation, _estimate, _operator_key, _openssl, _role_db, _seal,
)


def _root(database, uid):
    sql = 'SELECT COUNT(*) FROM a,b WHERE a.k=b.k'
    children = ('SELECT COUNT(*) FROM a', 'SELECT COUNT(*) FROM b', sql)
    return Root(database, uid, sql, 'native join', {'native a': children[0], 'native join': sql}, children)


def test_shared_pg_policy_uses_bound_pg_leaf_and_preserves_raw_join_failure():
    leaf = _estimate(5, 7, 110., '100', 0, True)
    join = _estimate(5, 7, 110., '100', 0, False)
    assert leaf == Estimate(5, 7, 110., 100, 7)
    assert leaf.eligible and not join.eligible
    assert not _estimate(0, 1, 0., '0', 1, True).eligible
    with pytest.raises(ExportError, match='recomputed vector'):
        _estimate(5, 7, 90., '100', 1, True, stored_policy=5)
    with pytest.raises(ExportError, match='exceeds its certified'):
        _estimate(105, 7, 90., '100', 1, True)


def test_formal_join_signature_isolation_is_database_aware():
    hockey, baseball = _root('hockey', 'root-h'), _root('baseball', 'root-b')
    assert _check_isolation({'support': [hockey], 'frozen_test': [baseball]}, {}) == {
        'support': 3, 'frozen_test': 3,
    }
    with pytest.raises(ExportError, match='crosses formal roles'):
        _check_isolation({'support': [hockey], 'golden': [_root('hockey', 'other')]}, {})


def test_role_payload_keeps_truth_separate_from_estimates_and_native_membership(tmp_path):
    root = _root('baseball', 'synthetic-root')
    evidence = {sql: Estimate(3, 5, 4.0, 10, 5 if sql != root.sql else 4.0) for sql in root.logical}
    payload, summary = _role_db('support', [root], {'baseball': evidence}, {})
    assert summary == {'roots': 1, 'native_member_occurrences': 2,
                       'logical_member_occurrences': 3, 'unique_statements': 3}
    path = tmp_path / 'synthetic.sqlite'
    path.write_bytes(payload)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM exact_truth WHERE count_decimal=?', ('3',)).fetchone() == (3,)
        assert db.execute("SELECT count(*) FROM members WHERE space='logical' AND native_key IS NULL").fetchone() == (3,)
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='positive'").fetchone() == (0,)
        assert set(db.execute('SELECT effective_estimate,raw_price FROM estimates')) == {(5, 4.0), (4.0, 4.0)}


@pytest.mark.skipif(shutil.which('openssl') is None, reason='CMS integration requires OpenSSL')
def test_aes_gcm_seal_refuses_tamper_and_reuses_owner_only_key(tmp_path):
    private = tmp_path / 'operator-seal'
    certificate, key = _operator_key(private)
    assert (certificate, key) == _operator_key(private)
    assert all(stat.S_IMODE(path.stat().st_mode) & 0o077 == 0 for path in (private, certificate, key))
    payload = b'private synthetic witness\0' * 100
    sealed = _seal(payload, certificate, key)
    assert payload not in sealed
    corrupted = bytearray(sealed)
    corrupted[len(corrupted) // 2] ^= 1
    with pytest.raises(ExportError, match='OpenSSL operation failed'):
        _openssl(['cms', '-decrypt', '-binary', '-inform', 'DER', '-recip', str(certificate),
                  '-inkey', str(key)], bytes(corrupted))
