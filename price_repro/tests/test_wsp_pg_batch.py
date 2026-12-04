from types import SimpleNamespace

from cardest_doctor.framework.pg_audit import AuditError
from tools import wsp_pg_batch


def test_replay_diagnostics_continue_after_refusal_and_retain_failure(monkeypatch):
    calls = []

    def audit(_client, items):
        uid = items[0].uid
        calls.append(uid)
        if uid == 'blocked':
            raise AuditError('fixed physical plan unavailable')
        return SimpleNamespace(private_rows=({'uid': uid},))

    monkeypatch.setattr(wsp_pg_batch, 'audit_workload', audit)
    items = [SimpleNamespace(uid=uid) for uid in ('before', 'blocked', 'after')]
    [(verified, failure)], _, _ = wsp_pg_batch._diagnose_replays(None, items)

    assert calls == ['before', 'blocked', 'after']
    assert [row['uid'] for row in verified] == ['before', 'after']
    assert failure['cases'] == [{'type': 'AuditError', 'uid': 'blocked'}]
