from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from cardest_doctor.framework import pg_audit
from cardest_doctor.framework.parameterized_replay import (
    INDEX_REPLAY_PIN, INDEX_REPLAY_SETTING, INDEX_REPLAY_WITNESS,
    changed_index_replay_setting, index_replay_targets, valid_index_replay_witness,
)
from cardest_doctor.framework.pilot_client import PilotClient


def _plans():
    outer = {"Node Type": "Hash Join", "Parent Relationship": "Outer", "Plans": [
        {"Node Type": "Seq Scan", "Alias": "a"}, {"Node Type": "Seq Scan", "Alias": "b"},
    ]}
    inner = {"Node Type": "Index Only Scan", "Parent Relationship": "Inner", "Alias": "r",
             "Index Name": "r_index", "Index Cond": '((r.key = "b".key) AND (r.tag = \'a.key\'::text))'}
    selected = {"Node Type": "Nested Loop", "Total Cost": 4.0, "Plans": [outer, inner]}
    observed = deepcopy(selected)
    observed["Plans"][1]["Index Cond"] = "(r.key = a.key)"
    return selected, observed


def test_index_replay_selector_is_limited_to_direct_outer_dependencies():
    selected, observed = _plans()
    assert index_replay_targets(selected) == {"r": "r:r_index=b"}
    assert changed_index_replay_setting(selected, observed) == "r:r_index=b"
    assert changed_index_replay_setting(selected, selected) == ""
    observed["Plans"][1]["Index Cond"] = "(r.key = b.other_key)"
    assert changed_index_replay_setting(selected, observed) == ""
    assert valid_index_replay_witness("r:r_index=b", selected)
    assert not valid_index_replay_witness("r:r_index=a", selected)
    assert not valid_index_replay_witness("r:r_index=b;r:r_index=b", selected)
    selected["Node Type"] = "Hash Join"
    assert index_replay_targets(selected) == {}


def test_pilot_replays_the_same_parameterized_scan_under_truth():
    target, other = _plans()
    recost = dict(target, **{"Total Cost": 15.0})
    client = PilotClient.__new__(PilotClient)
    client.deployment = {INDEX_REPLAY_PIN: "test"}
    client.cursor = Mock()
    client.explain = Mock(side_effect=[{"Plan": target}, {"Plan": target}, {"Plan": other}, {"Plan": recost}])
    event = client.measure("SELECT 1", {"query": 3}, {"query": 30})

    assert event[INDEX_REPLAY_WITNESS] == "r:r_index=b"
    assert event["true_cost"] == 15.0
    assert client.explain.call_args == call("SELECT 1", {"query": 30}, "")
    assert client.cursor.execute.call_args_list == [
        call("SAVEPOINT cardest_v4_replay"),
        call("SELECT set_config(%s, %s, true)", (INDEX_REPLAY_SETTING, "r:r_index=b")),
        call("ROLLBACK TO SAVEPOINT cardest_v4_replay"),
        call("RELEASE SAVEPOINT cardest_v4_replay"),
    ]


def test_only_the_expected_native_refusal_is_retryable():
    client = PilotClient.__new__(PilotClient)

    class DatabaseError(Exception):
        pgcode = "0A000"
        diag = SimpleNamespace(message_primary="parameterized index replay: matching path unavailable")

    client._explain_replay = Mock(side_effect=DatabaseError())
    assert client._explain_index_replay("SELECT 1", {}, "", "r:r_index=b") is None
    DatabaseError.pgcode = "57014"
    with pytest.raises(DatabaseError):
        client._explain_index_replay("SELECT 1", {}, "", "r:r_index=b")


def test_receipt_rejects_parameterized_replay_without_its_declared_engine():
    plan, _ = _plans()
    cards = {"root_key": "query", "truth": {"query": 20}, "baseline": {"query": 10}, "candidate": {"query": 10}}

    def event(source, marker=None):
        observed = {"selected": {"Plan": plan}, "repeat": {"Plan": plan}, "recost": {"Plan": plan},
                    "true_cost": 4.0, "recost_card_hash": pg_audit.digest(cards["truth"]),
                    "selection_card_hash": pg_audit.digest(cards[source])}
        if marker:
            observed[INDEX_REPLAY_WITNESS] = marker
        return observed

    row = {"truth": 20, "baseline": 10, "candidate": 10}
    evidence = {"subqueries": ["query"], "cards": cards,
                "plans": {source: event(source, "r:r_index=b") for source in row}}
    with pytest.raises(pg_audit.AuditError, match="parameterized index replay witness"):
        pg_audit._audit_row(row, evidence, method=pg_audit.METHOD_V4)
    pg_audit._audit_row(row, evidence, method=pg_audit.METHOD_V5)
    evidence["plans"]["baseline"][INDEX_REPLAY_WITNESS] = "r:r_index=a"
    with pytest.raises(pg_audit.AuditError, match="parameterized index replay witness"):
        pg_audit._audit_row(row, evidence, method=pg_audit.METHOD_V5)


def test_only_a_pinned_v5_deployment_attests_parameterized_index_replay():
    deployment = {**pg_audit.PATCH_PINS, pg_audit.V4_PATCH_FIELD: pg_audit.V4_PATCH_SHA256,
                  INDEX_REPLAY_PIN: pg_audit.V5_PATCH_SHA256, 'deployment_manifest_sha256': '1' * 64}
    assert pg_audit.native_replay_method(deployment) == pg_audit.METHOD_V5
    deployment[INDEX_REPLAY_PIN] = '0' * 64
    assert pg_audit.native_replay_method(deployment) is None
