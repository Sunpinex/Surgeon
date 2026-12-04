from copy import deepcopy
from unittest.mock import Mock, call

import pytest

from cardest_doctor.framework.pg_audit import AuditError
from cardest_doctor.framework.pilot_client import (
    PilotClient, _BARE_MERGE_INNER, _PLAIN_AGGREGATE, _V4_PIN,
    _merge_material_aliases, _plain_aggregate_mismatch,
)


def _aggregate_plans():
    scan = {"Node Type": "Seq Scan", "Alias": "t", "Parent Relationship": "Outer", "Parallel Aware": True}
    gather = {"Node Type": "Gather", "Workers Planned": 2, "Parent Relationship": "Outer"}
    aggregate = {"Node Type": "Aggregate", "Strategy": "Plain", "Output": ["count(*)"]}
    target = dict(aggregate, **{"Partial Mode": "Simple", "Plans": [dict(gather, Plans=[scan])]})
    partial = dict(aggregate, **{"Partial Mode": "Partial", "Parent Relationship": "Outer",
                                "Output": ["PARTIAL count(*)"], "Plans": [deepcopy(scan)]})
    observed = dict(aggregate, **{"Partial Mode": "Finalize",
                                 "Plans": [dict(gather, Output=["(PARTIAL count(*))"], Plans=[partial])]})
    return target, observed


def _merge_plans():
    inner = {"Node Type": "Index Only Scan", "Alias": "mk", "Index Name": "mk_movie_id",
             "Parent Relationship": "Inner", "Output": ["mk.movie_id"]}
    outer = {"Node Type": "Seq Scan", "Alias": "t", "Parent Relationship": "Outer"}
    target = {"Node Type": "Merge Join", "Plans": [outer, inner]}
    material = {"Node Type": "Materialize", "Parent Relationship": "Inner",
                "Output": inner["Output"], "Plans": [dict(inner, **{"Parent Relationship": "Outer"})]}
    return target, dict(target, Plans=[deepcopy(outer), material])


def test_v4_replay_recognizes_only_supported_topologies():
    target, observed = _aggregate_plans()
    assert _plain_aggregate_mismatch(target, observed)
    observed["Plans"][0]["Workers Planned"] = 1
    assert not _plain_aggregate_mismatch(target, observed)
    observed["Plans"][0]["Workers Planned"] = 2
    observed["Plans"][0]["Plans"][0]["Plans"][0]["Filter"] = "(t.id > 42)"
    assert not _plain_aggregate_mismatch(target, observed)

    target, observed = _merge_plans()
    assert _merge_material_aliases(observed, target) == "mk"
    assert _merge_material_aliases(target, observed) is None
    observed["Plans"][1]["Plans"][0]["Index Name"] = "mk_other"
    assert _merge_material_aliases(observed, target) is None


@pytest.mark.parametrize("plans,setting,value,field,witness", [
    (_aggregate_plans, _PLAIN_AGGREGATE, "on", "plain_aggregate_replay", True),
    (_merge_plans, _BARE_MERGE_INNER, "mk", "merge_bare_inner_replay", "mk"),
])
def test_v4_replay_recosts_true_rows_and_restores_settings(plans, setting, value, field, witness):
    client = PilotClient.__new__(PilotClient)
    client.deployment = {_V4_PIN: "test"}
    client.cursor = Mock()
    target, other = plans()
    selected = {"Plan": dict(target, **{"Total Cost": 2.0})}
    recost = {"Plan": dict(target, **{"Total Cost": 9.0})}
    client.explain = Mock(side_effect=(selected, selected, {"Plan": other}, recost))
    truth = {"query": 500}
    event = client.measure("SELECT 1", {"query": 15}, truth)
    assert event[field] == witness and event["true_cost"] == 9.0
    assert client.explain.call_args == call("SELECT 1", truth, "")
    assert client.cursor.execute.call_args_list == [
        call("SAVEPOINT cardest_v4_replay"),
        call("SELECT set_config(%s, %s, true)", (setting, value)),
        call("ROLLBACK TO SAVEPOINT cardest_v4_replay"),
        call("RELEASE SAVEPOINT cardest_v4_replay"),
    ]


def test_replay_rollback_preserves_original_error_and_requires_v4():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.explain = Mock(side_effect=RuntimeError("EXPLAIN failed"))
    with pytest.raises(RuntimeError, match="EXPLAIN failed"):
        client._explain_v4_replay("SELECT 1", {"query": 50}, "", _PLAIN_AGGREGATE, "on")
    assert client.cursor.execute.call_args_list[-2:] == [
        call("ROLLBACK TO SAVEPOINT cardest_v4_replay"),
        call("RELEASE SAVEPOINT cardest_v4_replay"),
    ]
    client.cursor.reset_mock()
    client.deployment = {}
    target, other = _aggregate_plans()
    client.explain.side_effect = lambda sql, cards, hint="": {"Plan": target if cards["query"] == 15 else other}
    with pytest.raises(AuditError, match="changed the selected physical plan"):
        client.measure("SELECT 1", {"query": 15}, {"query": 50})
    client.cursor.execute.assert_not_called()
