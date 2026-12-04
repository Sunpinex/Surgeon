from copy import deepcopy
from unittest.mock import Mock, call

from cardest_doctor.framework.parallel_outer_gather_replay import (
    OUTER_GATHER_REPLAY_PIN, OUTER_GATHER_REPLAY_SETTING, OUTER_GATHER_REPLAY_WITNESS,
    outer_gather_replay_selector,
)
from cardest_doctor.framework.pilot_client import PilotClient


def _plan():
    seq = {"Node Type": "Seq Scan", "Alias": "outer_t", "Parallel Aware": True}
    gather = {"Node Type": "Gather", "Parent Relationship": "Outer", "Workers Planned": 2,
              "Single Copy": False, "Plans": [seq]}
    index = {"Node Type": "Index Scan", "Alias": "inner_t", "Index Name": "i",
             "Parent Relationship": "Inner", "Parallel Aware": False}
    join = {"Node Type": "Nested Loop", "Join Type": "Inner", "Parallel Aware": False,
            "Plans": [gather, index]}
    return {"Node Type": "Aggregate", "Strategy": "Plain", "Partial Mode": "Simple", "Plans": [join]}


def test_outer_gather_selector_requires_one_witnessed_parallel_sequential_scan():
    plan = _plan()
    assert outer_gather_replay_selector(plan) == "outer_t:2"
    join = plan["Plans"][0]
    join["Plans"][1]["Parallel Aware"] = True
    assert outer_gather_replay_selector(plan) is None
    join["Plans"][1]["Parallel Aware"] = False
    join["Plans"][0]["Single Copy"] = True
    assert outer_gather_replay_selector(plan) is None
    join["Plans"][0]["Single Copy"] = False
    join["Plans"][0]["Plans"][0]["Node Type"] = "Index Scan"
    assert outer_gather_replay_selector(plan) is None


def test_outer_gather_is_recosted_in_savepoint_and_keeps_physical_tree():
    client = PilotClient.__new__(PilotClient)
    client.cursor = Mock()
    client.deployment = {OUTER_GATHER_REPLAY_PIN: "test"}
    selected = {"Plan": dict(_plan(), **{"Total Cost": 12.0})}
    recost = {"Plan": dict(_plan(), **{"Total Cost": 18.0})}
    natural = deepcopy(recost)
    natural["Plan"]["Plans"][0]["Plans"][0] = {"Node Type": "Seq Scan", "Alias": "outer_t"}
    client.explain = Mock(side_effect=[selected, selected, natural, recost])

    result = client.measure("SELECT count(*) FROM outer_t JOIN inner_t ON outer_t.k=inner_t.k",
                            {"q": 20.0}, {"q": 25})

    assert result[OUTER_GATHER_REPLAY_WITNESS] == "outer_t:2"
    assert result["true_cost"] == 18.0
    assert client.cursor.execute.call_args_list == [
        call("SAVEPOINT cardest_v4_replay"),
        call("SELECT set_config(%s, %s, true)", (OUTER_GATHER_REPLAY_SETTING, "outer_t:2")),
        call("ROLLBACK TO SAVEPOINT cardest_v4_replay"),
        call("RELEASE SAVEPOINT cardest_v4_replay"),
    ]
