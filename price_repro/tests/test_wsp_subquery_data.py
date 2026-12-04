import math

import numpy as np
import pytest

from price.sql import Column, Join, Query, parse_sql
from wsp_card.core.subquery_data import (
    SplitCapacityError,
    allocate_splits,
    connected_subqueries,
    filter_columns_signature,
    join_subgraph_signature,
    make_subquery_record,
    render_count_sql,
    validation_controls,
)


def test_connected_subsets_close_the_equijoin_classes():
    query = parse_sql("SELECT count(*) FROM c,b,a WHERE a.k=b.k AND b.k=c.k AND b.v>10")
    subqueries = {item.tables: item for item in connected_subqueries(query)}
    assert list(subqueries) == [
        ("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c"), ("a", "b", "c")
    ]
    assert subqueries[("a", "c")].joins == (Join(Column("a", "k"), Column("c", "k")),)
    assert subqueries[("a", "c")].filters == ()
    assert subqueries[("a", "b")].filters == query.filters
    assert join_subgraph_signature(subqueries[("a", "b", "c")]) == join_subgraph_signature(query)


def test_standalone_count_round_trips_through_price_parser():
    query = parse_sql("SELECT count(*) FROM a,b WHERE a.k=b.k AND a.note='O''Neil'")
    assert parse_sql(render_count_sql(query), {"a": ["k", "note"], "b": ["k"]}) == query


def test_connected_subsets_do_not_infer_across_different_join_columns():
    query = parse_sql("SELECT * FROM a,b,c WHERE a.k=b.x AND b.y=c.k")
    tables = [item.tables for item in connected_subqueries(query)]
    assert ("a", "c") not in tables
    assert len(tables) == 6
    with pytest.raises(ValueError, match="connected"):
        connected_subqueries(Query(("a", "b"), (), ()))


def test_signatures_ignore_aliases_filter_literals_and_join_order():
    first = parse_sql("SELECT * FROM a x,b y,c z WHERE x.k=y.k AND y.k=z.k AND y.v>25")
    equivalent = parse_sql("SELECT * FROM c p,b q,a r WHERE p.k=r.k AND q.k=p.k AND q.v<90")
    different = parse_sql("SELECT * FROM a,b,c WHERE a.k=b.k AND b.j=c.k AND b.v>25")
    assert join_subgraph_signature(first) == join_subgraph_signature(equivalent)
    assert filter_columns_signature(first) == filter_columns_signature(equivalent)
    assert join_subgraph_signature(first) != join_subgraph_signature(different)
    assert join_subgraph_signature(first, database="imdb") != join_subgraph_signature(first, database="baseball")


def test_record_binds_exact_truth_and_read_only_aligned_features():
    query = parse_sql("SELECT * FROM a,b WHERE a.k=b.k AND b.v>10")
    features = np.array([0., 0.2, 1.])
    model_input = {"example": True}
    record = make_subquery_record("q1", 2, query, true_cardinality=0,
                                  aligned_feat_vec=features, model_input=model_input)
    assert record.uid == "q1_sub2"
    assert record.root_sql_id == "q1"
    assert record.subplan_id == "2"
    assert (record.num_joins, record.num_filters, record.true_log_card) == (1, 1, 0.)
    assert record.model_input is model_input
    features[:] = 0
    np.testing.assert_equal(record.aligned_feat_vec, [0., 0.2, 1.])
    assert not record.aligned_feat_vec.flags.writeable
    with pytest.raises(ValueError, match="exact nonnegative integer"):
        make_subquery_record("q1", 2, query, true_cardinality=2.5,
                             aligned_feat_vec=[0.], model_input=None)
    with pytest.raises(ValueError, match="aligned feature"):
        make_subquery_record("q1", 2, query, true_cardinality=2,
                             aligned_feat_vec=[1.1], model_input=None)


def test_split_allocates_transitive_families_only_to_one_role():
    roots = {"a": ["ab"], "b": ["ab", "bc"], "c": ["bc"], "d": ["d"], "e": ["e"]}
    quotas = {"support": 3, "val_judge": 1, "frozen_test": 1}
    roles = {"d": {"frozen_test"}, "e": {"val_judge"}}
    allocated = allocate_splits(roots, quotas, eligible_roles=roles, seed=17)
    assert set(allocated["support"]) == {"a", "b", "c"}
    assert allocated["val_judge"] == ("e",)
    assert allocated["frozen_test"] == ("d",)
    assert allocated == allocate_splits(dict(reversed(tuple(roots.items()))), quotas,
                                        eligible_roles=roles, seed=17)
    with pytest.raises(SplitCapacityError, match="1 subgraph components, largest=3"):
        allocate_splits({r: roots[r] for r in ("a", "b", "c")}, {"support": 2, "val_judge": 1})


def test_split_can_leave_excess_roots_unselected():
    roots = {"a": ["key"], "b": ["key"], "c": ["key"], "d": ["different"]}
    quotas = {"support": 1, "golden": 1}
    allocated = allocate_splits(roots, quotas, eligible_roles={"d": {"golden"}})
    assert len(allocated["support"]) == 1
    assert allocated["support"][0] in {"a", "b", "c"}
    assert allocated["golden"] == ("d",)


def test_split_rejects_missing_signatures_and_unregistered_roles():
    with pytest.raises(ValueError, match="signatures"):
        allocate_splits({"root": []}, {"support": 1})
    with pytest.raises(ValueError, match="unknown root or split"):
        allocate_splits({"root": ["subgraph"]}, {"support": 1},
                        eligible_roles={"root": ["frozen_test"]})


def test_control_evidence_is_separate_from_subquery_input():
    query = parse_sql("SELECT * FROM a,b,c,d,e WHERE a.k=b.k AND b.k=c.k AND c.k=d.k AND d.k=e.k")
    raw = object()
    left = make_subquery_record("q1", 1, query, true_cardinality=1,
                                aligned_feat_vec=[0.10, 0.30], model_input=raw)
    right = make_subquery_record("q2", 1, query, true_cardinality=11,
                                 aligned_feat_vec=[0.12, 0.33], model_input=raw)
    controls = validation_controls([right, left], {left.uid: 3., right.uid: math.log(11)})
    assert controls.positive_overestimate_uids == (left.uid,)
    assert len(controls.collision_pairs) == 1
    pair, = controls.collision_pairs
    assert (pair.left_uid, pair.right_uid) == (left.uid, right.uid)
    assert pair.mean_l1_distance == pytest.approx(0.025)
    assert pair.true_log_gap == pytest.approx(math.log(11))
    assert left.model_input is right.model_input is raw


def test_negative_controls_require_comparable_native_layout_and_pg_estimate():
    query = parse_sql("SELECT * FROM a WHERE x>10")
    low = make_subquery_record("low", 1, query, true_cardinality=1,
                               aligned_feat_vec=np.zeros(100), model_input=None)
    same = make_subquery_record("same", 1, query, true_cardinality=15,
                                aligned_feat_vec=np.zeros(100), model_input=None)
    wide_pg = make_subquery_record("wide-pg", 1, query, true_cardinality=15,
                                   aligned_feat_vec=np.zeros(100), model_input=None)
    different = make_subquery_record("different", 1, query, true_cardinality=15,
                                     aligned_feat_vec=np.zeros(101), model_input=None)
    rows = [low, same, wide_pg, different]
    predictions = {record.uid: record.true_log_card for record in rows}
    layouts = {record.uid: "same-layout" for record in rows} | {different.uid: "other-layout"}
    pg_logs = {low.uid: 0., same.uid: math.log(10), wide_pg.uid: math.log(11), different.uid: 0.}

    controls = validation_controls(rows, predictions, alignment_layout_by_uid=layouts,
                                   pg_log_estimate_by_uid=pg_logs)
    pair, = controls.collision_pairs
    assert (pair.left_uid, pair.right_uid) == (low.uid, same.uid)
    assert pair.mean_l1_distance == 0.
    with pytest.raises(ValueError, match="alignment layout"):
        validation_controls(rows, predictions, alignment_layout_by_uid={})
    with pytest.raises(ValueError, match="PG log estimate"):
        validation_controls(rows, predictions, alignment_layout_by_uid=layouts,
                            pg_log_estimate_by_uid={low.uid: float("inf")})


def test_duplicate_sql_does_not_multiply_negative_witnesses_or_hide_positive_records():
    base = "SELECT * FROM a,b,c,d,e WHERE a.k=b.k AND b.k=c.k AND c.k=d.k AND d.k=e.k"
    low_query = parse_sql(base + " AND a.x<2")
    high_query = parse_sql(base + " AND a.x<3")
    low = [make_subquery_record(f"low-{index}", 1, low_query, true_cardinality=1,
                                 aligned_feat_vec=[0.2, 0.3], model_input=None) for index in range(3)]
    high = [make_subquery_record(f"high-{index}", 1, high_query, true_cardinality=15,
                                  aligned_feat_vec=[0.2, 0.3], model_input=None) for index in range(3)]
    rows = [*low, *high]
    predictions = {record.uid: 3. for record in rows}
    identities = {record.uid: render_count_sql(low_query) for record in low}
    identities.update({record.uid: render_count_sql(high_query) for record in high})
    assert len(validation_controls(rows, predictions).collision_pairs) == 9

    controls = validation_controls(reversed(rows), predictions, query_identity_by_uid=identities)
    pair, = controls.collision_pairs
    assert (pair.left_uid, pair.right_uid) == (high[0].uid, low[0].uid)
    assert controls.positive_overestimate_uids == tuple(record.uid for record in low)
    with pytest.raises(ValueError, match="inconsistent truth"):
        validation_controls(rows, predictions, query_identity_by_uid=dict.fromkeys(identities, "same-SQL"))
