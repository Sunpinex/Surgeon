"""Unit tests for model-agnostic FactorizedSoftNullspaceSketch and router strategy selection."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from price.sql import parse_sql
from wsp_card import (
    BlindspotSketchPatch,
    FactorizedSketchConfig,
    FactorizedSoftNullspaceSketch,
    SketchFitConfig,
    apply_blindspot_sketch_cards,
    apply_factorized_sketch_cards,
    fit_blindspot_sketch,
    fit_factorized_soft_nullspace_sketch,
    load_factorized_sketch,
    predict_factorized_sketch_log_deltas,
    save_factorized_sketch,
)
from wsp_card.adapters import CapabilityTier, DistJoinAdapter, DistJoinConfig, DistJoinModel, TableSchemaSpec, encode_distjoin_query
from wsp_card.core.router import RouterConfig, UniversalCausalRouter
from wsp_card.core.subquery_data import make_subquery_record


def _make_synthetic_unseen_subgraph_workload():
    """Construct a pure-SQL synthetic star-join workload where:
      - Support contains ONLY 2-table and 3-table joins;
      - Systematic +3.0 log bias occurs whenever (t_a, t_b) join with t_a.c1 >= 500;
      - Golden contains disjoint (t_a, t_c) and (t_b, t_d) queries with zero error;
      - Evaluation queries are UNSEEN 4-table joins (t_a, t_b, t_c, t_d) never in support!
    """
    rng = np.random.default_rng(7)
    sup_q, sup_b, sup_t, sup_src = [], [], [], []

    # 2-table (t_a, t_b) and 3-table (t_a, t_b, t_c) / (t_a, t_b, t_d) support queries
    for i in range(160):
        v1 = int(rng.integers(0, 1000))
        v2 = int(rng.integers(0, 1000))
        bias = 3.0 if v1 >= 500 else 0.0
        base_log = 8.0 + 0.002 * v1
        if i % 3 == 0:
            sql = (
                f'SELECT COUNT(*) FROM "t_a", "t_b" '
                f'WHERE "t_a"."id" = "t_b"."aid" AND "t_a"."c1" >= {v1} AND "t_b"."c2" <= {v2}'
            )
        elif i % 3 == 1:
            sql = (
                f'SELECT COUNT(*) FROM "t_a", "t_b", "t_c" '
                f'WHERE "t_a"."id" = "t_b"."aid" AND "t_a"."id" = "t_c"."aid" '
                f'AND "t_a"."c1" >= {v1} AND "t_c"."c3" <= {v2}'
            )
        else:
            sql = (
                f'SELECT COUNT(*) FROM "t_a", "t_b", "t_d" '
                f'WHERE "t_a"."id" = "t_b"."aid" AND "t_a"."id" = "t_d"."aid" '
                f'AND "t_a"."c1" >= {v1} AND "t_d"."c4" >= {v2}'
            )
        sup_q.append(parse_sql(sql))
        sup_b.append(base_log)
        sup_t.append(base_log + bias)
        sup_src.append(f"parent_{i}")

    # Unlabeled Golden queries over (t_a, t_c) and (t_b, t_d) where base is already exact
    gd_q, gd_b = [], []
    for i in range(100):
        v1 = int(rng.integers(0, 1000))
        v2 = int(rng.integers(0, 1000))
        base_log = 8.5 + 0.001 * v1
        if i % 2 == 0:
            sql = (
                f'SELECT COUNT(*) FROM "t_a", "t_c" '
                f'WHERE "t_a"."id" = "t_c"."aid" AND "t_a"."c1" >= {v1} AND "t_c"."c3" <= {v2}'
            )
        else:
            sql = (
                f'SELECT COUNT(*) FROM "t_b", "t_d" '
                f'WHERE "t_b"."aid" = "t_d"."aid" AND "t_b"."c2" <= {v1} AND "t_d"."c4" >= {v2}'
            )
        gd_q.append(parse_sql(sql))
        gd_b.append(base_log)

    # Evaluation: UNSEEN 4-table queries (t_a, t_b, t_c, t_d) with t_a.c1 >= 500
    eval_q, eval_b, eval_t = [], [], []
    for i in range(40):
        v1 = int(rng.integers(550, 980))
        v2 = int(rng.integers(100, 900))
        v3 = int(rng.integers(100, 900))
        base_log = 8.0 + 0.002 * v1
        sql = (
            f'SELECT COUNT(*) FROM "t_a", "t_b", "t_c", "t_d" '
            f'WHERE "t_a"."id" = "t_b"."aid" AND "t_a"."id" = "t_c"."aid" AND "t_a"."id" = "t_d"."aid" '
            f'AND "t_a"."c1" >= {v1} AND "t_b"."c2" <= {v2} AND "t_c"."c3" <= {v3}'
        )
        eval_q.append(parse_sql(sql))
        eval_b.append(base_log)
        eval_t.append(base_log + 3.0)

    return sup_q, sup_b, sup_t, sup_src, gd_q, gd_b, eval_q, eval_b, eval_t


def test_factorized_sketch_generalizes_to_unseen_4table_joins_and_protects_golden(tmp_path: Path):
    sup_q, sup_b, sup_t, sup_src, gd_q, gd_b, eval_q, eval_b, eval_t = _make_synthetic_unseen_subgraph_workload()

    # Exact-signature Track B gets 0 hits on unseen 4-table joins
    exact_sk: BlindspotSketchPatch = fit_blindspot_sketch(
        sup_q, sup_b, sup_t, database="syn", source_ids=sup_src,
        config=SketchFitConfig(min_samples=5, min_oof_improvement_ratio=0.05, pool_by_filter_signature=False),
    )
    _, exact_hits = apply_blindspot_sketch_cards(np.exp(eval_b), eval_q, exact_sk, database="syn")
    assert exact_hits == 0

    # Factorized soft-nullspace Track B generalizes to unseen 4-table joins while protecting Golden
    cfg_protected = FactorizedSketchConfig(
        lam_rel=1e-4, mu_rel=0.05, deadzone_threshold=0.5, output_deadzone=0.25, use_soft_nullspace=True,
    )
    sk = fit_factorized_soft_nullspace_sketch(
        sup_q, sup_b, sup_t, gd_q, gd_b, support_source_ids=sup_src, database="syn", config=cfg_protected,
    )
    cfg_nop = FactorizedSketchConfig(
        lam_rel=1e-4, mu_rel=0.05, deadzone_threshold=0.5, output_deadzone=0.0, use_soft_nullspace=False,
    )
    sk_nop = fit_factorized_soft_nullspace_sketch(
        sup_q, sup_b, sup_t, gd_q, gd_b, support_source_ids=sup_src, database="syn", config=cfg_nop,
    )

    deltas_eval, hits_eval = predict_factorized_sketch_log_deltas(eval_q, eval_b, sk)
    assert hits_eval == len(eval_q)
    mae_before = float(np.mean(np.abs(np.asarray(eval_t) - np.asarray(eval_b))))
    mae_after = float(np.mean(np.abs(np.asarray(eval_t) - (np.asarray(eval_b) + deltas_eval))))
    assert mae_before == pytest.approx(3.0, abs=1e-6)
    assert mae_after < 0.8

    # Soft-nullspace + output deadzone must keep Golden drift much smaller than No-P ablation
    gd_delta_p, _ = predict_factorized_sketch_log_deltas(gd_q, gd_b, sk)
    gd_delta_nop, _ = predict_factorized_sketch_log_deltas(gd_q, gd_b, sk_nop)
    assert float(np.sqrt(np.mean(gd_delta_p ** 2))) < float(np.sqrt(np.mean(gd_delta_nop ** 2)))
    assert float(np.sqrt(np.mean(gd_delta_p ** 2))) < 0.25

    # Roundtrip serialization + cardinality clamping
    meta = save_factorized_sketch(tmp_path / "fac_sketch.json", sk)
    assert meta["bytes"] < 65536
    reloaded = load_factorized_sketch(tmp_path / "fac_sketch.json")
    assert isinstance(reloaded, FactorizedSoftNullspaceSketch)
    deltas_reload, hits_reload = predict_factorized_sketch_log_deltas(eval_q, eval_b, reloaded)
    assert hits_reload == hits_eval
    np.testing.assert_allclose(deltas_eval, deltas_reload, rtol=1e-12, atol=1e-12)

    ub = np.full(len(eval_q), 1e12, dtype=np.float64)
    adj_cards, card_hits = apply_factorized_sketch_cards(np.exp(eval_b), eval_q, reloaded, upper_bounds=ub)
    assert card_hits == len(eval_q)
    assert np.all(adj_cards >= 1.0) and np.all(adj_cards <= ub)


def test_router_selects_factorized_strategy_on_sparse_tier3_workload():
    k_buckets = 16
    specs = {
        "title": TableSchemaSpec("title", "id", ("production_year", "kind_id"), (1900.0, 1.0), (2020.0, 7.0), 1600),
        "cast_info": TableSchemaSpec("cast_info", "movie_id", ("role_id", "nr_order"), (1.0, 1.0), (11.0, 100.0), 3200),
        "movie_info": TableSchemaSpec("movie_info", "movie_id", ("info_type_id",), (1.0,), (110.0,), 2400),
    }
    cfg = DistJoinConfig(
        num_buckets=k_buckets, hidden_dim=16, hyper_rank=4,
        bucket_key_counts=tuple([100.0] * k_buckets), database="imdb",
    )
    marg = {t: np.full(k_buckets, 1.0 / k_buckets, dtype=np.float32) for t in specs}
    adapter = DistJoinAdapter(DistJoinModel(cfg, specs, base_marginals=marg))
    assert adapter.capability_tier() == CapabilityTier.TIER3_BLACKBOX

    # Fragmented sparse workload: many distinct filter/table combinations with < 30 parents each
    rows = []
    templates = [
        'SELECT COUNT(*) FROM "title", "cast_info" WHERE "title"."id" = "cast_info"."movie_id" AND "title"."production_year" >= {v}',
        'SELECT COUNT(*) FROM "title", "cast_info" WHERE "title"."id" = "cast_info"."movie_id" AND "cast_info"."role_id" = {r}',
        'SELECT COUNT(*) FROM "title", "movie_info" WHERE "title"."id" = "movie_info"."movie_id" AND "movie_info"."info_type_id" = {m}',
        'SELECT COUNT(*) FROM "cast_info", "movie_info" WHERE "cast_info"."movie_id" = "movie_info"."movie_id" AND "cast_info"."nr_order" <= {v}',
    ]
    for idx in range(40):
        sql = templates[idx % len(templates)].format(v=1980 + idx, r=1 + (idx % 10), m=1 + (idx % 50))
        q = parse_sql(sql)
        ex = encode_distjoin_query(q, specs, sql=sql)
        rec = make_subquery_record(f"sp_{idx}", f"root_{idx}", q, true_cardinality=500000, aligned_feat_vec=np.array([float(idx) / 40.0]), model_input=ex, database="imdb")
        rows.append(SimpleNamespace(example=ex, record=rec, table_count=2, truth=500000.0))

    router = UniversalCausalRouter(RouterConfig(min_independent_parents=30, error_threshold=1.0))
    rep = router.route_workload(adapter, rows)
    assert rep.track_b_strategy == "factorized_soft_nullspace"
    assert rep.track_b_strategy_meta["dense_signature_concentration"] < 0.50
