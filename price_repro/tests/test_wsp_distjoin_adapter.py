"""Unit tests for DistJoin Tier-3 blackbox adapter, oracle decomposition, and router integration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from price.sql import parse_sql
from wsp_card.adapters import (
    CapabilityTier,
    DistJoinAdapter,
    DistJoinConfig,
    DistJoinModel,
    TableSchemaSpec,
    encode_distjoin_query,
)
from wsp_card.core.router import RouteDecision, RouterConfig, UniversalCausalRouter
from wsp_card.core.subquery_data import make_subquery_record


def _build_synthetic_distjoin() -> tuple[DistJoinAdapter, dict[str, TableSchemaSpec]]:
    torch.manual_seed(0)
    k_buckets = 16
    specs = {
        "title": TableSchemaSpec(
            table_name="title",
            join_key_col="id",
            filter_cols=("production_year", "kind_id"),
            col_mins=(1900.0, 1.0),
            col_maxs=(2020.0, 7.0),
            row_count=1600,
        ),
        "cast_info": TableSchemaSpec(
            table_name="cast_info",
            join_key_col="movie_id",
            filter_cols=("role_id",),
            col_mins=(1.0,),
            col_maxs=(11.0,),
            row_count=3200,
        ),
    }
    cfg = DistJoinConfig(
        num_buckets=k_buckets,
        hidden_dim=32,
        hyper_rank=8,
        bucket_key_counts=tuple([100.0] * k_buckets),
        unfiltered_join_cards={"cast_info,title": 3200.0},
        database="imdb",
    )
    marg = {
        "title": np.full(k_buckets, 1.0 / k_buckets, dtype=np.float32),
        "cast_info": np.full(k_buckets, 1.0 / k_buckets, dtype=np.float32),
    }
    model = DistJoinModel(cfg, specs, base_marginals=marg)
    return DistJoinAdapter(model), specs


def test_distjoin_tier3_protocol_and_checkpoint_roundtrip(tmp_path: Path):
    adapter, specs = _build_synthetic_distjoin()
    assert adapter.capability_tier() == CapabilityTier.TIER3_BLACKBOX
    assert adapter.get_surgical_targets() == {}

    sql = (
        'SELECT COUNT(*) FROM "title", "cast_info" '
        'WHERE "title"."id" = "cast_info"."movie_id" '
        'AND "title"."production_year" >= 2000 AND "cast_info"."role_id" = 1'
    )
    ex = encode_distjoin_query(parse_sql(sql), specs, sql=sql)
    preds = adapter.predict_cardinalities([ex])
    assert preds.shape == (1,) and np.isfinite(preds).all() and preds[0] >= 1.0

    with pytest.raises(ValueError, match="TIER3_BLACKBOX"):
        adapter.predict_cardinalities([ex], hook_fns={"dummy": lambda x: x})

    ckpt = tmp_path / "distjoin.pt"
    DistJoinAdapter.save_checkpoint(ckpt, adapter.model)
    reloaded = DistJoinAdapter.from_checkpoint(ckpt)
    preds2 = reloaded.predict_cardinalities([ex])
    np.testing.assert_allclose(preds, preds2, rtol=1e-6, atol=1e-6)


def test_distjoin_oracle_table_dist_and_router_auto_track_b():
    adapter, specs = _build_synthetic_distjoin()
    k_buckets = adapter.model.num_buckets

    # True physical bucket distributions: concentrated in buckets 0..3 for filtered queries
    # True star join count per bucket = M_k^(-1) * f_title * f_cast = (1/100) * 100 * 400 = 400 -> 4 buckets => 1600
    oracle_title = np.zeros(k_buckets, dtype=np.float64)
    oracle_title[:4] = 100.0
    oracle_cast = np.zeros(k_buckets, dtype=np.float64)
    oracle_cast[:4] = 400.0

    rows = []
    for i in range(40):
        yr = 1980 + i
        sql = (
            f'SELECT COUNT(*) FROM "title", "cast_info" '
            f'WHERE "title"."id" = "cast_info"."movie_id" '
            f'AND "title"."production_year" >= {yr} AND "cast_info"."role_id" = 1'
        )
        q = parse_sql(sql)
        ex = encode_distjoin_query(q, specs, sql=sql)
        # Deliberately set truth far from random untrained ANPM so high error triggers routing
        truth = 1600
        vec = np.array([yr / 2020.0, 1.0 / 11.0], dtype=np.float64)
        rec = make_subquery_record(f"q_{i}", f"root_{i}", q, true_cardinality=truth, aligned_feat_vec=vec, model_input=ex, database="imdb")
        rows.append(SimpleNamespace(example=ex, record=rec, table_count=2, truth=float(truth)))

    oracle_dists = {
        "title": lambda _ex: oracle_title,
        "cast_info": lambda _ex: oracle_cast,
    }
    all_oracle_preds = adapter.forward_with_oracle_table_dist([r.example for r in rows], "__ALL__", oracle_dists)
    assert all_oracle_preds is not None
    # Exact analytical match: sum_{k<4} (100 * 400 / 100) = 1600 (scaled by Z_join/est_den=1)
    np.testing.assert_allclose(all_oracle_preds, 1600.0, rtol=1e-5)

    router = UniversalCausalRouter(RouterConfig(min_independent_parents=20, error_threshold=0.2))
    rep = router.route_workload(adapter, rows, oracle_table_dists=oracle_dists)
    assert rep.capability_tier == CapabilityTier.TIER3_BLACKBOX.value
    assert len(rep.track_a_groups) == 0
    assert len(rep.track_b_groups) == 1
    assert rep.track_b_groups[0].decision == RouteDecision.ROUTE_TRACK_B
    assert rep.track_b_groups[0].reason_code == "TIER3_BLACKBOX_ROUTED_TRACK_B"
    assert rep.oracle_table_decomposition is not None
    # Replacing both tables with exact physical distributions eliminates 100% of synthetic ANPM bias
    assert rep.oracle_table_decomposition["estimated_single_table_bias_share"] > 0.99
    assert rep.oracle_table_decomposition["estimated_cross_table_independence_share"] < 0.01
