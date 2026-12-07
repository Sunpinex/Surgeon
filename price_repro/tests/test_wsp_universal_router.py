"""Unit tests for WSP-Card Universal Stage 1 & Stage 2 components:
- CapabilityTier & BlackboxCardAdapter
- Pure zero-gradient nonparametric 1-D probe (Leave-One-Parent-Out)
- Tri-state active-dimension dual witness (COLLIDING / VERIFIED_CLEAN / LOW_COVERAGE)
- Common-mode stripped anomaly SVD
- UniversalCausalRouter (Gate 0 -> Gate 1 -> Gate 2 -> 4 routes + Tier-3 oracle decomp)
- ClaimVerifier (zero factual exaggeration enforcement)
- Precompiled BlindspotSketch + physical plan bounds
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from price.sql import parse_sql
from tests.test_wsp_alece_adapter import (
    _build_alece_adapter,
    _make_alece_synthetic_workload,
    _make_demo_stats,
)
from wsp_card.adapters.base import BlackboxCardAdapter, CapabilityTier
from wsp_card.core.blindspot_sketch import enforce_query_plan_bounds
from wsp_card.core.honest_boundary import (
    evaluate_nonparametric_1d_probe,
    evaluate_tristate_dual_witness,
    extract_common_mode_stripped_directions,
)
from wsp_card.core.router import (
    ClaimVerifier,
    RouteDecision,
    RouterConfig,
    UniversalCausalRouter,
)
from wsp_card.core.subquery_data import make_subquery_record


class _Row:
    def __init__(self, rec, ex, truth):
        self.record = rec
        self.example = ex
        self.truth = float(truth)
        self.table_count = rec.num_joins + 1


def test_nonparametric_1d_probe_handles_insufficient_identifiable_and_blindspot():
    rng = np.random.default_rng(11)

    # 1. Sample-size guardrail (< 30 independent parents -> INSUFFICIENT_DATA)
    f_small = rng.uniform(0.0, 1.0, (40, 4))
    y_small = 2.0 + 3.0 * f_small[:, 0]
    p_small = [f"p_{i % 15}" for i in range(40)]  # only 15 distinct parents
    res_small = evaluate_nonparametric_1d_probe(f_small, y_small, np.zeros(40), p_small, min_independent_parents=30)
    assert res_small["status"] == "INSUFFICIENT_DATA"
    assert res_small["uses_backprop"] is False

    # 2. Nonlinear identifiable 1-D function across 50 independent parents -> IDENTIFIABLE
    f_good = np.hstack([rng.uniform(0.0, 1.0, (60, 2)), np.full((60, 3), 0.5)])  # includes 3 constant dims
    y_good = 3.0 + 4.0 * np.sin(np.pi * f_good[:, 0]) + 1.5 * f_good[:, 1]
    base_good = np.full(60, 2.0)  # large systematic error
    parents = [f"parent_{i}" for i in range(60)]
    res_good = evaluate_nonparametric_1d_probe(f_good, y_good, base_good, parents, min_independent_parents=30)
    assert res_good["status"] == "IDENTIFIABLE", res_good
    assert res_good["active_dim_count"] == 2
    assert res_good["R_1D"] >= 0.45 and res_good["e_1d"] <= 1.0
    assert res_good["uses_backprop"] is False

    # 3. Pure blindspot (uncorrelated / colliding truth on 1-D features) -> INPUT_FEATURE_BLINDSPOT
    f_bad = rng.uniform(0.0, 1.0, (60, 2))
    y_bad = np.where(np.arange(60) % 2 == 0, 1.0, 9.0)  # hidden 2-D parity / correlation blindspot
    base_bad = np.full(60, 5.0)
    res_bad = evaluate_nonparametric_1d_probe(f_bad, y_bad, base_bad, parents, min_independent_parents=30)
    assert res_bad["status"] == "INPUT_FEATURE_BLINDSPOT", res_bad
    assert res_bad["R_1D"] <= 0.25


def test_tristate_dual_witness_filters_tiny_card_noise_and_handles_sparse_pools():
    # 1. Tiny-cardinality noise (0 vs 8) must NOT trigger COLLIDING under max(y, 10) floor
    feats = np.zeros((45, 2), dtype=np.float64)
    feats[:, 0] = np.linspace(0.0, 1.0, 45)  # step 0.0227 -> >= 2 cross-parent neighbors within 0.05
    cards_tiny = np.where(np.arange(45) % 2 == 0, 0.0, 8.0)
    parents = [f"p_{i}" for i in range(45)]
    w_tiny = evaluate_tristate_dual_witness(feats, cards_tiny, parents, radius=0.05)
    assert w_tiny["colliding_count"] == 0
    assert w_tiny["state"] == "VERIFIED_CLEAN"

    # 2. Genuine high-cardinality collision (10 vs 5000) -> COLLIDING
    cards_col = np.where(np.arange(45) % 2 == 0, 10.0, 5000.0)
    w_col = evaluate_tristate_dual_witness(feats, cards_col, parents, radius=0.05)
    assert w_col["state"] == "COLLIDING" and w_col["colliding_frac"] > 0.25

    # 3. Sparse high-dimensional pool (like Hockey / Baseball) -> LOW_COVERAGE (not falsely 0)
    rng = np.random.default_rng(5)
    feats_sparse = rng.uniform(0.0, 1.0, (25, 12))
    cards_sparse = rng.uniform(100.0, 5000.0, 25)
    w_sparse = evaluate_tristate_dual_witness(feats_sparse, cards_sparse, [f"s_{i}" for i in range(25)], radius=0.05)
    assert w_sparse["state"] == "LOW_COVERAGE"
    assert w_sparse["low_coverage_count"] > 0


def test_common_mode_stripped_svd_removes_shared_offset():
    rng = np.random.default_rng(19)
    shared = np.ones((1, 32)) * 50.0  # huge common-mode offset causing raw E5 ~ 0.999
    clean = shared + rng.normal(0.0, 0.05, (40, 32))
    u_true = np.zeros((1, 32))
    u_true[0, 3] = 1.0
    bad = shared + rng.uniform(1.0, 3.0, (40, 1)) * u_true + rng.normal(0.0, 0.02, (40, 32))
    res = extract_common_mode_stripped_directions(bad, clean, max_rank=3)
    assert res["E5"] > 0.95
    # Top stripped direction aligns closely with coordinate 3, NOT uniform ones vector
    top_dir = np.abs(res["directions"][:, 0])
    assert int(np.argmax(top_dir)) == 3 and top_dir[3] > 0.95


def test_universal_router_handles_tier1_and_tier3_blackbox_with_oracle_decomp():
    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=17)
    assert adapter.capability_tier() == CapabilityTier.TIER1_E2E_WHITEBOX
    with torch.no_grad():
        adapter.model.regressor[0].weight.mul_(0.05)
        adapter.model.regressor[2].weight.mul_(0.05)
        adapter.model.regressor[4].weight.mul_(0.05)
        adapter.model.regressor[0].weight[0, adapter.model.config.d_model + 2] = 1.2
        adapter.model.regressor[2].weight[0, 0] = 1.2
        adapter.model.regressor[4].weight[0, 0] = 1.4
    rows, _gd_ex, _gd_w, _bad_ex, _bad_truth = _make_alece_synthetic_workload(featurizer, adapter, seed=17)

    # Give each bad row a distinct root_sql_id so Gate 1 sees >=30 independent parents
    retagged = []
    for i, r in enumerate(rows):
        rec = make_subquery_record(
            r.record.uid, f"root_{i}",
            parse_sql("SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 20 AND dim.z <= 50", stats.schema)
            if r.record.uid.startswith("bad_")
            else parse_sql("SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND other.w <= 40", stats.schema),
            true_cardinality=int(round(r.truth)),
            aligned_feat_vec=r.record.aligned_feat_vec,
            model_input=r.example,
            database="demo",
        )
        retagged.append(_Row(rec, r.example, r.truth))

    router = UniversalCausalRouter(RouterConfig(min_independent_parents=30, min_linear_recovery=0.10, max_clean_anchor_drift=0.50))
    rep_t1 = router.route_workload(adapter, retagged, min_width=2)
    assert rep_t1.capability_tier == "TIER1_E2E_WHITEBOX"
    assert len(rep_t1.track_a_groups) >= 1 and rep_t1.track_a_groups[0].decision == RouteDecision.ROUTE_TRACK_A

    # Gate 0 low-leverage filter skips flat subgraph
    sig0 = (rep_t1.track_a_groups[0].join_subgraph_sig, rep_t1.track_a_groups[0].filter_cols_sig)
    rep_low = router.route_workload(adapter, retagged, joint_oracle_cost_gains={sig0: 0.1}, min_width=2)
    assert any(g.reason_code == "LOW_PLAN_LEVERAGE" for g in rep_low.rejected_groups)

    # Tier-3 Blackbox adapter (e.g. DistJoin) routes strictly to Track B + runs read-only oracle table decomposition
    class _ToyDistJoin(BlackboxCardAdapter):
        def predict_cardinalities(self, batch):
            return np.full(len(batch), 25.0, dtype=np.float64)

        def forward_with_oracle_table_dist(self, batch, table_name, true_table_dist):
            if table_name == "fact":
                return np.asarray(true_table_dist, dtype=np.float64)
            return None

    bb = _ToyDistJoin()
    assert bb.capability_tier() == CapabilityTier.TIER3_BLACKBOX
    with pytest.raises(NotImplementedError):
        bb.apply_delta("any", torch.zeros(1, 1))
    with pytest.raises(NotImplementedError):
        bb.forward_with_hooks([retagged[0].example], ("any",))

    true_vec = np.asarray([r.truth for r in retagged], dtype=np.float64)
    rep_t3 = router.route_workload(bb, retagged, oracle_table_dists={"fact": true_vec}, min_width=2)
    assert rep_t3.capability_tier == "TIER3_BLACKBOX"
    assert len(rep_t3.track_a_groups) == 0
    assert len(rep_t3.track_b_groups) >= 1
    assert rep_t3.track_b_groups[0].reason_code == "TIER3_BLACKBOX_ROUTED_TRACK_B"
    assert rep_t3.oracle_table_decomposition is not None
    assert rep_t3.oracle_table_decomposition["estimated_single_table_bias_share"] > 0.9


def test_claim_verifier_catches_exaggeration_and_missing_receipts():
    v = ClaimVerifier(abs_tol=0.05, rel_tol=0.01)
    receipts = {
        "golden_regressions": 0,
        "root_total_cost_change_pct": -11.84,
        "holdout_verified": False,
        "route_decision": "ROUTE_TRACK_A",
    }
    ok = v.verify(
        {"golden_regressions": 0, "root_total_cost_change_pct": -11.85, "holdout_verified": False},
        receipts,
    )
    assert ok.verified is True and len(ok.violations) == 0

    bad = v.verify(
        {
            "golden_regressions": 0,
            "root_total_cost_change_pct": -25.0,  # exaggerated
            "holdout_verified": True,              # false verification claim
            "abba_speedup_pct": -40.0,             # missing receipt
        },
        receipts,
    )
    assert bad.verified is False
    codes = {x["code"] for x in bad.violations}
    assert "NUMERIC_EXAGGERATION_OR_MISMATCH" in codes
    assert "BOOLEAN_MISMATCH" in codes
    assert "UNSUPPORTED_CLAIM_MISSING_RECEIPT" in codes


def test_enforce_query_plan_bounds_enforces_w1_floor_and_join_product_upper():
    sql_by_k = {"a": "s_a", "b": "s_b", "ab": "s_ab"}
    raw = {"a": 0.5, "b": 10.0, "ab": 500.0}  # w=1 floor violated & parent > child_a * child_b
    ub = {"a": 1000.0, "b": 1000.0, "ab": 10000.0}
    widths = {"s_a": 1, "s_b": 1, "s_ab": 2}
    mono = {"a": frozenset({"t1"}), "b": frozenset({"t2"}), "ab": frozenset({"t1", "t2"})}
    out = enforce_query_plan_bounds(raw, sql_by_k, ub, widths, min_w1_card=2.0, monotonic_tables=mono)
    assert out["a"] == 2.0
    assert out["b"] == 10.0
    assert out["ab"] == 20.0  # clamped to out["a"] * out["b"]
