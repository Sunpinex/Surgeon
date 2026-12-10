"""Unit tests for QueryFormer plan-tree featurizer, adapter, and model-agnostic auto-calibration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from price.sql import parse_sql
from price.stats import ColumnStats, DatabaseStats
from wsp_card import (
    AutoCalibrateConfig,
    CapabilityTier,
    FactorizedSketchConfig,
    QueryFormer,
    QueryFormerAdapter,
    QueryFormerConfig,
    QueryFormerFeatures,
    RouterConfig,
    UniversalCausalRouter,
    apply_factorized_sketch_cards,
    auto_calibrate_pre_fusion,
    fit_factorized_soft_nullspace_sketch,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.adapters.queryformer_features import (
    build_logical_fallback_plan,
    strip_explain_plan,
)
from wsp_card.core.subquery_data import make_subquery_record


def _make_synthetic_db() -> tuple[DatabaseStats, dict[str, dict[str, np.ndarray]]]:
    edges = np.linspace(0.0, 1000.0, 41).tolist()
    counts = [250.0] * 40
    cols = {
        "t_a": {"id": ColumnStats(edges, counts, 10000), "c1": ColumnStats(edges, counts, 10000)},
        "t_b": {"id": ColumnStats(edges, counts, 10000), "a_id": ColumnStats(edges, counts, 10000), "c2": ColumnStats(edges, counts, 10000)},
        "t_c": {"id": ColumnStats(edges, counts, 10000), "a_id": ColumnStats(edges, counts, 10000), "c3": ColumnStats(edges, counts, 10000)},
    }
    stats = DatabaseStats(bins=40, sizes={"t_a": 10000, "t_b": 20000, "t_c": 15000}, columns=cols, fanouts={})
    rng = np.random.default_rng(123)
    samples = {
        "t_a": {"id": np.arange(1000, dtype=np.float64), "c1": rng.uniform(0.0, 1000.0, size=1000)},
        "t_b": {"id": np.arange(1000, dtype=np.float64), "a_id": rng.integers(0, 1000, size=1000).astype(np.float64), "c2": rng.uniform(0.0, 1000.0, size=1000)},
        "t_c": {"id": np.arange(1000, dtype=np.float64), "a_id": rng.integers(0, 1000, size=1000).astype(np.float64), "c3": rng.uniform(0.0, 1000.0, size=1000)},
    }
    return stats, samples


def _sample_pg_explain_plan() -> dict:
    return {
        "Node Type": "Hash Join",
        "Join Type": "Inner",
        "Total Cost": 999.5,
        "Actual Rows": 4242,
        "Actual Total Time": 12.34,
        "Hash Cond": "(t_a.id = t_b.a_id)",
        "Plans": [
            {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Actual Rows": 999,
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "t_a", "Alias": "t_a", "Filter": "(c1 >= 500)", "Actual Rows": 500},
                    {"Node Type": "Hash", "Plans": [{"Node Type": "Index Scan", "Relation Name": "t_c", "Alias": "t_c"}]},
                ],
            },
            {
                "Node Type": "Hash",
                "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "t_b", "Alias": "t_b", "Filter": "(c2 <= 300)"},
                ],
            },
        ],
    }


def test_strip_explain_plan_removes_runtime_and_cost_fields():
    stripped = strip_explain_plan(_sample_pg_explain_plan())
    assert "Actual Rows" not in stripped
    assert "Actual Total Time" not in stripped
    assert "Total Cost" not in stripped
    assert stripped["Node Type"] == "Hash Join"
    assert stripped["Join Type"] == "Inner"
    assert len(stripped["Plans"]) == 2
    assert "Actual Rows" not in stripped["Plans"][0]
    assert stripped["Plans"][0]["Plans"][0]["Relation Name"] == "t_a"


def test_queryformer_features_tree_topology_histogram_and_bitmaps():
    stats, samples = _make_synthetic_db()
    sql = "SELECT COUNT(*) FROM t_a, t_b, t_c WHERE t_a.id = t_b.a_id AND t_a.id = t_c.a_id AND t_a.c1 >= 500 AND t_b.c2 <= 300"
    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=[sql], sample_size=1000, source_sha256="abc123")
    plan = strip_explain_plan(_sample_pg_explain_plan())
    ex = feat.encode(sql, plan, sample_tables=samples, plan_source="pg_explain")

    assert ex.plan_source == "pg_explain"
    assert ex.node_mask[0]  # super token valid
    # Real plan has 7 nodes -> slots 0..7 valid (8 valid nodes total)
    assert int(np.sum(ex.node_mask)) == 8
    assert ex.heights[0] > ex.heights[1]  # super token sits above root

    # Root Hash Join is slot 1; its two direct children are slots 2 (inner Hash Join) and 3 (Hash)
    assert ex.rel_pos[1, 2] == 1
    assert ex.rel_pos[1, 3] == 1
    assert ex.attn_bias[1, 2] == 0.0
    assert ex.attn_bias[1, 3] == 0.0
    # Unrelated sibling branches (slot 2 vs slot 3) are masked out by tree attention bias
    assert ex.rel_pos[2, 3] == feat.max_rel_dist + 2
    assert ex.attn_bias[2, 3] < -1e8
    # Super token connects to every valid real node
    for slot in range(1, 8):
        assert ex.attn_bias[0, slot] == 0.0
        assert ex.rel_pos[0, slot] == feat.max_rel_dist + 1

    # Verify sample bitmap hit fraction for t_a (c1 >= 500 -> ~0.5) and t_b (c2 <= 300 -> ~0.3)
    ta_slot = int(np.where(ex.table_ids == feat.table_to_id["t_a"])[0][0])
    tb_slot = int(np.where(ex.table_ids == feat.table_to_id["t_b"])[0][0])
    ta_bits = np.unpackbits(ex.sample_bitmaps_packed[ta_slot])
    tb_bits = np.unpackbits(ex.sample_bitmaps_packed[tb_slot])
    assert abs(float(np.mean(ta_bits)) - float(np.mean(samples["t_a"]["c1"] >= 500))) < 1e-6
    assert abs(float(np.mean(tb_bits)) - float(np.mean(samples["t_b"]["c2"] <= 300))) < 1e-6
    # Histogram slice on t_a has non-zero mass in upper half bins
    ta_hist = ex.hist_vecs[ta_slot, : feat.hist_bins].astype(np.float32)
    assert float(np.sum(ta_hist[feat.hist_bins // 2 :])) > 0.4
    assert float(np.sum(ta_hist[: feat.hist_bins // 4])) < 0.05

    # State round-trip
    feat2 = QueryFormerFeatures.from_state(feat.to_state(), stats)
    assert feat2.encoding_id == feat.encoding_id
    ex2 = feat2.encode(sql, plan, sample_tables=samples)
    assert np.array_equal(ex.sample_bitmaps_packed, ex2.sample_bitmaps_packed)
    assert np.allclose(ex.aligned_feat_vec, ex2.aligned_feat_vec)


def test_queryformer_adapter_contract_checkpoint_and_exact_rollback(tmp_path: Path):
    stats, samples = _make_synthetic_db()
    sql1 = "SELECT COUNT(*) FROM t_a, t_b WHERE t_a.id = t_b.a_id AND t_a.c1 >= 500"
    sql2 = "SELECT COUNT(*) FROM t_a, t_c WHERE t_a.id = t_c.a_id AND t_c.c3 <= 400"
    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=[sql1, sql2], source_sha256="src_sha_1")
    batch = [
        feat.encode(sql1, build_logical_fallback_plan(parse_sql(sql1, stats.schema), stats), sample_tables=samples),
        feat.encode(sql2, build_logical_fallback_plan(parse_sql(sql2, stats.schema), stats), sample_tables=samples),
    ]

    torch.manual_seed(7)
    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=16,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        pred_hid=32,
        pred_mid=16,
        log_max=18.0,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    model = QueryFormer(cfg)
    adapter = QueryFormerAdapter(model)

    assert adapter.capability_tier() is CapabilityTier.TIER1_E2E_WHITEBOX
    assert adapter.default_head_layer() == "pred_out"
    assert adapter.native_readout_target(np.array([100.0, 200.0]), "pred_out") is None
    assert set(adapter.get_surgical_targets().keys()) == {"enc_last_ffn", "pred_fc1", "pred_fc2", "pred_out"}

    base_cards = adapter.predict_cardinalities(batch)
    assert base_cards.shape == (2,)
    assert np.all(np.isfinite(base_cards)) and np.all(base_cards >= 1.0)

    # Checkpoint round-trip parity & mismatched encoding rejection
    ckpt = tmp_path / "qf.pt"
    QueryFormerAdapter.save_checkpoint(ckpt, model, source_sha256="src_sha_1")
    reloaded = QueryFormerAdapter.from_checkpoint(ckpt, encoding_id=feat.encoding_id, source_sha256="src_sha_1")
    assert float(np.max(np.abs(reloaded.predict_cardinalities(batch) - base_cards))) == 0.0
    with pytest.raises(ValueError):
        QueryFormerAdapter.from_checkpoint(ckpt, encoding_id="wrong-enc", source_sha256="src_sha_1")

    # Capture both 3D enc_last_ffn, super_token bottleneck, and 2D readout layers
    logs, caps = adapter.forward_with_hooks(batch, ("super_token", "enc_last_ffn", "pred_fc1", "pred_out"))
    assert logs.shape == (2,)
    assert caps["super_token"]["output"].shape == (2, 32)
    assert caps["enc_last_ffn"]["input"].shape == (2, feat.max_nodes, 64)
    assert caps["enc_last_ffn"]["output"].shape == (2, feat.max_nodes, 32)
    assert caps["pred_fc1"]["input"].shape == (2, 32)
    assert caps["pred_out"]["output"].shape == (2, 1)

    # Exact bit-for-bit apply_delta + rollback
    dw = torch.full_like(adapter.get_surgical_targets()["pred_fc2"].weight, 0.05)
    adapter.apply_delta("pred_fc2", dw)
    edited_cards = adapter.predict_cardinalities(batch)
    assert float(np.max(np.abs(edited_cards - base_cards))) > 1e-4
    adapter.rollback()
    restored_cards = adapter.predict_cardinalities(batch)
    assert float(np.max(np.abs(restored_cards - base_cards))) == 0.0


def test_queryformer_sigmoid_auto_calibrate_and_lowrank_patch(tmp_path: Path):
    """End-to-end zero-backprop auto-calibration through nonlinear Sigmoid head with zero model branches."""
    stats, samples = _make_synthetic_db()
    rng = np.random.default_rng(42)

    # Construct two distinct query families:
    #   - Golden family (t_a join t_c): baseline is accurate (small error around baseline pred)
    #   - Support / Eval tail family (t_a join t_b with high c1): baseline systematically underestimates by ~3.5 log units
    sup_sqls, gd_sqls = [], []
    for i in range(90):
        c1 = int(rng.integers(600, 950))
        c2 = int(rng.integers(50, 400))
        sup_sqls.append(f"SELECT COUNT(*) FROM t_a, t_b WHERE t_a.id = t_b.a_id AND t_a.c1 >= {c1} AND t_b.c2 <= {c2}")
    for i in range(40):
        c1 = int(rng.integers(50, 350))
        c3 = int(rng.integers(50, 900))
        gd_sqls.append(f"SELECT COUNT(*) FROM t_a, t_c WHERE t_a.id = t_c.a_id AND t_a.c1 <= {c1} AND t_c.c3 >= {c3}")

    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=sup_sqls + gd_sqls, source_sha256="auto_test")
    sup_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in sup_sqls]
    gd_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in gd_sqls]

    torch.manual_seed(11)
    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=16,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        pred_hid=32,
        pred_mid=16,
        log_max=18.0,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    model = QueryFormer(cfg)
    adapter = QueryFormerAdapter(model)

    sup_base = adapter.predict_cardinalities(sup_ex)
    gd_base = adapter.predict_cardinalities(gd_ex)

    # First 70 support queries for calibration/fit, last 20 held-out tail queries for verification
    sup_rows = []
    for i in range(70):
        q = parse_sql(sup_sqls[i], stats.schema)
        true_c = float(min(np.expm1(16.0), sup_base[i] * np.exp(3.2)))
        rec = make_subquery_record(f"s_{i}", f"p_{i}", q, true_cardinality=int(round(true_c)), aligned_feat_vec=sup_ex[i].aligned_feat_vec, model_input=sup_ex[i], database="synth")
        sup_rows.append(SimpleNamespace(example=sup_ex[i], record=rec, truth=true_c, table_count=2))

    # Mix 20 clean anchor rows from same distribution as golden-adjacent queries to provide contrast
    for i in range(20):
        q = parse_sql(gd_sqls[i], stats.schema)
        true_c = float(gd_base[i])
        rec = make_subquery_record(f"c_{i}", f"pc_{i}", q, true_cardinality=int(round(true_c)), aligned_feat_vec=gd_ex[i].aligned_feat_vec, model_input=gd_ex[i], database="synth")
        sup_rows.append(SimpleNamespace(example=gd_ex[i], record=rec, truth=true_c, table_count=2))

    deltas, report = auto_calibrate_pre_fusion(
        adapter,
        sup_rows,
        gd_ex,
        [1.0] * len(gd_ex),
        config=AutoCalibrateConfig(
            mu_grid=(0.02, 0.08),
            deadzone_grid=(0.5,),
            pure_golden_options=(True,),
            max_golden_rms=0.05,
            max_golden_p99_diff=0.15,
        ),
        batch_size=32,
    )
    assert report["status"] == "calibrated"
    assert report["layer_stack"] == ["pred_fc1", "pred_fc2", "pred_out"]
    assert len(deltas) > 0

    # Serialize and reload compact low-rank patch
    patch_path = tmp_path / "qf_auto_patch.pt"
    receipt = save_lowrank_patch(patch_path, deltas)
    reloaded_deltas = load_lowrank_patch(patch_path)
    assert receipt["bytes"] > 0

    # Verify held-out 20 tail queries improve substantially while Golden stays tightly protected
    ho_ex = sup_ex[70:]
    ho_true_logs = np.log(np.maximum(1.0, np.minimum(np.expm1(16.0), sup_base[70:] * np.exp(3.2))))
    ho_base_err = float(np.mean(np.abs(np.log(np.maximum(1.0, sup_base[70:])) - ho_true_logs)))

    for lname, dw in reloaded_deltas.items():
        adapter.apply_delta(lname, dw)
    try:
        ho_cand = adapter.predict_cardinalities(ho_ex)
        gd_cand = adapter.predict_cardinalities(gd_ex)
    finally:
        adapter.rollback()

    ho_cand_err = float(np.mean(np.abs(np.log(np.maximum(1.0, ho_cand)) - ho_true_logs)))
    gd_rms = float(np.sqrt(np.mean((np.log(np.maximum(1.0, gd_cand)) - np.log(np.maximum(1.0, gd_base))) ** 2)))

    assert ho_cand_err < ho_base_err * 0.55, f"Expected substantial tail log-error drop: {ho_base_err:.3f} -> {ho_cand_err:.3f}"
    assert gd_rms < 0.06, f"Expected tight Golden protection: rms={gd_rms:.4f}"


def test_queryformer_universal_router_and_factorized_trackb():
    """Verify QueryFormerAdapter plugs cleanly into UniversalCausalRouter and blackbox Track B."""
    stats, samples = _make_synthetic_db()
    rng = np.random.default_rng(99)
    sup_sqls = [
        f"SELECT COUNT(*) FROM t_a, t_b WHERE t_a.id = t_b.a_id AND t_a.c1 >= {int(rng.integers(600, 950))} AND t_b.c2 <= {int(rng.integers(50, 450))}"
        for _ in range(40)
    ]
    gd_sqls = [
        f"SELECT COUNT(*) FROM t_a, t_c WHERE t_a.id = t_c.a_id AND t_a.c1 <= {int(rng.integers(50, 350))} AND t_c.c3 >= {int(rng.integers(100, 900))}"
        for _ in range(25)
    ]
    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=sup_sqls + gd_sqls, source_sha256="router_test")
    sup_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in sup_sqls]
    gd_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in gd_sqls]

    torch.manual_seed(21)
    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=16,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        pred_hid=32,
        pred_mid=16,
        log_max=18.0,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    adapter = QueryFormerAdapter(QueryFormer(cfg))
    sup_base = adapter.predict_cardinalities(sup_ex)
    gd_base = adapter.predict_cardinalities(gd_ex)

    rows = []
    sup_qs = []
    sup_bl, sup_tl, sup_srcs = [], [], []
    for i, sql in enumerate(sup_sqls):
        q = parse_sql(sql, stats.schema)
        true_c = float(min(np.expm1(16.0), sup_base[i] * np.exp(2.8)))
        rec = make_subquery_record(f"r_{i}", "0", q, true_cardinality=int(round(true_c)), aligned_feat_vec=sup_ex[i].aligned_feat_vec, model_input=sup_ex[i], database="synth")
        rows.append(SimpleNamespace(example=sup_ex[i], record=rec, truth=true_c, table_count=2))
        sup_qs.append(q)
        sup_bl.append(float(np.log(max(1.0, sup_base[i]))))
        sup_tl.append(float(np.log(max(1.0, true_c))))
        sup_srcs.append(f"r_{i}")

    router = UniversalCausalRouter(RouterConfig(min_independent_parents=5, error_threshold=0.8))
    route_rep = router.route_workload(adapter, rows, min_width=2)
    assert route_rep.capability_tier == CapabilityTier.TIER1_E2E_WHITEBOX.value
    route_dict = route_rep.as_dict()
    assert sum(route_dict["counts"].values()) >= 1
    assert route_rep.track_b_strategy in ("exact_signature", "factorized_soft_nullspace")

    gd_qs = [parse_sql(s, stats.schema) for s in gd_sqls]
    gd_bl = [float(np.log(max(1.0, c))) for c in gd_base]
    sketch = fit_factorized_soft_nullspace_sketch(
        sup_qs, sup_bl, sup_tl, gd_qs, gd_bl,
        support_source_ids=sup_srcs, database="synth",
        config=FactorizedSketchConfig(min_pair_col_cooccur=5, min_same_table_col_cooccur=5, min_cross_table_col_cooccur=5),
    )
    adj_sup, hits_sup = apply_factorized_sketch_cards(sup_base, sup_qs, sketch)
    adj_gd, _ = apply_factorized_sketch_cards(gd_base, gd_qs, sketch)
    assert hits_sup > 0
    assert float(np.mean(np.abs(np.log(adj_sup) - np.array(sup_tl)))) < float(np.mean(np.abs(np.array(sup_bl) - np.array(sup_tl))))
    assert float(np.max(np.abs(np.log(adj_gd) - np.array(gd_bl)))) < 0.05


def test_auto_calibrate_abstains_on_strong_baseline_without_relaxation():
    """Verify strict Golden budget gating abstains cleanly when baseline already matches truth or exceeds budget."""
    stats, samples = _make_synthetic_db()
    rng = np.random.default_rng(77)
    sqls = [
        f"SELECT COUNT(*) FROM t_a, t_b WHERE t_a.id = t_b.a_id AND t_a.c1 >= {int(rng.integers(200, 800))}"
        for _ in range(30)
    ]
    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=sqls, source_sha256="abstain_test")
    exs = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in sqls]

    torch.manual_seed(5)
    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=16,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        pred_hid=32,
        pred_mid=16,
        log_max=18.0,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    adapter = QueryFormerAdapter(QueryFormer(cfg))
    base_cards = adapter.predict_cardinalities(exs)

    # Identical Golden & Support distribution with tiny noise + tight Golden RMS budget -> must abstain safely
    rows = []
    for i, sql in enumerate(sqls):
        q = parse_sql(sql, stats.schema)
        true_c = float(base_cards[i] * np.exp(0.9 if i % 4 == 0 else 0.0))
        rec = make_subquery_record(f"a_{i}", "0", q, true_cardinality=int(round(true_c)), aligned_feat_vec=exs[i].aligned_feat_vec, model_input=exs[i], database="synth")
        rows.append(SimpleNamespace(example=exs[i], record=rec, truth=true_c, table_count=2))

    deltas, rep = auto_calibrate_pre_fusion(
        adapter,
        rows,
        exs,
        [1.0] * len(exs),
        config=AutoCalibrateConfig(
            mu_grid=(0.02, 0.08),
            deadzone_grid=(0.5,),
            pure_golden_options=(True,),
            max_golden_rms=1e-4,
            max_golden_p99_diff=1e-4,
            allow_budget_relaxation=False,
        ),
        batch_size=32,
    )
    assert deltas == {}
    assert rep["status"] == "abstained_no_safe_positive_candidate"
    assert rep["relaxed_golden_budget"] is False


def test_queryformer_fast_cache_exact_equivalence_and_bottleneck_detector():
    """Verify exact equivalence of fast suffix cache + eigendecomposition vs uncached path and generic bottleneck detection."""
    from torch import nn
    from wsp_card.core.pre_fusion_surgery import _detect_narrow_bottleneck_triple

    # 1. Generic narrow-bottleneck triple detection (dimension-only, zero model hardcoding)
    plain_targets = {
        "fc1": nn.Linear(64, 64),
        "fc2": nn.Linear(64, 32),
        "head": nn.Linear(32, 1),
    }
    assert _detect_narrow_bottleneck_triple(plain_targets, ("fc1", "fc2", "head"), "head") is None

    skip_targets = {
        "up": nn.Linear(128, 128),
        "route_1d": nn.Linear(128, 1),
        "final_head": nn.Linear(256, 1),
    }
    assert _detect_narrow_bottleneck_triple(skip_targets, ("up", "route_1d", "final_head"), "final_head") == (
        "up",
        "route_1d",
        "final_head",
    )

    # 2. Exact numerical equivalence of QueryFormer tail_forward_from_layer, forward_from_layer_input,
    #    and auto_calibrate_pre_fusion(use_fast_cache=True vs False).
    stats, samples = _make_synthetic_db()
    rng = np.random.default_rng(77)
    sup_sqls = [
        f"SELECT COUNT(*) FROM t_a, t_b WHERE t_a.id = t_b.a_id AND t_a.c1 >= {int(rng.integers(600, 950))} AND t_b.c2 <= {int(rng.integers(50, 400))}"
        for _ in range(50)
    ]
    gd_sqls = [
        f"SELECT COUNT(*) FROM t_a, t_c WHERE t_a.id = t_c.a_id AND t_a.c1 <= {int(rng.integers(50, 350))} AND t_c.c3 >= {int(rng.integers(50, 900))}"
        for _ in range(24)
    ]
    feat = QueryFormerFeatures.from_schema(stats, database="synth", sql_corpus=sup_sqls + gd_sqls, source_sha256="eq_test")
    sup_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in sup_sqls]
    gd_ex = [feat.encode(s, build_logical_fallback_plan(parse_sql(s, stats.schema), stats), sample_tables=samples) for s in gd_sqls]

    torch.manual_seed(17)
    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=16,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        pred_hid=32,
        pred_mid=16,
        log_max=18.0,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    adapter = QueryFormerAdapter(QueryFormer(cfg))

    full_logs, full_caps = adapter.forward_with_hooks(sup_ex[:12], ("pred_fc1", "pred_fc2", "pred_out"))
    suf_logs, suf_caps = adapter.forward_from_layer_input(
        "pred_fc1", full_caps["pred_fc1"]["input"], ("pred_fc1", "pred_fc2", "pred_out")
    )
    assert float(np.max(np.abs(full_logs - suf_logs))) < 1e-6
    for lname in ("pred_fc1", "pred_fc2", "pred_out"):
        assert float(torch.max(torch.abs(full_caps[lname]["output"] - suf_caps[lname]["output"])).item()) < 1e-6
        tail_logs = adapter.tail_forward_from_layer(lname, full_caps[lname]["output"]).cpu().numpy()
        assert float(np.max(np.abs(full_logs - tail_logs))) < 1e-6

    sup_base = adapter.predict_cardinalities(sup_ex)
    gd_base = adapter.predict_cardinalities(gd_ex)
    rows = []
    for i in range(40):
        q = parse_sql(sup_sqls[i], stats.schema)
        true_c = float(min(np.expm1(16.0), sup_base[i] * np.exp(3.0)))
        rec = make_subquery_record(f"s_{i}", f"p_{i}", q, true_cardinality=int(round(true_c)), aligned_feat_vec=sup_ex[i].aligned_feat_vec, model_input=sup_ex[i], database="synth")
        rows.append(SimpleNamespace(example=sup_ex[i], record=rec, truth=true_c, table_count=2))
    for i in range(16):
        q = parse_sql(gd_sqls[i], stats.schema)
        rec = make_subquery_record(f"c_{i}", f"pc_{i}", q, true_cardinality=int(round(gd_base[i])), aligned_feat_vec=gd_ex[i].aligned_feat_vec, model_input=gd_ex[i], database="synth")
        rows.append(SimpleNamespace(example=gd_ex[i], record=rec, truth=float(gd_base[i]), table_count=2))

    base_kw = dict(
        mu_grid=(0.02, 0.08),
        deadzone_grid=(0.5,),
        pure_golden_options=(True,),
        max_golden_rms=0.05,
        max_golden_p99_diff=0.15,
    )
    d_fast, rep_fast = auto_calibrate_pre_fusion(
        adapter, rows, gd_ex, [1.0] * len(gd_ex), config=AutoCalibrateConfig(use_fast_cache=True, **base_kw), batch_size=32
    )
    d_slow, rep_slow = auto_calibrate_pre_fusion(
        adapter, rows, gd_ex, [1.0] * len(gd_ex), config=AutoCalibrateConfig(use_fast_cache=False, **base_kw), batch_size=32
    )
    assert rep_fast["used_suffix_cache"] is True
    assert rep_slow["used_suffix_cache"] is False
    assert rep_fast["status"] == rep_slow["status"] == "calibrated"
    assert set(d_fast.keys()) == set(d_slow.keys())
    for k in d_fast:
        diff = float(torch.max(torch.abs(d_fast[k] - d_slow[k])).item())
        assert diff < 1e-5, f"Layer {k} cached vs uncached delta mismatch: {diff}"



