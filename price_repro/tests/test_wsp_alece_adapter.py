"""Unit tests for PyTorch ALECE (PVLDB 2023) adapter and model-agnostic WSP-Card pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from price.sql import Column, parse_sql
from price.stats import ColumnStats, DatabaseStats
from wsp_card import (
    ALECE,
    ALECEAdapter,
    ALECEConfig,
    ALECEFeatures,
    BaseCardAdapter,
    DiagnosticConfig,
    JudgeVerdict,
    WSPCardPipelineConfig,
    diagnose_workload,
    load_lowrank_patch,
    run_wsp_card_pipeline,
)
from wsp_card.core.subquery_data import make_subquery_record


def _make_demo_stats() -> DatabaseStats:
    edges_a = np.linspace(0.0, 100.0, 11).tolist()
    edges_b = np.linspace(0.0, 1000.0, 11).tolist()
    counts_u = [1000.0] * 10
    cols = {
        "fact": {
            "id": ColumnStats(edges_b, counts_u, 10_000),
            "dim_id": ColumnStats(edges_a, counts_u, 10_000),
            "x": ColumnStats(edges_a, counts_u, 10_000),
            "y": ColumnStats(edges_b, counts_u, 10_000),
        },
        "dim": {
            "id": ColumnStats(edges_a, counts_u, 1_000),
            "z": ColumnStats(edges_a, counts_u, 1_000),
        },
        "other": {
            "id": ColumnStats(edges_a, counts_u, 2_000),
            "w": ColumnStats(edges_a, counts_u, 2_000),
        },
    }
    fanouts = {
        (Column("dim", "id"), Column("fact", "dim_id")): ([1.0] * 10, [10.0] * 10),
        (Column("fact", "id"), Column("other", "id")): ([1.0] * 10, [1.0] * 10),
    }
    return DatabaseStats(
        bins=10,
        sizes={"fact": 10_000, "dim": 1_000, "other": 2_000},
        columns=cols,
        fanouts=fanouts,
    )


@dataclass(frozen=True)
class _Row:
    record: object
    example: object
    truth: float
    layout: str = "alece-v1"


def _build_alece_adapter(stats: DatabaseStats, *, seed: int = 17) -> tuple[ALECEFeatures, ALECEAdapter]:
    sqls = [
        "SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 10 AND dim.z <= 50",
        "SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND fact.y >= 100 AND other.w <= 40",
    ]
    featurizer = ALECEFeatures.from_sql_corpus(stats, sqls, database="demo", source_sha256="demo-sha")
    torch.manual_seed(seed)
    cfg = ALECEConfig(
        d_data=featurizer.d_data,
        d_query=featurizer.d_query,
        n_attrs=featurizer.n_attrs,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_data_layers=2,
        num_query_layers=2,
        dropout=0.0,
        log_max=16.0,
        encoding_id=featurizer.encoding_id,
    )
    model = ALECE(cfg, db_states=featurizer.db_states)
    with torch.no_grad():
        # Initialize readout bias in a positive log-cardinality regime (typical of trained models)
        model.regressor[4].bias.fill_(3.5)
    return featurizer, ALECEAdapter(model)


def test_alece_features_hooks_delta_rollback_and_checkpoint(tmp_path: Path):
    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=11)

    batch = featurizer.encode_batch([
        "SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 20 AND dim.z <= 60",
        "SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND fact.y >= 300 AND other.w <= 20",
    ])
    targets = list(adapter.get_surgical_targets().keys())
    bottlenecks = adapter.get_patchable_bottlenecks()
    assert adapter.default_head_layer() == "regressor.4"
    assert len(targets) == 5 and set(bottlenecks) == {"cross_attn_pool", "regressor_hidden"}

    base_logs, captures = adapter.forward_with_hooks(batch, [*targets, *bottlenecks])
    assert base_logs.shape == (2,)
    assert set(captures) == set(targets) | set(bottlenecks)
    for name in ("regressor.0", "regressor.2", "regressor.4"):
        assert captures[name]["input"] is not None
        assert captures[name]["output"].shape[0] == 2

    # Causal bottleneck hook shifts predictions cleanly
    shifted_logs, _ = adapter.forward_with_hooks(
        batch, (), {"regressor_hidden": lambda h: h + 0.5}
    )
    assert not np.allclose(shifted_logs, base_logs)

    # Weight delta apply + exact bit-identical rollback
    clean_snap = {k: v.weight.detach().clone() for k, v in adapter.get_surgical_targets().items()}
    delta = torch.full_like(adapter.get_surgical_targets()["regressor.2"].weight, 0.01)
    adapter.apply_delta("regressor.2", delta)
    edited_logs, _ = adapter.forward_with_hooks(batch, ())
    assert not np.allclose(edited_logs, base_logs)
    adapter.rollback()
    for name, orig in clean_snap.items():
        assert torch.equal(adapter.get_surgical_targets()[name].weight, orig)
    restored_logs, _ = adapter.forward_with_hooks(batch, ())
    assert np.allclose(restored_logs, base_logs, atol=1e-7)

    # Dynamic DB-state refresh works without retraining
    new_states = featurizer.db_states.copy()
    new_states[:, 0] *= 1.15
    adapter.model.update_db_states(new_states)
    refreshed_logs, _ = adapter.forward_with_hooks(batch, ())
    assert refreshed_logs.shape == (2,) and np.isfinite(refreshed_logs).all()

    # Checkpoint save/load round-trip with encoding_id + source_sha256 binding
    ckpt = tmp_path / "alece_baseline.pt"
    ALECEAdapter.save_checkpoint(ckpt, adapter.model, source_sha256="demo-sha")
    reloaded = ALECEAdapter.from_checkpoint(ckpt, encoding_id=featurizer.encoding_id, source_sha256="demo-sha")
    reloaded_logs, _ = reloaded.forward_with_hooks(batch, ())
    assert np.allclose(reloaded_logs, refreshed_logs, atol=1e-6)
    with pytest.raises(ValueError, match="encoding_id"):
        ALECEAdapter.from_checkpoint(ckpt, encoding_id="wrong-id", source_sha256="demo-sha")


def _make_alece_synthetic_workload(featurizer: ALECEFeatures, adapter: ALECEAdapter, *, seed: int = 23):
    """Build coherent high-error cluster (fact⋈dim) + clean anchors + disjoint Golden (fact⋈other)."""
    rng = np.random.default_rng(seed)

    # Golden queries on fact ⋈ other (disjoint join subgraph from bad cluster)
    gd_sqls = [
        f"SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND fact.y >= {rng.uniform(50, 700):.1f} AND other.w <= {rng.uniform(20, 90):.1f}"
        for _ in range(90)
    ]
    gd_examples = featurizer.encode_batch(gd_sqls)

    # Support bad cluster (under-estimated fact ⋈ dim) + clean anchors (fact ⋈ other)
    bad_sqls = [
        f"SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= {rng.uniform(5, 40):.1f} AND dim.z <= {rng.uniform(50, 95):.1f}"
        for _ in range(70)
    ]
    clean_sqls = [
        f"SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND fact.y >= {rng.uniform(100, 800):.1f} AND other.w <= {rng.uniform(15, 85):.1f}"
        for _ in range(90)
    ]
    bad_ex = featurizer.encode_batch(bad_sqls)
    clean_ex = featurizer.encode_batch(clean_sqls)

    base_bad_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    base_clean_lp, _ = adapter.forward_with_hooks(clean_ex, ())

    # Give clean anchors a wide log-cardinality span so Tier-3 causal controls match bad targets
    rows = []
    for i, (sql, ex, lp) in enumerate(zip(bad_sqls, bad_ex, base_bad_lp, strict=True)):
        true_lp = float(np.clip(lp + 3.2, 1.0, 12.0))
        true_card = max(1, int(round(np.expm1(true_lp))))
        q = parse_sql(sql, featurizer.stats.schema)
        rec = make_subquery_record(f"bad_{i}", 0, q, true_cardinality=true_card, aligned_feat_vec=ex.aligned_feat_vec, model_input=ex, database="demo")
        rows.append(_Row(rec, ex, float(true_card)))
    for i, (sql, ex, lp) in enumerate(zip(clean_sqls, clean_ex, base_clean_lp, strict=True)):
        true_card = max(1, int(round(np.expm1(max(0.2, float(lp))))))
        q = parse_sql(sql, featurizer.stats.schema)
        rec = make_subquery_record(f"cln_{i}", 0, q, true_cardinality=true_card, aligned_feat_vec=ex.aligned_feat_vec, model_input=ex, database="demo")
        rows.append(_Row(rec, ex, float(true_card)))

    return rows, gd_examples, [1.0] * len(gd_examples), bad_ex, np.array([r.truth for r in rows[: len(bad_ex)]])


def test_alece_zero_config_end_to_end_pipeline_and_rollback(tmp_path: Path):
    """ALECEAdapter runs the generic mainline pipeline with stage_configs=None (zero hardcoding)."""
    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=19)
    # Give clean anchors varied predicted log-cards covering both normal (3.5) and high (~6.7)
    # regimes so Tier-3 matched-truth clean controls achieve >= 80% coverage on bad targets.
    with torch.no_grad():
        adapter.model.query_skip_proj.weight.zero_()
        adapter.model.query_skip_proj.bias.zero_()
        adapter.model.query_skip_proj.weight[0, 1] = 2.0  # dim table indicator
        adapter.model.query_skip_proj.weight[1, 2] = 2.0  # other table indicator
        # Tie clean-query filter y variation linearly to regressor output so clean predictions span [3.5, 8.5]
        y_col_slot = len(featurizer.tables) + len(featurizer.joins) + 2 + featurizer.attr_to_idx[("fact", "y")] * 5 + 2
        adapter.model.query_skip_proj.weight[2, y_col_slot] = 2.5
        adapter.model.regressor[0].weight.mul_(0.05)
        adapter.model.regressor[2].weight.mul_(0.05)
        adapter.model.regressor[4].weight.mul_(0.05)
        adapter.model.regressor[0].weight[0, adapter.model.config.d_model + 2] = 1.2
        adapter.model.regressor[2].weight[0, 0] = 1.2
        adapter.model.regressor[4].weight[0, 0] = 1.4
    rows, gd_ex, gd_w, bad_ex, bad_truth = _make_alece_synthetic_workload(featurizer, adapter, seed=19)

    base_bad_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    base_gd_lp, _ = adapter.forward_with_hooks(gd_ex, ())
    base_bad_mae = float(np.mean(np.abs(base_bad_lp - np.log(np.maximum(1.0, bad_truth)))))
    assert base_bad_mae > 2.5

    # 1. Accepted judge -> commits compact <500 KB static low-rank patch with sharp error drop & tiny Golden drift
    patch_file = tmp_path / "alece_patch.pt"
    cfg = WSPCardPipelineConfig(
        stage_configs=None,  # Strictly zero model-specific config passed by caller!
        use_plan_critical_preset=True,
        diagnostic=DiagnosticConfig(min_linear_recovery=0.10, max_clean_anchor_drift=0.50),
    )
    res = run_wsp_card_pipeline(
        adapter,
        rows,
        gd_ex,
        gd_w,
        config=cfg,
        judge_fn=lambda _a, _b: JudgeVerdict(passed=True, summary={"golden_reg": 0}),
        patch_output_path=patch_file,
    )
    assert res.status == "VAL_JUDGE_PASSED", f"unexpected status={res.status}, diag={res.diagnosis.as_report()}"
    assert res.is_formally_verified is True
    assert patch_file.exists() and 0 < int(res.patch_bytes or 0) < 500_000
    assert load_lowrank_patch(patch_file)

    after_bad_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    after_gd_lp, _ = adapter.forward_with_hooks(gd_ex, ())
    after_bad_mae = float(np.mean(np.abs(after_bad_lp - np.log(np.maximum(1.0, bad_truth)))))
    gd_p95_drift = float(np.percentile(np.abs(after_gd_lp - base_gd_lp), 95))
    assert after_bad_mae < base_bad_mae * 0.45
    assert gd_p95_drift < 0.25

    # Restore clean weights, then verify judge rejection performs exact bit-identical rollback
    adapter.rollback()
    clean_snap = {k: v.weight.detach().clone() for k, v in adapter.get_surgical_targets().items()}
    rej = run_wsp_card_pipeline(
        adapter,
        rows,
        gd_ex,
        gd_w,
        config=WSPCardPipelineConfig(
            stage_configs=None,
            diagnostic=DiagnosticConfig(min_linear_recovery=0.10, max_clean_anchor_drift=0.50),
        ),
        judge_fn=lambda _a, _b: JudgeVerdict(passed=False, reason="simulated_golden_guard"),
    )
    assert rej.status == "judge_rejected"
    for name, orig in clean_snap.items():
        assert torch.equal(adapter.get_surgical_targets()[name].weight, orig)


def test_alece_collision_blindspot_honest_refusal():
    """ALECEAdapter honestly refuses editing when active-dimension feature collision III > 0.25."""
    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=31)
    clean_snap = {k: v.weight.detach().clone() for k, v in adapter.get_surgical_targets().items()}

    # Identical query features with wildly conflicting true cardinalities (exact active collision)
    sql = "SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 25 AND dim.z <= 50"
    ex = featurizer.encode(sql)
    base_lp = float(adapter.forward_with_hooks([ex], ())[0][0])
    q = parse_sql(sql, stats.schema)
    rows = []
    for i in range(40):
        # Alternate huge and tiny truth on the exact same active feature vector
        true_lp = base_lp + 3.5 if i % 2 == 0 else max(0.0, base_lp - 3.5)
        card = max(1, int(round(np.expm1(true_lp))))
        rec = make_subquery_record(f"col_{i}", 0, q, true_cardinality=card, aligned_feat_vec=ex.aligned_feat_vec, model_input=ex, database="demo")
        rows.append(_Row(rec, ex, float(card)))

    diag = diagnose_workload(adapter, rows, config=DiagnosticConfig())
    assert diag.approved is False
    assert any(d.reason_code == "INPUT_FEATURE_BLINDSPOT" for d in diag.cluster_diagnoses)

    res = run_wsp_card_pipeline(adapter, rows, [ex] * 10, [1.0] * 10, config=WSPCardPipelineConfig(diagnostic=DiagnosticConfig()))
    assert res.status == "refused" and not res.deltas
    for name, orig in clean_snap.items():
        assert torch.equal(adapter.get_surgical_targets()[name].weight, orig)


def test_arbitrary_custom_adapter_works_with_zero_pipeline_changes():
    """Any unseen BaseCardAdapter subclass runs run_wsp_card_pipeline with stage_configs=None."""

    class _CustomMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(12, 16)
            self.fc2 = nn.Linear(16, 1)
            with torch.no_grad():
                self.fc1.weight.zero_()
                self.fc1.weight[:6, :6] = torch.eye(6)
                self.fc1.weight[6:12, 6:12] = torch.eye(6)
                self.fc1.bias.fill_(0.5)
                self.fc2.weight.zero_()
                self.fc2.weight[0, :6] = 1.5
                self.fc2.weight[0, 6:12] = 0.2
                self.fc2.bias.fill_(2.0)

    class _UnseenAdapter(BaseCardAdapter):
        def __init__(self):
            self.m = _CustomMLP().eval().requires_grad_(False)
            self._snap: dict[str, Tensor] = {}

        def get_surgical_targets(self):
            return {"fc1": self.m.fc1, "fc2": self.m.fc2}

        def get_patchable_bottlenecks(self):
            return ["fc1"]

        @torch.no_grad()
        def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
            cbs = dict(hook_fns or {})
            caps = {}
            x = torch.stack([torch.as_tensor(v, dtype=torch.float32) for v in batch])
            mask = torch.ones(len(batch), dtype=torch.bool)
            h = self.m.fc1(x)
            if "fc1" in cbs:
                h = cbs["fc1"](h.clone())
            if "fc1" in capture_layers:
                caps["fc1"] = {"input": x.clone(), "output": h.clone(), "valid_mask": mask}
            a = torch.nn.functional.elu(h)
            out = self.m.fc2(a)
            if "fc2" in cbs:
                out = cbs["fc2"](out.clone())
            if "fc2" in capture_layers:
                caps["fc2"] = {"input": a.clone(), "output": out.clone(), "valid_mask": mask}
            return np.maximum(0.0, out[:, 0].cpu().double().numpy()), caps

        @torch.no_grad()
        def apply_delta(self, layer_name, delta_W):
            layer = self.get_surgical_targets()[layer_name]
            if layer_name not in self._snap:
                self._snap[layer_name] = layer.weight.detach().clone()
            layer.weight.add_(delta_W.detach().to(layer.weight))

        @torch.no_grad()
        def rollback(self):
            for k, w in self._snap.items():
                self.get_surgical_targets()[k].weight.copy_(w)
            self._snap.clear()

    adapter = _UnseenAdapter()
    rng = np.random.default_rng(7)
    gd_ex = [np.concatenate([rng.uniform(0.2, 0.9, 6), np.zeros(6)]).astype(np.float32) for _ in range(40)]
    rows = []
    stats = _make_demo_stats()
    q_bad = parse_sql("SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 10", stats.schema)
    q_cln = parse_sql("SELECT COUNT(*) FROM fact, other WHERE fact.id = other.id AND other.w <= 50", stats.schema)
    for i in range(40):
        vec = np.concatenate([np.zeros(6), rng.uniform(0.3, 0.9, 6)]).astype(np.float32)
        lp = float(adapter.forward_with_hooks([vec], ())[0][0])
        card = max(1, int(round(np.expm1(lp + 3.0))))
        rec = make_subquery_record(f"b_{i}", 0, q_bad, true_cardinality=card, aligned_feat_vec=vec, model_input=vec, database="demo")
        rows.append(_Row(rec, vec, float(card)))
    for i in range(60):
        vec = np.concatenate([rng.uniform(0.1, 1.0, 6), np.zeros(6)]).astype(np.float32)
        lp = float(adapter.forward_with_hooks([vec], ())[0][0])
        card = max(1, int(round(np.expm1(max(0.1, lp)))))
        rec = make_subquery_record(f"c_{i}", 0, q_cln, true_cardinality=card, aligned_feat_vec=vec, model_input=vec, database="demo")
        rows.append(_Row(rec, vec, float(card)))

    res = run_wsp_card_pipeline(
        adapter,
        rows,
        gd_ex,
        [1.0] * len(gd_ex),
        config=WSPCardPipelineConfig(
            stage_configs=None,  # Zero model-specific configuration!
            diagnostic=DiagnosticConfig(min_linear_recovery=0.10, max_clean_anchor_drift=0.50),
        ),
    )
    assert res.status == "LOCAL_PATCH_READY" and not res.is_formally_verified and bool(res.deltas)
    # Explicit holdout judge scope transitions to HOLDOUT_VERIFIED
    adapter.rollback()
    res_ho = run_wsp_card_pipeline(
        adapter,
        rows,
        gd_ex,
        [1.0] * len(gd_ex),
        config=WSPCardPipelineConfig(
            stage_configs=None,
            diagnostic=DiagnosticConfig(min_linear_recovery=0.10, max_clean_anchor_drift=0.50),
        ),
        judge_fn=lambda _a, _b: JudgeVerdict(passed=True, scope="holdout"),
        judge_scope="holdout",
    )
    assert res_ho.status == "HOLDOUT_VERIFIED" and res_ho.is_formally_verified is True


def test_surgery_sandbox_works_model_agnostically_on_alece():
    """SurgerySandbox runs pathology inspection and closed-form solving on ALECE without PRICE layer names."""
    from wsp_card.agent.sandbox import SurgerySandbox

    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=29)
    with torch.no_grad():
        adapter.model.regressor[0].weight.mul_(0.05)
        adapter.model.regressor[2].weight.mul_(0.05)
        adapter.model.regressor[4].weight.mul_(0.05)
        adapter.model.regressor[0].weight[0, adapter.model.config.d_model + 2] = 1.2
        adapter.model.regressor[2].weight[0, 0] = 1.2
        adapter.model.regressor[4].weight[0, 0] = 1.4
    rows, gd_ex, gd_w, _bad_ex, _bad_truth = _make_alece_synthetic_workload(featurizer, adapter, seed=29)
    orig_w = {k: v.weight.detach().clone() for k, v in adapter.get_surgical_targets().items()}

    class _PassJudge:
        preview_rows = 32
        judge_rows = 256

        def preview(self, hook_fns):
            return {"status": "ok", "numeric_integrity": True}

        def evaluate(self, patch_bytes):
            return {
                "status": "verified",
                "checks": {
                    "numeric_integrity": True,
                    "validation_improved": True,
                    "golden_safe": True,
                    "compact_static": True,
                },
                "score": {
                    "subquery_q_p99": 2.0,
                    "baseline_subquery_q_p99": 12.0,
                    "root_q_p99": 2.0,
                    "baseline_root_q_p99": 12.0,
                    "root_p_p99": 1.05,
                    "baseline_root_p_p99": 1.9,
                    "golden_regressions": 0,
                    "golden_count": 700,
                    "golden_q_p50_ratio": 1.001,
                },
            }

    box = SurgerySandbox(
        adapter,
        support=[r.example for r in rows],
        golden=gd_ex,
        judge=_PassJudge(),
        max_units=20,
        allowed_layers=("regressor.0", "regressor.2", "regressor.4"),
        support_truth=np.array([r.truth for r in rows], dtype=np.float64),
        golden_occurrences=np.array(gd_w, dtype=np.float64),
        support_metadata={"structure": np.zeros(len(rows), dtype=np.float64)},
        support_structures={0: {"tables": ["fact", "dim"], "filter_columns": ["x", "z"]}},
        write_authorized=True,
        max_judge_attempts=2,
        support_rows=rows,
    )

    path_res = box.inspect_subgraph_pathology(min_width=2, error_threshold=0.8, top_k=6)
    assert path_res["status"] == "ok"
    assert path_res["diagnostic_verdict"] == "GO"
    assert path_res["head_folding_probe"] is None  # Direct linear readout has no 1-D pre-fusion folding bottleneck

    # layers=None must auto-resolve ALECE default stages via BaseCardAdapter protocol!
    solve_res = box.solve_weighted_prefusion_stage(
        mode="pre_fusion_cascade",
        layers=None,
        lam_rel=1e-5,
        mu_rel=0.08,
        rank=4,
    )
    assert solve_res["status"] == "ok", solve_res
    solved_layers = [p["layer"] for p in solve_res["patches"]]
    assert len(solved_layers) >= 1
    assert set(solved_layers) <= {"regressor.0", "regressor.2", "regressor.4"}
    assert solved_layers[0] == "regressor.0"

    # Sandbox must keep live weights untouched after solver call
    for name, w in orig_w.items():
        assert torch.equal(adapter.get_surgical_targets()[name].weight, w)

    # Submitting those solver handles through apply_patch_and_judge passes cleanly
    judge_res = box.apply_patch_and_judge(patches=solve_res["patches"])
    assert judge_res["status"] == "incumbent" and box.incumbent is not None
    for name, w in orig_w.items():
        assert torch.equal(adapter.get_surgical_targets()[name].weight, w)
