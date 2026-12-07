"""Unit tests for the converged deterministic WSP-Card mainline pipeline."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNExample
from price.model import ModelConfig, PRICE
from wsp_card import (
    BaseCardAdapter,
    JudgeVerdict,
    MSCNAdapter,
    PRICEAdapter,
    PreFusionStageConfig,
    WSPCardPipelineConfig,
    compute_plan_critical_weights,
    default_mscn_stages,
    default_price_plan_critical_stages,
    default_price_stages,
    diagnose_workload,
    fit_pre_fusion_sequential,
    load_lowrank_patch,
    run_wsp_card_pipeline,
    summarize_subgraph_pathology,
)
from wsp_card.core.subquery_data import SubQueryRecord


@dataclass(frozen=True)
class _SyntheticRow:
    record: SubQueryRecord
    example: object
    truth: float
    layout: str = "synthetic-v1"


def _make_record(
    uid: str,
    root_sql_id: str,
    true_log_card: float,
    num_joins: int,
    join_sig: str,
    filter_sig: str,
    feat: np.ndarray,
    model_input: object,
) -> SubQueryRecord:
    clipped = np.clip(np.asarray(feat, dtype=np.float64), 0.0, 1.0)
    return SubQueryRecord(
        uid=uid,
        root_sql_id=root_sql_id,
        subplan_id="0",
        join_subgraph_sig=join_sig,
        filter_cols_sig=filter_sig,
        num_joins=num_joins,
        num_filters=2,
        true_log_card=float(true_log_card),
        aligned_feat_vec=clipped,
        model_input=model_input,
    )


class _PreFusionToyModel(nn.Module):
    """Lightweight pre-fusion -> readout model mimicking PRICE's linear -> output -> head."""

    def __init__(self, d_in: int = 16, d_mid: int = 12):
        super().__init__()
        self.linear = nn.Linear(d_in, d_mid, bias=True)
        self.output = nn.Linear(d_mid, 1, bias=True)
        self.final_linear2 = nn.Linear(1, 1, bias=True)
        with torch.no_grad():
            self.linear.weight.zero_()
            # Channels 0..5 respond cleanly to Golden/clean dims [0..5]
            self.linear.weight[:6, :6] = torch.eye(6) * 0.9
            # Channels 6..11 respond distinctly to bad target dims [6..11]
            self.linear.weight[6:12, 6:12] = torch.eye(6) * 0.9
            # Positive bias keeps activations away from the ReLU(0) kink during local FD probes
            self.linear.bias.fill_(0.6)
            self.output.weight.zero_()
            self.output.weight[0, :6] = 1.2
            self.output.weight[0, 6:12] = -0.3
            self.output.bias.fill_(2.5)
            self.final_linear2.weight.fill_(1.0)
            self.final_linear2.bias.zero_()


class _PreFusionToyAdapter(BaseCardAdapter):
    def __init__(self, model: _PreFusionToyModel):
        self.model = model
        self.model.eval().requires_grad_(False)
        self._clean: dict[str, Tensor] = {}

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        return {
            "linear": self.model.linear,
            "output": self.model.output,
            "final_linear2": self.model.final_linear2,
        }

    def get_patchable_bottlenecks(self) -> list[str]:
        return ["linear"]

    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
        callbacks = dict(hook_fns or {})
        captures = {}
        x = torch.stack([torch.as_tensor(item, dtype=torch.float32) for item in batch])
        mask = torch.ones(len(batch), dtype=torch.bool)

        h1 = self.model.linear(x)
        if "linear" in callbacks:
            h1 = callbacks["linear"](h1.clone())
        if "linear" in capture_layers:
            captures["linear"] = {"input": x.clone(), "output": h1.clone(), "valid_mask": mask}

        h1_act = torch.relu(h1)
        h2 = self.model.output(h1_act)
        if "output" in callbacks:
            h2 = callbacks["output"](h2.clone())
        if "output" in capture_layers:
            captures["output"] = {"input": h1_act.clone(), "output": h2.clone(), "valid_mask": mask}

        head = self.model.final_linear2(h2)
        if "final_linear2" in callbacks:
            head = callbacks["final_linear2"](head.clone())
        if "final_linear2" in capture_layers:
            captures["final_linear2"] = {"input": h2.clone(), "output": head.clone(), "valid_mask": mask}

        log_preds = np.maximum(0.0, head[:, 0].detach().cpu().double().numpy())
        return log_preds, captures

    @torch.no_grad()
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        layer = self.get_surgical_targets()[layer_name]
        if layer_name not in self._clean:
            self._clean[layer_name] = layer.weight.detach().clone()
        layer.weight.add_(delta_W.detach().to(layer.weight))

    @torch.no_grad()
    def rollback(self) -> None:
        targets = self.get_surgical_targets()
        for name, weight in self._clean.items():
            targets[name].weight.copy_(weight)
        self._clean.clear()


def _make_positive_toy_dataset(adapter: _PreFusionToyAdapter, *, seed: int = 7):
    """Build orthogonal Golden, clean-anchor, and coherent high-error bad clusters."""
    rng = np.random.default_rng(seed)
    d_in = adapter.model.linear.in_features

    golden_x = []
    for _ in range(80):
        vec = np.zeros(d_in, dtype=np.float32)
        vec[:6] = rng.uniform(0.4, 0.95, size=6)
        golden_x.append(vec)
    golden_occ = [1] * len(golden_x)

    clean_x = []
    for _ in range(60):
        vec = np.zeros(d_in, dtype=np.float32)
        vec[:6] = rng.uniform(0.4, 0.95, size=6)
        clean_x.append(vec)

    bad_x = []
    for _ in range(50):
        vec = np.zeros(d_in, dtype=np.float32)
        vec[6:12] = rng.uniform(0.45, 0.95, size=6)
        bad_x.append(vec)

    clean_preds, _ = adapter.forward_with_hooks(clean_x, ())
    bad_preds, _ = adapter.forward_with_hooks(bad_x, ())
    assert float(np.median(clean_preds) - np.median(bad_preds)) > 3.0

    rows: list[_SyntheticRow] = []
    for i, (vec, pred) in enumerate(zip(clean_x, clean_preds, strict=True)):
        true_log = float(pred)
        rec = _make_record(
            f"clean_{i:03d}", f"root_c_{i:03d}", true_log, 4, "t1-t2-t3-t4", "c1,c2", vec, vec
        )
        rows.append(_SyntheticRow(record=rec, example=vec, truth=math.exp(true_log)))

    for i, (vec, pred) in enumerate(zip(bad_x, bad_preds, strict=True)):
        true_log = float(clean_preds[i % len(clean_preds)])
        assert pred - true_log < -2.2
        rec = _make_record(
            f"bad_{i:03d}", f"root_b_{i:03d}", true_log, 4, "t1-t2-t3-t4", "c1,c2", vec, vec
        )
        rows.append(_SyntheticRow(record=rec, example=vec, truth=math.exp(true_log)))

    return rows, golden_x, golden_occ


def test_top_level_import_has_zero_agent_coupling():
    script = (
        "import sys, wsp_card; "
        "agent_mods = [m for m in sys.modules if m == 'wsp_card.agent' or m.startswith('wsp_card.agent.')]; "
        "runs_mods = [m for m in sys.modules if m == 'wsp_card.runs' or m.startswith('wsp_card.runs.')]; "
        "assert not agent_mods, f'unexpected agent imports: {agent_mods}'; "
        "assert not runs_mods, f'unexpected runs imports: {runs_mods}'; "
        "assert hasattr(wsp_card, 'run_wsp_card_pipeline'); "
        "assert hasattr(wsp_card, 'diagnose_workload'); "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_default_stage_presets_match_locked_recipes():
    price_stages = default_price_stages()
    assert [s.layer for s in price_stages] == ["linear", "output"]
    assert price_stages[0].rank == 16 and price_stages[0].lam_rel == 1e-4 and price_stages[0].mu_rel == 0.15
    assert price_stages[1].rank == 1 and price_stages[1].lam_rel == 1e-4 and price_stages[1].mu_rel == 0.10

    mscn_stages = default_mscn_stages()
    assert [s.layer for s in mscn_stages] == ["hidden_layer", "output"]
    assert (
        mscn_stages[0].rank == 16
        and mscn_stages[0].lam_rel == 1e-4
        and mscn_stages[0].mu_rel == 0.010
        and mscn_stages[0].deadzone_threshold == 0.5
        and mscn_stages[0].depth_matched_c0 is False
    )
    assert (
        mscn_stages[1].rank == 1
        and mscn_stages[1].lam_rel == 1e-4
        and mscn_stages[1].mu_rel == 0.010
        and mscn_stages[1].deadzone_threshold == 0.5
        and mscn_stages[1].depth_matched_c0 is False
    )


def test_pipeline_refuses_collision_blindspot_with_untouched_weights():
    torch.manual_seed(0)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    before = {name: layer.weight.detach().clone() for name, layer in adapter.get_surgical_targets().items()}

    shared_vec = np.linspace(0.1, 0.9, 16, dtype=np.float32)
    base_pred = float(adapter.forward_with_hooks([shared_vec], ())[0][0])
    rows = []
    for i in range(20):
        rec_low = _make_record(
            f"col_clean_{i:02d}", f"r_cln_{i:02d}", base_pred, 4, "s1-s2-s3-s4", "a,b", shared_vec, shared_vec
        )
        rec_high = _make_record(
            f"col_bad_{i:02d}", f"r_bad_{i:02d}", base_pred + 4.0, 4, "s1-s2-s3-s4", "a,b", shared_vec, shared_vec
        )
        rows.append(_SyntheticRow(record=rec_low, example=shared_vec, truth=math.exp(base_pred)))
        rows.append(_SyntheticRow(record=rec_high, example=shared_vec, truth=math.exp(base_pred + 4.0)))

    cfg = WSPCardPipelineConfig(
        stage_configs=(
            PreFusionStageConfig(layer="linear", rank=4, lam_rel=1e-3, mu_rel=0.2, error_threshold=1.5),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-3, mu_rel=0.1, error_threshold=1.5),
        ),
    )
    res = run_wsp_card_pipeline(adapter, rows, [shared_vec] * 10, [1] * 10, cfg)

    assert res.status == "refused"
    assert not res.diagnosis.approved
    assert res.patch_bytes == 0
    assert res.deltas == {}
    assert res.refusal_report is not None
    assert "INPUT_FEATURE_BLINDSPOT" in res.refusal_report["reason_codes"]
    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])
        assert not layer.weight.requires_grad


def test_pipeline_commits_compact_patch_improves_target_and_preserves_golden(tmp_path: Path):
    torch.manual_seed(11)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=11)

    bad_examples = [r.example for r in rows if r.record.uid.startswith("bad_")]
    bad_truths = np.array([r.record.true_log_card for r in rows if r.record.uid.startswith("bad_")])
    before_bad, _ = adapter.forward_with_hooks(bad_examples, ())
    before_golden, _ = adapter.forward_with_hooks(golden_x, ())
    before_err = float(np.median(np.abs(before_bad - bad_truths)))

    cfg = WSPCardPipelineConfig(
        stage_configs=(
            PreFusionStageConfig(layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5),
        ),
    )
    patch_file = tmp_path / "toy_patch.pt"

    def accept_judge(patched_adapter: BaseCardAdapter, patch_bytes: int) -> JudgeVerdict:
        assert 0 < patch_bytes < 500_000
        after_bad, _ = patched_adapter.forward_with_hooks(bad_examples, ())
        after_err = float(np.median(np.abs(after_bad - bad_truths)))
        return JudgeVerdict(passed=after_err < before_err * 0.5, summary={"after_err": after_err})

    res = run_wsp_card_pipeline(
        adapter,
        rows,
        golden_x,
        golden_occ,
        cfg,
        judge_fn=accept_judge,
        patch_output_path=patch_file,
    )

    assert res.status == "VAL_JUDGE_PASSED"
    assert res.is_formally_verified is True
    assert res.diagnosis.approved
    assert "under_est_join4plus" in res.diagnosis.approved_clusters
    assert 0 < res.patch_bytes < 500_000
    assert patch_file.exists() and patch_file.stat().st_size == res.patch_bytes

    after_bad, _ = adapter.forward_with_hooks(bad_examples, ())
    after_golden, _ = adapter.forward_with_hooks(golden_x, ())
    after_err = float(np.median(np.abs(after_bad - bad_truths)))
    golden_drift = float(np.max(np.abs(after_golden - before_golden)))

    assert after_err < before_err * 0.35
    assert golden_drift < 0.05

    reloaded = load_lowrank_patch(patch_file)
    assert set(reloaded.keys()) == {"linear", "output"}
    for name, delta in reloaded.items():
        assert torch.allclose(delta, res.deltas[name])
    for p in adapter.model.parameters():
        assert not p.requires_grad


def test_pipeline_rolls_back_bit_for_bit_on_judge_rejection(tmp_path: Path):
    torch.manual_seed(17)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=17)
    before = {name: layer.weight.detach().clone() for name, layer in adapter.get_surgical_targets().items()}

    cfg = WSPCardPipelineConfig(
        stage_configs=(
            PreFusionStageConfig(layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5),
        ),
    )
    patch_file = tmp_path / "should_not_exist.pt"

    res = run_wsp_card_pipeline(
        adapter,
        rows,
        golden_x,
        golden_occ,
        cfg,
        judge_fn=lambda _a, _b: {"passed": False, "reason": "golden_regression"},
        patch_output_path=patch_file,
    )

    assert res.status == "judge_rejected"
    assert not patch_file.exists()
    assert res.judge_report == {"passed": False, "reason": "golden_regression"}
    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])


def test_pipeline_excludes_blindspot_cluster_when_another_cluster_is_approved():
    torch.manual_seed(23)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=23)

    col_vec = np.zeros(16, dtype=np.float32)
    col_vec[12:] = 0.8
    col_pred = float(adapter.forward_with_hooks([col_vec], ())[0][0])
    for i in range(12):
        rows.append(
            _SyntheticRow(
                record=_make_record(
                    f"mix_clean_{i:02d}", f"mc_{i:02d}", col_pred, 2, "x-y", "f1", col_vec, col_vec
                ),
                example=col_vec,
                truth=math.exp(col_pred),
            )
        )
        rows.append(
            _SyntheticRow(
                record=_make_record(
                    f"mix_col_{i:02d}", f"mb_{i:02d}", col_pred + 4.5, 2, "x-y", "f1", col_vec, col_vec
                ),
                example=col_vec,
                truth=math.exp(col_pred + 4.5),
            )
        )

    diag = diagnose_workload(adapter, rows)
    assert diag.approved
    assert "under_est_join4plus" in diag.approved_clusters
    assert "under_est_join3orless" in diag.rejected_clusters
    assert all(f"mix_col_{i:02d}" in diag.excluded_uids for i in range(12))

    cfg = WSPCardPipelineConfig(
        stage_configs=(
            PreFusionStageConfig(layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5),
        ),
    )
    res = run_wsp_card_pipeline(adapter, rows, golden_x, golden_occ, cfg)
    assert res.status == "LOCAL_PATCH_READY"
    assert res.is_formally_verified is False


def test_pipeline_runs_end_to_end_on_native_mscn_adapter():
    torch.manual_seed(31)
    model = MSCN(sample_dim=4, predicate_dim=6, join_dim=4, hidden=16, log_max=12.0)
    with torch.no_grad():
        # Route sample pool -> hidden[0..3], predicate pool -> hidden[4..9], join pool -> hidden[10..13]
        for enc, dim in (
            (model.sample_encoder, 4),
            (model.predicate_encoder, 6),
            (model.join_encoder, 4),
        ):
            enc[0].weight.zero_()
            enc[0].weight[:dim, :dim] = torch.eye(dim)
            enc[0].bias.zero_()
            enc[2].weight.zero_()
            enc[2].weight[:dim, :dim] = torch.eye(dim)
            enc[2].bias.zero_()

        model.hidden_layer.weight.zero_()
        model.hidden_layer.weight[0:4, 0:4] = torch.eye(4) * 0.8
        model.hidden_layer.weight[4:10, 16:22] = torch.eye(6) * 0.8
        model.hidden_layer.weight[10:14, 32:36] = torch.eye(4) * 0.8
        # Positive bias keeps activations smoothly inside the active ReLU region for local FD probes
        model.hidden_layer.bias.fill_(0.6)

        # MSCN predicts sigmoid(output) * log_max:
        # positive logits for sample-only clean queries, negative logits for predicate+join bad queries.
        model.output.weight.zero_()
        model.output.weight[0, 0:4] = 1.2
        model.output.weight[0, 4:14] = -0.55
        model.output.bias.fill_(0.8)

    adapter = MSCNAdapter(model)
    rng = np.random.default_rng(31)

    def make_ex(sample_v, pred_v, join_v):
        return MSCNExample(
            samples=np.asarray([sample_v], dtype=np.float32),
            predicates=np.asarray([pred_v], dtype=np.float32),
            joins=np.asarray([join_v], dtype=np.float32),
        )

    golden_ex = [
        make_ex(rng.uniform(0.55, 0.95, 4), np.zeros(6), np.zeros(4))
        for _ in range(60)
    ]
    clean_ex = [
        make_ex(rng.uniform(0.55, 0.95, 4), np.zeros(6), np.zeros(4))
        for _ in range(45)
    ]
    bad_ex = [
        make_ex(np.zeros(4), rng.uniform(0.45, 0.95, 6), rng.uniform(0.45, 0.95, 4))
        for _ in range(45)
    ]

    clean_preds, _ = adapter.forward_with_hooks(clean_ex, ())
    bad_preds, _ = adapter.forward_with_hooks(bad_ex, ())
    assert float(np.median(clean_preds) - np.median(bad_preds)) > 4.0

    rows = []
    for i, (ex, pred) in enumerate(zip(clean_ex, clean_preds, strict=True)):
        feat = np.concatenate([ex.samples[0], ex.predicates[0], ex.joins[0]]).astype(np.float64)
        rows.append(
            _SyntheticRow(
                record=_make_record(
                    f"m_clean_{i:02d}", f"mr_c_{i:02d}", float(pred), 4, "a-b-c-d", "p1", feat, ex
                ),
                example=ex,
                truth=math.exp(float(pred)),
            )
        )
    for i, (ex, pred) in enumerate(zip(bad_ex, bad_preds, strict=True)):
        true_log = float(clean_preds[i % len(clean_preds)])
        feat = np.concatenate([ex.samples[0], ex.predicates[0], ex.joins[0]]).astype(np.float64)
        rows.append(
            _SyntheticRow(
                record=_make_record(
                    f"m_bad_{i:02d}", f"mr_b_{i:02d}", true_log, 4, "a-b-c-d", "p1", feat, ex
                ),
                example=ex,
                truth=math.exp(true_log),
            )
        )

    before_golden, _ = adapter.forward_with_hooks(golden_ex, ())
    bad_truths = np.array([r.record.true_log_card for r in rows if r.record.uid.startswith("m_bad_")])
    before_err = float(np.median(np.abs(bad_preds - bad_truths)))

    # Automatically selects default_mscn_stages() without explicit stage_configs
    res = run_wsp_card_pipeline(adapter, rows, golden_ex, [1] * len(golden_ex))
    assert res.status == "LOCAL_PATCH_READY"
    assert res.is_formally_verified is False
    assert set(res.deltas.keys()) == {"hidden_layer", "output"}
    assert 0 < res.patch_bytes < 500_000

    after_bad, _ = adapter.forward_with_hooks(bad_ex, ())
    after_golden, _ = adapter.forward_with_hooks(golden_ex, ())
    after_err = float(np.median(np.abs(after_bad - bad_truths)))
    assert after_err < before_err * 0.5
    assert float(np.max(np.abs(after_golden - before_golden))) < 0.05


def test_price_adapter_without_pre_fusion_targets_raises_helpful_error():
    model = PRICE(ModelConfig.tiny())
    adapter = PRICEAdapter(model, include_pre_fusion_targets=False)
    with pytest.raises(ValueError, match="include_pre_fusion_targets=True"):
        run_wsp_card_pipeline(adapter, [], [], [])


def test_pipeline_refuses_when_no_high_error_clusters_exist():
    torch.manual_seed(41)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    before = {name: layer.weight.detach().clone() for name, layer in adapter.get_surgical_targets().items()}
    rng = np.random.default_rng(41)
    xs = [rng.uniform(0.2, 0.8, 16).astype(np.float32) for _ in range(25)]
    preds, _ = adapter.forward_with_hooks(xs, ())
    rows = [
        _SyntheticRow(
            record=_make_record(f"ok_{i:02d}", f"rok_{i:02d}", float(p), 4, "a-b-c-d", "c1", x, x),
            example=x,
            truth=math.exp(float(p)),
        )
        for i, (x, p) in enumerate(zip(xs, preds, strict=True))
    ]
    cfg = WSPCardPipelineConfig(
        stage_configs=(PreFusionStageConfig(layer="linear", rank=4),),
    )
    res = run_wsp_card_pipeline(adapter, rows, xs[:10], [1] * 10, cfg)
    assert res.status == "refused"
    assert res.patch_bytes == 0
    assert res.refusal_report is not None
    assert res.refusal_report["reason_codes"] == ["NO_HIGH_ERROR_CLUSTERS"]
    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])


def test_pipeline_rolls_back_when_judge_raises_exception():
    torch.manual_seed(47)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=47)
    before = {name: layer.weight.detach().clone() for name, layer in adapter.get_surgical_targets().items()}
    cfg = WSPCardPipelineConfig(
        stage_configs=(
            PreFusionStageConfig(layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5),
        ),
    )

    def crashing_judge(_adapter, _patch_bytes):
        raise RuntimeError("simulated PG disconnect")

    with pytest.raises(RuntimeError, match="simulated PG disconnect"):
        run_wsp_card_pipeline(adapter, rows, golden_x, golden_occ, cfg, judge_fn=crashing_judge)

    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])


def test_plan_critical_weights_prioritize_low_width_and_heavy_tail():
    cfg = PreFusionStageConfig(
        width_weight_power=2.0,
        tail_weight_beta=1.0,
        tail_weight_power=1.5,
        tail_weight_tau=1.5,
    )
    widths = np.array([2, 2, 5, 5])
    residuals = np.array([-5.0, -2.0, -5.0, -2.0])
    weights = compute_plan_critical_weights(widths, residuals, cfg)
    assert np.isclose(np.mean(weights), 1.0)
    # w=2 heavy tail dominates w=2 mild error and w=5 heavy tail
    assert weights[0] > weights[1] * 3.0
    assert weights[0] > weights[2] * 5.0
    assert weights[0] > weights[3] * 20.0

    # Zero powers yield exact uniform weights (backward compatibility)
    unif = compute_plan_critical_weights(widths, residuals, PreFusionStageConfig())
    assert np.allclose(unif, np.ones(4))


def test_bottom_up_cascade_accumulates_same_layer_and_summarizes_pathology():
    torch.manual_seed(53)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=53)

    # Split bad rows into w=2 (first 25, heavy under-estimation) and w=5 (last 25, moderate)
    rng = np.random.default_rng(53)
    mixed_rows = []
    for row in rows:
        if row.record.uid.startswith("clean_"):
            mixed_rows.append(row)
        else:
            idx = int(row.record.uid.split("_")[1])
            if idx < 25:
                # Severe w=2 culprit edge with residual ~ -5.0 (tests residual_clamp=6.5)
                true_log = row.record.true_log_card + 1.8
                rec = _make_record(
                    row.record.uid, row.record.root_sql_id, true_log, 1, "t1-t2", "c_date",
                    row.example, row.example,
                )
                mixed_rows.append(_SyntheticRow(record=rec, example=row.example, truth=math.exp(true_log)))
            else:
                rec = _make_record(
                    row.record.uid, row.record.root_sql_id, row.record.true_log_card, 4, "t1-t2-t3-t4-t5", "c_all",
                    row.example, row.example,
                )
                mixed_rows.append(_SyntheticRow(record=rec, example=row.example, truth=math.exp(row.record.true_log_card)))

    pathology = summarize_subgraph_pathology(adapter, mixed_rows, candidate_layers=("linear", "output"))
    assert len(pathology) >= 2
    # Worst Q95 group (w=2 culprit edge) must sort first
    assert pathology[0]["width"] == 2
    assert pathology[0]["join_subgraph_sig"] == "t1-t2"
    assert pathology[0]["q_p95"] > pathology[1]["q_p95"]
    assert pathology[0]["active_collision_iii"] == 0.0

    # Two sequential passes on the SAME layer (`linear` w=2 -> `linear` all -> `output` all)
    stages = (
        PreFusionStageConfig(
            layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5,
            residual_clamp=6.5, min_width=2, max_width=2, width_weight_power=2.0,
            tail_weight_beta=1.0, tail_weight_power=1.5,
        ),
        PreFusionStageConfig(
            layer="linear", rank=4, lam_rel=1e-4, mu_rel=0.25, error_threshold=1.5,
            residual_clamp=6.5,
        ),
        PreFusionStageConfig(
            layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5,
            residual_clamp=6.5, width_weight_power=1.5, tail_weight_beta=1.0,
        ),
    )
    deltas, metas = fit_pre_fusion_sequential(adapter, mixed_rows, golden_x, golden_occ, stages)
    assert set(deltas.keys()) == {"linear", "output"}
    assert metas[0]["width_counts_valid"] == {2: metas[0]["valid_fd_samples"]}
    # Verify accumulated delta improves severe w=2 edge error sharply while keeping Golden safe
    w2_rows = [r for r in mixed_rows if r.record.join_subgraph_sig == "t1-t2"]
    w2_truth = np.array([r.record.true_log_card for r in w2_rows])
    before_w2, _ = adapter.forward_with_hooks([r.example for r in w2_rows], ())
    before_gold, _ = adapter.forward_with_hooks(golden_x, ())
    for name, d in deltas.items():
        adapter.apply_delta(name, d)
    after_w2, _ = adapter.forward_with_hooks([r.example for r in w2_rows], ())
    after_gold, _ = adapter.forward_with_hooks(golden_x, ())
    adapter.rollback()
    assert float(np.median(np.abs(after_w2 - w2_truth))) < float(np.median(np.abs(before_w2 - w2_truth))) * 0.45
    assert float(np.max(np.abs(after_gold - before_gold))) < 0.05

    preset = default_price_plan_critical_stages()
    assert preset[0].residual_clamp == 6.5 and preset[0].min_width == 2 and preset[0].max_width == 3
