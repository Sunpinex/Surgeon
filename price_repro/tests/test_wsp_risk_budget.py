"""Unit tests for three-tier unlabeled risk-budgeted WSP-Card (Track A, Track B, Step-5 Gate)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from wsp_card import (
    AutoCalibrateConfig,
    BaseCardAdapter,
    FactorizedSketchConfig,
    PreFusionStageConfig,
    RiskAcceptanceGate,
    acceptance_gate_for_risk_profile,
    auto_calibrate_pre_fusion,
    factorize_lowrank_patch,
    fit_pre_fusion_stage,
    reconstruct_lowrank_deltas,
)


class _NonlinearMLPAdapter(BaseCardAdapter):
    """Compact nonlinear Sigmoid-head adapter for testing 2-pass zero-backprop refinement."""

    def __init__(self, d_in: int = 32, d_hid: int = 48, seed: int = 7):
        g = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.out = nn.Linear(d_hid, 1)
        for mod in (self.fc1, self.fc2, self.out):
            nn.init.normal_(mod.weight, mean=0.0, std=0.2, generator=g)
            nn.init.zeros_(mod.bias)
            for p in mod.parameters():
                p.requires_grad_(False)
        self._targets = {"fc1": self.fc1, "fc2": self.fc2, "out": self.out}
        self._orig = {k: v.weight.detach().clone() for k, v in self._targets.items()}

    def get_surgical_targets(self):
        return dict(self._targets)

    def get_patchable_bottlenecks(self):
        return ("fc2",)

    def default_head_layer(self) -> str:
        return "out"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        return ("fc1", "fc2")

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str):
        return None

    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
        hooks = hook_fns or {}
        x = torch.stack([ex for ex in batch], dim=0).float()
        caps = {}

        h1_in = x
        h1_out = self.fc1(h1_in)
        if "fc1" in hooks:
            h1_out = hooks["fc1"](h1_out)
        if "fc1" in capture_layers:
            caps["fc1"] = {"input": h1_in, "output": h1_out, "valid_mask": torch.ones(len(batch), dtype=torch.bool)}

        h2_in = torch.nn.functional.gelu(h1_out)
        h2_out = self.fc2(h2_in)
        if "fc2" in hooks:
            h2_out = hooks["fc2"](h2_out)
        if "fc2" in capture_layers:
            caps["fc2"] = {"input": h2_in, "output": h2_out, "valid_mask": torch.ones(len(batch), dtype=torch.bool)}

        o_in = torch.nn.functional.gelu(h2_out)
        o_out = self.out(o_in)
        if "out" in hooks:
            o_out = hooks["out"](o_out)
        if "out" in capture_layers:
            caps["out"] = {"input": o_in, "output": o_out, "valid_mask": torch.ones(len(batch), dtype=torch.bool)}

        preds = 18.0 * torch.sigmoid(o_out[:, 0])
        return preds.cpu().numpy().astype(np.float64), caps

    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        self._targets[layer_name].weight.data.add_(delta_W.to(self._targets[layer_name].weight))

    def rollback(self) -> None:
        for k, w in self._orig.items():
            self._targets[k].weight.data.copy_(w)


class _NarrowBottleneckFoldingAdapter(BaseCardAdapter):
    """Synthetic 1-D bottleneck adapter with non-monotonic post-fusion folding ceiling."""

    def __init__(self, d_in: int = 48, d_up: int = 64, d_post: int = 128, seed: int = 11):
        g = torch.Generator().manual_seed(seed)
        self.linear = nn.Linear(d_in, d_up)
        self.output = nn.Linear(d_up, 1)
        self.final_linear1 = nn.Linear(2, d_post)
        self.final_linear2 = nn.Linear(d_post, 1)
        for mod in (self.linear, self.output, self.final_linear1, self.final_linear2):
            nn.init.normal_(mod.weight, mean=0.0, std=0.18, generator=g)
            nn.init.zeros_(mod.bias)
            for p in mod.parameters():
                p.requires_grad_(False)
        # Folding ceiling on the positive branch (max output gain <= 0.35 via soft cap),
        # while negative output (rt_out < -1.5) routes into fresh Golden-orthogonal ReLU units.
        with torch.no_grad():
            self.final_linear1.weight.zero_()
            self.final_linear1.bias.zero_()
            self.final_linear1.weight[:32, 0] = 1.0
            self.final_linear1.bias[:32] = 0.0
            self.final_linear1.weight[32:64, 0] = 1.0
            self.final_linear1.bias[32:64] = -0.35
            self.final_linear1.weight[64:, 0] = -1.0
            self.final_linear1.bias[64:] = -1.5
            self.final_linear2.weight.zero_()
            # +1 then -1 at +0.35 creates a flat saturation ceiling at +0.35 for all rt_out >= 0.35
            self.final_linear2.weight[0, :32] = 0.03
            self.final_linear2.weight[0, 32:64] = -0.03
            self.final_linear2.weight[0, 64:] = 0.0
            self.final_linear2.bias.fill_(5.0)

        self._targets = {
            "linear": self.linear,
            "output": self.output,
            "final_linear2": self.final_linear2,
        }
        self._orig = {k: v.weight.detach().clone() for k, v in self._targets.items()}

    def get_surgical_targets(self):
        return dict(self._targets)

    def get_patchable_bottlenecks(self):
        return ("output",)

    def default_head_layer(self) -> str:
        return "final_linear2"

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        return ("linear", "output")

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str):
        if head_layer == "final_linear2":
            return np.log(np.maximum(1.0, np.asarray(truth_cards, dtype=np.float64)))
        return None

    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
        hooks = hook_fns or {}
        x = torch.stack([ex[0] for ex in batch], dim=0).float()
        pg_log = torch.tensor([float(ex[1]) for ex in batch], dtype=torch.float32).unsqueeze(1)
        caps = {}

        lin_out = self.linear(x)
        if "linear" in hooks:
            lin_out = hooks["linear"](lin_out)
        if "linear" in capture_layers:
            caps["linear"] = {"input": x, "output": lin_out, "valid_mask": torch.ones(len(batch), dtype=torch.bool)}

        rt_in = torch.nn.functional.elu(lin_out)
        rt_out = self.output(rt_in)
        if "output" in hooks:
            rt_out = hooks["output"](rt_out)
        if "output" in capture_layers:
            caps["output"] = {"input": rt_in, "output": rt_out, "valid_mask": torch.ones(len(batch), dtype=torch.bool)}

        fused = torch.cat([rt_out, pg_log], dim=1)
        post_in = torch.relu(self.final_linear1(fused))
        head_out = self.final_linear2(post_in)
        if "final_linear2" in hooks:
            head_out = hooks["final_linear2"](head_out)
        if "final_linear2" in capture_layers:
            caps["final_linear2"] = {
                "input": post_in,
                "output": head_out,
                "valid_mask": torch.ones(len(batch), dtype=torch.bool),
            }

        return head_out[:, 0].cpu().numpy().astype(np.float64), caps

    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        self._targets[layer_name].weight.data.add_(delta_W.to(self._targets[layer_name].weight))

    def rollback(self) -> None:
        for k, w in self._orig.items():
            self._targets[k].weight.data.copy_(w)


def test_risk_profile_presets_and_strict_backward_compatibility():
    assert AutoCalibrateConfig.for_risk_profile("strict") == AutoCalibrateConfig()
    bal = AutoCalibrateConfig.for_risk_profile("balanced")
    agg = AutoCalibrateConfig.for_risk_profile("aggressive")

    assert bal.max_golden_rms > AutoCalibrateConfig().max_golden_rms
    assert agg.max_golden_rms > bal.max_golden_rms
    assert bal.max_golden_p99_diff > AutoCalibrateConfig().max_golden_p99_diff
    assert agg.max_golden_p99_diff > bal.max_golden_p99_diff
    assert bal.clean_drift_weight < AutoCalibrateConfig().clean_drift_weight
    assert agg.clean_drift_weight < bal.clean_drift_weight
    assert bal.golden_rms_weight < AutoCalibrateConfig().golden_rms_weight
    assert agg.golden_rms_weight < bal.golden_rms_weight
    assert bal.clean_anchor_threshold == 0.35
    assert agg.clean_anchor_threshold == 0.35
    assert bal.num_refinement_passes == 2
    assert agg.num_refinement_passes == 2
    assert bal.enforce_lowrank_parity is True
    assert agg.enforce_lowrank_parity is True
    assert bal.ru_allow_uncapped_unfold is True and bal.ru_try_polish is True
    with pytest.raises(ValueError):
        AutoCalibrateConfig.for_risk_profile("unknown")

    assert FactorizedSketchConfig.for_risk_profile("strict") == FactorizedSketchConfig()
    sb = FactorizedSketchConfig.for_risk_profile("balanced")
    sa = FactorizedSketchConfig.for_risk_profile("aggressive")
    assert sb.output_deadzone < FactorizedSketchConfig().output_deadzone
    assert sa.output_deadzone < sb.output_deadzone
    assert sa.mu_rel < sb.mu_rel < FactorizedSketchConfig().mu_rel
    with pytest.raises(ValueError):
        FactorizedSketchConfig.for_risk_profile("invalid")


def test_step5_risk_acceptance_gate_thresholds():
    g_strict = acceptance_gate_for_risk_profile("strict")
    g_bal = acceptance_gate_for_risk_profile("balanced")
    g_agg = acceptance_gate_for_risk_profile("aggressive")

    assert isinstance(g_strict, RiskAcceptanceGate)
    assert g_strict.evaluate(golden_same_regressions=0, golden_same_total=500, golden_q50_ratio=1.005).passed is True
    assert g_strict.evaluate(golden_same_regressions=1, golden_same_total=500, golden_q50_ratio=1.005).passed is False
    assert g_strict.evaluate(golden_same_regressions=0, golden_same_total=500, golden_q50_ratio=1.015).passed is False

    # 5/500 = 1.0% passes balanced, 6/500 = 1.2% fails balanced but passes aggressive
    assert g_bal.evaluate(golden_same_regressions=5, golden_same_total=500, golden_q50_ratio=1.025).passed is True
    assert g_bal.evaluate(golden_same_regressions=6, golden_same_total=500, golden_q50_ratio=1.025).passed is False
    assert g_bal.evaluate(
        golden_same_regressions=2,
        golden_same_total=500,
        golden_cross_regressions=3,
        golden_cross_total=200,
        golden_q50_ratio=1.01,
    ).passed is False  # 3/200 = 1.5% > 1.0%

    assert g_agg.evaluate(
        golden_same_regressions=14,
        golden_same_total=500,
        golden_cross_regressions=6,
        golden_cross_total=200,
        golden_q50_ratio=1.055,
    ).passed is True
    assert g_agg.evaluate(golden_same_regressions=16, golden_same_total=500, golden_q50_ratio=1.02).passed is False

    g_cost = acceptance_gate_for_risk_profile("balanced", require_nonpositive_cost_change=True)
    assert g_cost.evaluate(
        golden_same_regressions=1, golden_same_total=500, golden_q50_ratio=1.01, total_cost_change_pct=+0.2
    ).passed is False


def test_decoupled_clean_threshold_preserves_anchors_when_deadzone_changes():
    adapter = _NonlinearMLPAdapter(d_in=16, d_hid=24, seed=3)
    rng = np.random.default_rng(3)
    xs = [torch.tensor(rng.normal(0.0, 1.0, size=16), dtype=torch.float32) for _ in range(90)]
    base_logs, _ = adapter.forward_with_hooks(xs, ())

    rows = []
    for i, x in enumerate(xs):
        if i < 30:
            # Clean rows: |err| ~ 0.25 (between 0.20 and 0.35)
            t_log = float(base_logs[i]) + 0.25
        elif i < 60:
            # Moderate bad rows: |err| ~ 0.60
            t_log = float(base_logs[i]) + 0.60
        else:
            # Severe bad rows: |err| ~ 2.5
            t_log = float(base_logs[i]) + 2.5
        rows.append(SimpleNamespace(example=x, truth=float(np.exp(t_log)), table_count=3, statement_id=f"r{i}"))

    gd_ex = [torch.tensor(rng.normal(0.0, 1.0, size=16), dtype=torch.float32) for _ in range(40)]

    # Coupled mode with deadzone=0.80 mistakenly counts the 30 moderate-bad rows (err=0.60) as clean anchors!
    _, meta_coupled = fit_pre_fusion_stage(
        adapter,
        rows,
        gd_ex,
        [1.0] * len(gd_ex),
        PreFusionStageConfig(
            layer="fc2",
            rank=8,
            lam_rel=1e-3,
            mu_rel=0.05,
            error_threshold=0.80,
            deadzone_threshold=0.80,
            clean_threshold=0.35,
            decouple_clean_threshold=False,
        ),
        head_layer="out",
        batch_size=32,
    )
    # Decoupled mode keeps clean anchors strictly at |err| < 0.35 (30 rows, not 60)!
    _, meta_decoupled = fit_pre_fusion_stage(
        adapter,
        rows,
        gd_ex,
        [1.0] * len(gd_ex),
        PreFusionStageConfig(
            layer="fc2",
            rank=8,
            lam_rel=1e-3,
            mu_rel=0.05,
            error_threshold=0.80,
            deadzone_threshold=0.80,
            clean_threshold=0.35,
            decouple_clean_threshold=True,
        ),
        head_layer="out",
        batch_size=32,
    )
    assert meta_coupled["clean_anchors"] == 60
    assert meta_decoupled["clean_anchors"] == 30

    # And when error/deadzone drops to 0.20, decoupled mode STILL retains the 30 clean anchors (|err|<0.35)!
    _, meta_low_dz = fit_pre_fusion_stage(
        adapter,
        rows,
        gd_ex,
        [1.0] * len(gd_ex),
        PreFusionStageConfig(
            layer="fc2",
            rank=8,
            lam_rel=1e-3,
            mu_rel=0.05,
            error_threshold=0.20,
            deadzone_threshold=0.20,
            clean_threshold=0.35,
            decouple_clean_threshold=True,
        ),
        head_layer="out",
        batch_size=32,
    )
    assert meta_low_dz["clean_anchors"] == 30


def test_risk_budget_pass2_refinement_and_lowrank_parity():
    adapter = _NonlinearMLPAdapter(d_in=32, d_hid=48, seed=19)
    rng = np.random.default_rng(19)
    # Coherent orthogonal subspaces: Golden lives in dims 0..15, drifted bad queries live in dims 16..31
    gd_ex = []
    for _ in range(80):
        v = np.zeros(32, dtype=np.float32)
        v[:16] = 1.5 + rng.normal(0.0, 0.35, size=16)
        gd_ex.append(torch.tensor(v))

    sup_ex = []
    for i in range(100):
        v = np.zeros(32, dtype=np.float32)
        if i < 70:
            v[16:] = 1.5 + rng.normal(0.0, 0.35, size=16)
        else:
            v[:16] = 1.5 + rng.normal(0.0, 0.35, size=16)
        sup_ex.append(torch.tensor(v))

    base_sup, _ = adapter.forward_with_hooks(sup_ex, ())
    base_gd, _ = adapter.forward_with_hooks(gd_ex, ())
    rows = []
    for i, x in enumerate(sup_ex):
        target_log = min(17.2, float(base_sup[i]) + 3.2) if i < 70 else float(base_sup[i])
        rows.append(SimpleNamespace(example=x, truth=float(np.exp(target_log)), table_count=3, statement_id=f"g{i}"))

    cfg = AutoCalibrateConfig.for_risk_profile(
        "balanced",
        max_rank=8,
        lam_grid=(1e-4, 1e-3),
        mu_grid=(0.005, 0.02),
        deadzone_grid=(0.30,),
        pure_golden_options=(True,),
    )
    deltas, rep = auto_calibrate_pre_fusion(adapter, rows, gd_ex, [1.0] * len(gd_ex), config=cfg, batch_size=32)
    assert rep["status"] == "calibrated"
    assert rep["risk_profile"] == "balanced"
    assert deltas

    # Verify adapter rolled back cleanly after calibration
    chk_gd_clean, _ = adapter.forward_with_hooks(gd_ex, ())
    assert np.max(np.abs(chk_gd_clean - base_gd)) < 1e-6

    # Verify exact float32 rank-max_rank deployment parity (calibrated == serialized/reconstructed)
    payload, raw = factorize_lowrank_patch(deltas, max_rank=cfg.max_rank)
    reconstructed = reconstruct_lowrank_deltas(payload)
    assert len(raw) < 500_000
    for k in deltas:
        max_diff = float(torch.max(torch.abs(deltas[k] - reconstructed[k])).item())
        assert max_diff < 1e-6, f"Low-rank parity mismatch on {k}: {max_diff}"

    # Apply patch and confirm large error reduction + bounded Golden drift
    for k, dw in deltas.items():
        adapter.apply_delta(k, dw)
    cand_sup, _ = adapter.forward_with_hooks(sup_ex, ())
    cand_gd, _ = adapter.forward_with_hooks(gd_ex, ())
    adapter.rollback()

    bad_targets = np.array([min(17.2, float(base_sup[i]) + 3.2) for i in range(70)])
    assert float(np.mean(np.abs(cand_sup[:70] - bad_targets))) < float(np.mean(np.abs(base_sup[:70] - bad_targets))) * 0.55
    gd_rms = float(np.sqrt(np.mean((cand_gd - base_gd) ** 2)))
    assert gd_rms <= cfg.max_golden_rms * 1.25


def test_narrow_bottleneck_competes_head_to_head_under_relaxed_budget():
    adapter = _NarrowBottleneckFoldingAdapter(d_in=48, d_up=64, d_post=128, seed=23)
    rng = np.random.default_rng(23)

    gd_ex = []
    for _ in range(80):
        v = np.zeros(48, dtype=np.float32)
        v[:24] = 1.5 + rng.normal(0.0, 0.35, size=24)
        gd_ex.append((torch.tensor(v), float(rng.uniform(2.0, 8.0))))

    sup_ex = []
    for i in range(120):
        v = np.zeros(48, dtype=np.float32)
        if i < 80:
            v[24:] = 1.5 + rng.normal(0.0, 0.35, size=24)
        else:
            v[:24] = 1.5 + rng.normal(0.0, 0.35, size=24)
        sup_ex.append((torch.tensor(v), float(rng.uniform(2.0, 8.0))))

    base_sup, _ = adapter.forward_with_hooks(sup_ex, ())
    rows = []
    for i, ex in enumerate(sup_ex):
        target_log = float(base_sup[i]) + 3.0 if i < 80 else float(base_sup[i])
        rows.append(SimpleNamespace(example=ex, truth=float(np.exp(target_log)), table_count=3, statement_id=f"b{i}"))

    cfg = AutoCalibrateConfig.for_risk_profile(
        "balanced",
        lam_grid=(1e-4,),
        mu_grid=(0.015,),
        deadzone_grid=(0.30,),
        pure_golden_options=(True,),
        ru_try_polish=False,
    )
    deltas, rep = auto_calibrate_pre_fusion(adapter, rows, gd_ex, [1.0] * len(gd_ex), config=cfg, batch_size=32)
    assert rep["bottleneck_triple"] == ["linear", "output", "final_linear2"]
    # Even when sequential trials pass the relaxed budget, Route-and-Unfold MUST run and compete!
    assert any(t.get("mode") == "route_and_unfold" for t in rep["trials"])
    assert rep["status"] == "calibrated_bottleneck_route_and_unfold"
    assert deltas
