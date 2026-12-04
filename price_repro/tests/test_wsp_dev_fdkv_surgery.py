"""Unit tests for zero-backprop FD-KV surgery and sequential two-layer static patching."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.core.subquery_data import SubQueryRecord
from wsp_card.runs.dev_fdkv_surgery import (
    FFNKVConfig,
    HeadKVConfig,
    fit_ffn_finite_difference_kv,
    fit_head_kv,
    fit_sequential_ffn_then_head,
    golden_uncentered_covariance,
    join_structure_fold,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.runs.gate1_data import SupportRow


class _SyntheticAdapter(BaseCardAdapter):
    """Minimal two-layer adapter exposing one 3D intermediate FFN and one 2D final linear head."""

    def __init__(self, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.ffn = nn.Linear(16, 16, bias=True).eval()
        self.head = nn.Linear(16, 1, bias=True).eval()
        with torch.no_grad():
            # Block-diagonal FFN so dims 0..7 stay isolated from dims 8..15
            w = torch.zeros((16, 16))
            w[:8, :8] = torch.randn((8, 8), generator=gen) * 0.25
            w[8:, 8:] = torch.randn((8, 8), generator=gen) * 0.25
            self.ffn.weight.copy_(w)
            self.ffn.bias.zero_()
            self.head.weight.copy_(torch.randn((1, 16), generator=gen) * 0.35)
            self.head.bias.fill_(7.0)
        self.ffn.requires_grad_(False)
        self.head.requires_grad_(False)
        self._clean: dict[str, torch.Tensor] = {}

    def get_surgical_targets(self):
        return {"ffn": self.ffn, "head": self.head}

    def get_patchable_bottlenecks(self):
        return ["ffn"]

    @torch.no_grad()
    def forward_with_hooks(self, batch, capture_layers, hook_fns=None):
        assert not torch.is_grad_enabled()
        hooks = dict(hook_fns or {})
        x = torch.stack([ex["x"] for ex in batch])  # [B, 2, 16]
        mask = torch.ones((len(batch), 2), dtype=torch.bool)
        ffn_out = self.ffn(x)
        if "ffn" in hooks:
            ffn_out = hooks["ffn"](ffn_out.clone())
        head_in = torch.relu(ffn_out[:, 0]) + torch.stack([ex["skip"] for ex in batch])
        raw = self.head(head_in)
        if "head" in hooks:
            raw = hooks["head"](raw.clone())
        captures = {}
        if "ffn" in capture_layers:
            captures["ffn"] = {"input": x.clone(), "output": ffn_out.clone(), "valid_mask": mask}
        if "head" in capture_layers:
            captures["head"] = {"input": head_in.clone(), "output": raw.clone(), "valid_mask": mask[:, 0]}
        cards = np.expm1(raw.squeeze(-1).double().numpy() - 1.0)
        return np.log(np.maximum(1.0, cards)), captures

    @torch.no_grad()
    def predict_cardinalities(self, batch, *, hook_fns=None):
        logs, _ = self.forward_with_hooks(batch, (), hook_fns)
        return np.exp(logs)

    @torch.no_grad()
    def apply_delta(self, layer_name, delta_W):
        layer = self.get_surgical_targets()[layer_name]
        if layer_name not in self._clean:
            self._clean[layer_name] = layer.weight.detach().clone()
        layer.weight.add_(delta_W.detach().to(layer.weight))

    @torch.no_grad()
    def rollback(self):
        targets = self.get_surgical_targets()
        for name, weight in self._clean.items():
            targets[name].weight.copy_(weight)
        self._clean.clear()


def _synthetic_dataset(adapter: _SyntheticAdapter):
    gen = torch.Generator().manual_seed(7)
    # Orthogonal Golden subspace (dims 0..7) vs error subspace (dims 8..15)
    golden_examples = []
    for _ in range(24):
        x = torch.zeros((2, 16))
        x[:, :8] = torch.randn((2, 8), generator=gen)
        golden_examples.append({"x": x, "skip": torch.zeros(16)})
    golden_occ = [2] * len(golden_examples)

    rows = []
    # Clean rows aligned with Golden subspace
    for i in range(20):
        x = torch.zeros((2, 16))
        x[:, :8] = torch.randn((2, 8), generator=gen)
        ex = {"x": x, "skip": torch.zeros(16)}
        pred_log = float(adapter.forward_with_hooks([ex], ())[0][0])
        truth = max(1.0, math.exp(pred_log))
        rec = SubQueryRecord(f"c{i}", f"r{i}", "0", f"sig_{i % 5}", "f", 2, 1, math.log(truth), np.zeros(2), ex)
        rows.append(SupportRow(f"c{i}", "db", rec, ex, "l", truth, truth, pred_log + 1.0, 1e9, 2))

    # High-error overestimate rows living in dims 8..15 + skip bias
    for i in range(16):
        x = torch.zeros((2, 16))
        x[:, 8:] = torch.randn((2, 8), generator=gen) + 1.5
        skip = torch.zeros(16)
        skip[8:] = 1.2
        ex = {"x": x, "skip": skip}
        pred_log = float(adapter.forward_with_hooks([ex], ())[0][0])
        true_log = max(0.5, pred_log - 3.0)
        truth = math.exp(true_log)
        rec = SubQueryRecord(f"b{i}", f"rb{i}", "0", f"sig_{i % 5}", "f", 4, 1, true_log, np.ones(2), ex)
        rows.append(SupportRow(f"b{i}", "db", rec, ex, "l", truth, math.exp(pred_log), pred_log + 1.0, 1e9, 4))

    return rows, golden_examples, golden_occ


def test_sequential_fdkv_reduces_error_protects_golden_and_roundtrips(tmp_path):
    adapter = _SyntheticAdapter(seed=3)
    rows, golden_examples, golden_occ = _synthetic_dataset(adapter)
    orig_ffn = adapter.ffn.weight.detach().clone()
    orig_head = adapter.head.weight.detach().clone()

    base_gold_logs, _ = adapter.forward_with_hooks(golden_examples, ())
    bad_examples = [r.example for r in rows if r.statement_id.startswith("b")]
    bad_truth = np.array([r.record.true_log_card for r in rows if r.statement_id.startswith("b")])
    base_bad_err = float(np.mean(np.abs(adapter.forward_with_hooks(bad_examples, ())[0] - bad_truth)))

    c0_ffn, count_first = golden_uncentered_covariance(adapter, golden_examples, golden_occ, "ffn", token_mode="first")
    _, count_all = golden_uncentered_covariance(adapter, golden_examples, golden_occ, "ffn", token_mode="all")
    assert count_first == 48 and count_all == 96

    ffn_cfg = FFNKVConfig(layer="ffn", token_mode="first", lam=1e-4, anchor_weight=1.0, mu_rel=0.05, rank=4, truth_gap=10.0)
    head_cfg = HeadKVConfig(layer="head", weight_mode="high_error_weighted", lam=1e-4, mu_rel=0.2)

    # Single-layer FFN FD-KV
    d_ffn, meta_ffn = fit_ffn_finite_difference_kv(adapter, rows, set(), c0_ffn, ffn_cfg, head_layer="head")
    assert meta_ffn["valid_fd_samples"] > 0
    assert d_ffn.shape == adapter.ffn.weight.shape

    # Single-layer Head KV
    c0_head, _ = golden_uncentered_covariance(adapter, golden_examples, golden_occ, "head")
    d_head, meta_head = fit_head_kv(adapter, rows, set(), c0_head, head_cfg)
    assert meta_head["edit_rows"] == len(rows)
    assert d_head.shape == adapter.head.weight.shape

    # Sequential two-layer surgery must leave clean weights intact after rollback
    deltas, seq_meta = fit_sequential_ffn_then_head(
        adapter, rows, set(), golden_examples, golden_occ, ffn_cfg, head_cfg,
    )
    assert torch.equal(adapter.ffn.weight, orig_ffn)
    assert torch.equal(adapter.head.weight, orig_head)
    assert set(deltas) == {"ffn", "head"}
    assert "stage1_ffn" in seq_meta and "stage2_head" in seq_meta

    # Compact low-rank save/load round-trip (< 500 KB) and actual error reduction with protected Golden
    patch_file = tmp_path / "seq-patch.pt"
    receipt = save_lowrank_patch(patch_file, deltas)
    assert 0 < receipt["bytes"] < 500_000
    assert receipt["ranks"]["head"] == 1
    reloaded = load_lowrank_patch(patch_file)
    for name, d in deltas.items():
        assert torch.allclose(reloaded[name], d.cpu(), atol=1e-5, rtol=1e-4)

    try:
        for name, d in reloaded.items():
            adapter.apply_delta(name, d)
        new_bad_err = float(np.mean(np.abs(adapter.forward_with_hooks(bad_examples, ())[0] - bad_truth)))
        new_gold_logs, _ = adapter.forward_with_hooks(golden_examples, ())
        gold_drift = float(np.max(np.abs(new_gold_logs - base_gold_logs)))
    finally:
        adapter.rollback()

    assert torch.equal(adapter.ffn.weight, orig_ffn)
    assert torch.equal(adapter.head.weight, orig_head)
    assert new_bad_err < base_bad_err * 0.7
    assert gold_drift < 0.05
    assert 0 <= join_structure_fold("a|b|c") < 5
