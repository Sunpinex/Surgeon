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


def test_same_db_full_control_survives_missing_direction_and_restores_weights(tmp_path, monkeypatch):
    from dataclasses import replace
    from hashlib import sha256
    from wsp_card.runs import dev_fdkv_surgery as surgery

    monkeypatch.setattr(surgery, "DEFAULT_FFN_LAYER", "ffn")
    monkeypatch.setattr(surgery, "DEFAULT_HEAD_LAYER", "head")
    adapter = _SyntheticAdapter(seed=3)
    rows, golden, occurrences = _synthetic_dataset(adapter)
    for i, bad in enumerate(tuple(rows[20:])):
        # Two same-structure clean controls with the target's log truth.
        for j in range(2):
            ex = {name: tensor.clone() for name, tensor in rows[(2*i+j) % 20].example.items()}
            raw = adapter.forward_with_hooks([ex], ("head",))[1]["head"]["output"][0, 0]
            weight = adapter.head.weight[0]
            ex["skip"] += (1+math.log1p(bad.truth)-raw) * weight / weight.square().sum()
            uid = f"extra-{i}-{j}"
            record = replace(bad.record, uid=uid, aligned_feat_vec=np.array([0.5, 0.5]), model_input=ex)
            rows.append(replace(bad, record=record, example=ex, baseline=bad.truth, statement_id=uid))
    before = [layer.weight.clone() for layer in (adapter.ffn, adapter.head)]
    result = surgery.fit_same_db_development(adapter, rows, golden, occurrences, output=tmp_path, batch_size=11)
    assert result["clean_weights_restored"]
    assert all(torch.equal(layer.weight, w) for layer,w in zip((adapter.ffn,adapter.head),before))
    assert set(result["patches"]) == {"sequential_ffn_then_head_weighted", "sequential_ffn_then_head_underboost"}, result["skipped"]
    for receipt in result["patches"].values():
        data = (tmp_path / receipt["file"]).read_bytes()
        assert receipt["sha256"] == sha256(data).hexdigest() and receipt["bytes"] == len(data)
        assert receipt["support_mode"] == "full_support_development_control"
        assert set(load_lowrank_patch(tmp_path/receipt["file"])) == {"ffn","head"}
    assert len(result["skipped"]) == 2 and all(k.startswith("balanced_") for k in result["skipped"])
    assert result["diagnostics"]["golden_occurrences"] == sum(occurrences)
    assert result["diagnostics"]["support_groups"]["over_join4plus"]["matched_noncollision"] > 0


def test_same_db_matching_and_balance_require_correct_structure():
    from dataclasses import replace
    from wsp_card.runs import dev_fdkv_surgery as surgery

    adapter = _SyntheticAdapter()
    original, _, _ = _synthetic_dataset(adapter)
    rows, scores = [], {}
    for i, (sign, joins) in enumerate([(1,2),(1,4),(-1,2),(-1,4)]):
        for j in range(5):
            uid = f"{i}-{j}"
            row = original[0]
            rec = replace(row.record, uid=uid, join_subgraph_sig=f"shape{i}", num_joins=joins,
                          true_log_card=5.0, aligned_feat_vec=np.array([j/5.0, i/5.0]))
            rows.append(replace(row, record=rec, statement_id=uid, truth=math.exp(5)))
            scores[uid] = 5.0 + (sign*3 if j<3 else 0)
    evidence = surgery._SameDatabaseSupport(rows,scores)
    _, pairs, groups, profile = surgery._balanced_support(rows,evidence)
    assert all(len(v)==3 for v in groups.values())
    assert len(pairs) == 12 and all(g["selected"] == 3 for g in profile.values())
    for uid, matches in pairs.items():
        assert len(set(matches)) == 2
        assert all(evidence.structure[m] == evidence.structure[uid] and abs(evidence.error[m]) < 0.3 for m in matches)
    # Accurate rows from other structures cannot replace missing same-structure controls.
    minority = "3-4"
    smaller = surgery._SameDatabaseSupport([r for r in rows if r.record.uid != minority], scores)
    _, _, groups, profile = surgery._balanced_support(rows[:-1],smaller)
    assert profile["under_join4plus"]["matched_noncollision"] == 0 and not any(groups.values())


def test_same_db_empty_cv_folds_and_absent_clean_are_reported(monkeypatch):
    from dataclasses import replace
    from wsp_card.runs import dev_fdkv_surgery as surgery

    monkeypatch.setattr(surgery, "DEFAULT_FFN_LAYER", "ffn")
    adapter = _SyntheticAdapter()
    rows, golden, weights = _synthetic_dataset(adapter)
    rows = [replace(r,record=replace(r.record,join_subgraph_sig="one")) for r in rows[20:]]
    result = surgery.evaluate_support_5fold_cv(adapter,rows,set(),set(),golden,weights,
                                               ("head",None,HeadKVConfig(layer="head")))
    assert result["evaluated_folds"] == 0 and len(result["skipped_folds"]) == 5
    assert result["max_clean_p99"] is None and result["all_p99_geom_ratio"] is None


def test_same_db_immutable_patch_retries_and_conflicts(tmp_path):
    destination = tmp_path / "candidate.pt"
    delta = {"head": torch.tensor([[1., 2., 3.]])}
    first = save_lowrank_patch(destination, delta, immutable=True)
    second = save_lowrank_patch(destination, delta, immutable=True)
    assert first == second
    with pytest.raises(ValueError, match="existing candidate differs"):
        save_lowrank_patch(destination, {"head": -delta["head"]}, immutable=True)
    assert torch.allclose(load_lowrank_patch(destination)["head"], delta["head"].double())


def test_cv_with_nonempty_test_partitions_and_no_clean_rows(monkeypatch):
    from wsp_card.runs import dev_fdkv_surgery as surgery

    monkeypatch.setattr(surgery, "DEFAULT_FFN_LAYER", "ffn")
    adapter = _SyntheticAdapter()
    rows, golden, weights = _synthetic_dataset(adapter)
    high = rows[20:]
    result = surgery.evaluate_support_5fold_cv(adapter, high, set(), set(), golden, weights,
                                               ("head", None, HeadKVConfig(layer="head")))
    assert result["evaluated_folds"] == len({join_structure_fold(r.record.join_subgraph_sig) for r in high})
    assert result["all_p99_geom_ratio"] > 0 and result["max_clean_p99"] is None
    assert sum(f["held_rows"] for f in result["folds"]) == len(high)


def test_exact_input_classes_use_native_shapes_bytes_order_and_effective_pg():
    from types import SimpleNamespace
    from price.data import Example
    from wsp_card.runs.dev_fdkv_surgery import _exact_input_conflicts

    hist = np.array([[0.1, 0.9], [0.8, 0.2]], dtype="f8")
    table = [[1., 1., 1., 1.]]
    # Two distinguishable raw float32 PG inputs can collapse to the same final fused value.
    a = torch.tensor(10000., dtype=torch.float32)
    b = torch.nextafter(a, torch.tensor(float("inf")))
    pg = torch.tensor([a,b,a,a,a,a,80.], dtype=torch.float32)
    fused = (pg.reshape(-1,1).log1p() + 1).reshape(-1).numpy()
    assert a != b and fused[0].tobytes() == fused[1].tobytes()
    def row(h, fs, n, truth):
        return SimpleNamespace(example=Example((h, [], table, fs), n), truth=truth)
    rows = [row(hist, [], a, 1), row(hist + 1e-12, [], b, 20), row(hist, [], a, 1),
            row(hist[::-1].copy(), [], a, 1), row(hist, [[0.]*5], a, 1),
            row(hist[::-1].copy(), [], a, 1), row(hist, [], 80., 1)]
    keep, groups, conflicts = _exact_input_conflicts(rows, fused, bins=2)
    assert keep.tolist() == [False, False, False, True, True, True, True]
    assert (groups, conflicts) == (4,1)


def test_offline_exact_control_runs_both_real_native_arms_on_independent_weights(tmp_path, monkeypatch):
    from dataclasses import replace
    from hashlib import sha256
    from price.data import Example
    from price.model import PRICE, ModelConfig
    from wsp_card.adapters.price_adapter import PRICEAdapter
    from wsp_card.core.subquery_data import SubQueryRecord
    from wsp_card.runs import dev_fdkv_surgery as surgery
    from wsp_card.runs.gate1_data import SupportRow

    layer = "filter_encoder.blocks.0.feed_forward.net.2"
    monkeypatch.setattr(surgery, "DEFAULT_FFN_LAYER", layer)
    with torch.random.fork_rng():
        torch.manual_seed(3204)
        model = PRICE(ModelConfig.tiny(bins=4))
    # PG provides a controlled baseline signal, with a real nonzero path from the FFN.
    with torch.no_grad():
        model.final_linear1.weight.zero_()
        model.final_linear1.bias.zero_()
        model.final_linear1.weight[0,1] = 1.0
        model.final_linear1.weight[1,0] = 1.0
        model.final_linear1.bias[1] = 2.0
        model.final_linear2.weight.zero_()
        model.final_linear2.weight[0,:2] = torch.tensor([1.0, .1])
        model.final_linear2.bias.fill_(-.2)
    adapter = PRICEAdapter(model)
    rng = np.random.default_rng(1565)
    rows = []
    for idx in range(44):
        truth = 60 + idx % 8
        pg = truth * 18 if idx < 8 else truth/18 if idx<16 else truth
        if idx == 43:
            truth = 0
        features = (rng.random((2,4)), rng.random((2,4)),
                    np.array([[2.,.8,.8,.8],[3.,.5,.5,.5]]), rng.random((1,7)))
        ex = Example(features,pg)
        uid = f"source-{idx}"
        record = SubQueryRecord(uid,uid,"0","structure","filters",1,1,math.log(max(truth,1)),np.array([.5]),ex)
        rows.append(SupportRow(uid, "demo", record, ex, "layout", truth, float(pg), float(pg), 100_000, 2))
    repeated=rows[40]
    rows.extend([replace(repeated,statement_id="exact-conflict",truth=0,
                         record=replace(repeated.record,uid="exact-conflict",true_log_card=0.)),
                 replace(repeated,statement_id="exact-duplicate",record=replace(repeated.record,uid="exact-duplicate"))])
    before = {n:p.detach().clone() for n,p in model.named_parameters()}
    def prohibit_live_apply(*args, **kwargs):
        raise AssertionError("original adapter was edited")
    monkeypatch.setattr(adapter,"apply_delta",prohibit_live_apply)
    result = surgery.fit_isolated_exact_input_control(adapter, rows, [r.example for r in rows[18:22]],
                                                       [1,2,3,4],output=tmp_path,batch_size=8)
    assert result["production_merges"] == 0 and result["deployment_eligible"] is False
    assert result["clean_weights_restored"] and all(torch.equal(p,before[n]) for n,p in model.named_parameters())
    assert result["diagnostics"]["conflicting_classes"] == 1
    cut = result["diagnostics"]["cohorts"]
    assert cut["source"]["all"]["total"] == 46 and cut["excluded"]["all"]["total"] == 3
    assert cut["fit"]["zero_truth"]["total"] == 1 and cut["fit"]["all"]["total"] == 43
    assert cut["fit"]["positive_truth"]["over_log_gt_2"] == cut["fit"]["positive_truth"]["under_log_lt_minus_2"] == 8
    assert result["diagnostics"]["golden_occurrences"] == 10 and not result["skipped"]
    assert set(result["patches"]) == {"isolated_exact_input_sequential_ffn_then_head_weighted",
                                      "isolated_exact_input_sequential_ffn_then_head_underboost"}
    for receipt in result["patches"].values():
        path = tmp_path / receipt["file"]
        assert sha256(path.read_bytes()).hexdigest() == receipt["sha256"] and set(surgery.load_lowrank_patch(path)) == {layer,"final_linear2"}


def test_pre_fusion_sequential_and_no_soft_nullspace_ablation(tmp_path):
    from wsp_card.runs.dev_fdkv_surgery import (
        PreFusionStageConfig,
        fit_pre_fusion_sequential,
        load_lowrank_patch,
        save_lowrank_patch,
    )

    adapter = _SyntheticAdapter()
    rows, golden, weights = _synthetic_dataset(adapter)
    before = {name: mod.weight.detach().clone() for name, mod in adapter.get_surgical_targets().items()}

    deltas_p, metas_p = fit_pre_fusion_sequential(
        adapter, rows, golden, weights,
        [
            PreFusionStageConfig(layer="ffn", rank=4, lam_rel=1e-3, mu_rel=0.2, use_soft_nullspace=True),
            PreFusionStageConfig(layer="head", rank=1, lam_rel=1e-3, mu_rel=0.2, use_soft_nullspace=True),
        ],
        head_layer="head", batch_size=16,
    )
    deltas_nop, metas_nop = fit_pre_fusion_sequential(
        adapter, rows, golden, weights,
        [
            PreFusionStageConfig(layer="ffn", rank=4, lam_rel=1e-3, mu_rel=0.2, use_soft_nullspace=False),
        ],
        head_layer="head", batch_size=16,
    )
    # Weights must be cleanly restored after sequential fitting
    for name, mod in adapter.get_surgical_targets().items():
        assert torch.equal(mod.weight, before[name])
    assert set(deltas_p) == {"ffn", "head"} and len(metas_p) == 2
    assert metas_p[0]["lam"] > 0.0 and metas_nop[0]["lam"] == 0.0
    assert not torch.allclose(deltas_p["ffn"], deltas_nop["ffn"])

    patch_path = tmp_path / "pre_fusion.pt"
    receipt = save_lowrank_patch(patch_path, deltas_p)
    assert 0 < receipt["bytes"] < 500_000
    reloaded = load_lowrank_patch(patch_path)
    assert set(reloaded) == {"ffn", "head"}

