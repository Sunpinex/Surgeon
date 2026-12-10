"""Unit tests for the model-agnostic continual learning & model-editing baselines."""
from __future__ import annotations

import numpy as np
import torch

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNExample
from price.sql import parse_sql
from tests.test_wsp_alece_adapter import (
    _build_alece_adapter,
    _make_alece_synthetic_workload,
    _make_demo_stats,
)
from tools.wsp_baselines import (
    _restore_state,
    apply_full_state_delta,
    fit_adam_nscl_ogd_baseline,
    fit_adamw_matched_baseline,
    fit_alphaedit_style_baseline,
    fit_ddup_baseline,
    fit_ewc_lwf_baseline,
    fit_full_ft_lwf_baseline,
    fit_limao_modular_baseline,
    fit_lora_matched_baseline,
)
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.core.subquery_data import make_subquery_record


class _Row:
    def __init__(self, rec, ex, truth):
        self.record = rec
        self.example = ex
        self.truth = float(truth)
        self.table_count = rec.num_joins + 1


def _state_snap(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_state_identical(model: torch.nn.Module, snap: dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    assert set(cur) == set(snap)
    for k, orig in snap.items():
        assert torch.equal(cur[k], orig), f"parameter {k} drifted after fitter rollback"


def test_all_six_baselines_on_alece_preserve_clean_weights_and_reduce_error():
    stats = _make_demo_stats()
    featurizer, adapter = _build_alece_adapter(stats, seed=13)
    with torch.no_grad():
        adapter.model.regressor[0].weight.mul_(0.05)
        adapter.model.regressor[2].weight.mul_(0.05)
        adapter.model.regressor[4].weight.mul_(0.05)
        adapter.model.regressor[0].weight[0, adapter.model.config.d_model + 2] = 1.2
        adapter.model.regressor[2].weight[0, 0] = 1.2
        adapter.model.regressor[4].weight[0, 0] = 1.4
    rows, gd_ex, gd_w, bad_ex, bad_truth = _make_alece_synthetic_workload(featurizer, adapter, seed=13)
    clean_snap = _state_snap(adapter.model)

    base_bad_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    base_mae = float(np.mean(np.abs(base_bad_lp - np.log(np.maximum(1.0, bad_truth)))))
    assert base_mae > 2.0

    for name, fn in [
        ("ewc_lwf", lambda: fit_ewc_lwf_baseline(adapter, rows, gd_ex, gd_w, steps=35, lr=1e-3, ewc_lambda=100.0, fisher_samples=64)),
        ("adam_nscl_ogd", lambda: fit_adam_nscl_ogd_baseline(adapter, rows, gd_ex, gd_w, steps=35, lr=2e-3, lam_rel=1e-3)),
        ("alphaedit_style", lambda: fit_alphaedit_style_baseline(adapter, rows, gd_ex, gd_w, svd_threshold=1e-2, mu_rel=0.10)),
        ("adamw_lwf", lambda: fit_adamw_matched_baseline(adapter, rows, gd_ex, gd_w, steps=35, lr=1e-3)),
        ("lora_lwf", lambda: fit_lora_matched_baseline(adapter, rows, gd_ex, gd_w, steps=35, lr=2e-3)),
    ]:
        deltas, meta = fn()
        _assert_state_identical(adapter.model, clean_snap)
        assert deltas, f"{name} returned empty deltas"
        assert all(torch.isfinite(d).all() for d in deltas.values()), f"{name} non-finite delta"
        if name == "alphaedit_style":
            assert meta["uses_backprop"] is False
        else:
            assert meta["uses_backprop"] is True

        for lname, d in deltas.items():
            adapter.apply_delta(lname, d)
        after_lp, _ = adapter.forward_with_hooks(bad_ex, ())
        after_mae = float(np.mean(np.abs(after_lp - np.log(np.maximum(1.0, bad_truth)))))
        adapter.rollback()
        _assert_state_identical(adapter.model, clean_snap)
        assert after_mae < base_mae, f"{name} failed to reduce synthetic error ({after_mae:.3f} >= {base_mae:.3f})"

    # Full-FT + LwF returns full state delta and restores bit-exact clean state
    state_delta, full_bytes, full_meta = fit_full_ft_lwf_baseline(
        adapter, rows, gd_ex, gd_w, steps=30, lr=5e-4
    )
    _assert_state_identical(adapter.model, clean_snap)
    assert full_bytes > 100_000 and full_meta["uses_backprop"] is True
    snap2 = apply_full_state_delta(adapter.model, state_delta)
    after_full_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    after_full_mae = float(np.mean(np.abs(after_full_lp - np.log(np.maximum(1.0, bad_truth)))))
    _restore_state(adapter.model, snap2)
    _assert_state_identical(adapter.model, clean_snap)
    assert after_full_mae < base_mae

    # DDUp (SIGMOD 2023): OOD KS detection + teacher-student distillation update
    ddup_delta, ddup_bytes, ddup_meta = fit_ddup_baseline(
        adapter, rows, gd_ex, gd_w, steps=35, lr=5e-4, alpha_kd=0.70
    )
    _assert_state_identical(adapter.model, clean_snap)
    assert ddup_meta["ood_detected"] is True
    assert ddup_bytes > 100_000 and ddup_meta["uses_backprop"] is True
    snap3 = apply_full_state_delta(adapter.model, ddup_delta)
    after_ddup_lp, _ = adapter.forward_with_hooks(bad_ex, ())
    after_ddup_mae = float(np.mean(np.abs(after_ddup_lp - np.log(np.maximum(1.0, bad_truth)))))
    _restore_state(adapter.model, snap3)
    _assert_state_identical(adapter.model, clean_snap)
    assert after_ddup_mae < base_mae

    # LIMAO (PVLDB 2025): frozen backbone + modular attention composition + replay
    limao_wrap, limao_bytes, limao_meta = fit_limao_modular_baseline(
        adapter, rows, gd_ex, gd_w, steps=80, lr=3e-3, num_modules=4
    )
    _assert_state_identical(adapter.model, clean_snap)
    assert limao_bytes > 0 and limao_meta["adds_runtime_module"] is True
    after_limao_cards = limao_wrap.predict_cardinalities(bad_ex)
    after_limao_mae = float(np.mean(np.abs(np.log(np.maximum(1.0, after_limao_cards)) - np.log(np.maximum(1.0, bad_truth)))))
    _assert_state_identical(adapter.model, clean_snap)
    assert after_limao_mae < base_mae


def test_baselines_run_cleanly_on_mscn_adapter():
    torch.manual_seed(7)
    model = MSCN(sample_dim=8, predicate_dim=6, join_dim=4, hidden=16, log_max=14.0, encoding_id="enc-test")
    adapter = MSCNAdapter(model, device="cpu")
    clean_snap = _state_snap(adapter.model)

    rng = np.random.default_rng(7)
    stats = _make_demo_stats()
    q = parse_sql("SELECT COUNT(*) FROM fact, dim WHERE fact.dim_id = dim.id AND fact.x >= 10", stats.schema)

    def _mk_ex(scale: float) -> MSCNExample:
        return MSCNExample(
            samples=(rng.uniform(0.0, scale, (2, 8))).astype(np.float32),
            predicates=(rng.uniform(0.0, scale, (2, 6))).astype(np.float32),
            joins=(rng.uniform(0.0, scale, (1, 4))).astype(np.float32),
        )

    gd_ex = [_mk_ex(0.5) for _ in range(24)]
    rows = []
    for i in range(36):
        ex = _mk_ex(1.0 if i < 18 else 0.5)
        truth = 5000.0 if i < 18 else 50.0
        rec = make_subquery_record(f"m_{i}", 0, q, true_cardinality=int(truth), aligned_feat_vec=np.array([0.5]), model_input=ex, database="demo")
        rows.append(_Row(rec, ex, truth))

    for fn in [
        lambda: fit_ewc_lwf_baseline(adapter, rows, gd_ex, steps=15, fisher_samples=24),
        lambda: fit_adam_nscl_ogd_baseline(adapter, rows, gd_ex, steps=15, lam_rel=1e-2),
        lambda: fit_alphaedit_style_baseline(adapter, rows, gd_ex, svd_threshold=1e-2, error_threshold=0.3),
        lambda: fit_adamw_matched_baseline(adapter, rows, gd_ex, steps=15),
        lambda: fit_lora_matched_baseline(adapter, rows, gd_ex, steps=15),
    ]:
        deltas, _meta = fn()
        _assert_state_identical(adapter.model, clean_snap)
        assert deltas and all(torch.isfinite(d).all() for d in deltas.values())

    state_delta, full_bytes, _meta = fit_full_ft_lwf_baseline(adapter, rows, gd_ex, steps=15)
    _assert_state_identical(adapter.model, clean_snap)
    assert full_bytes > 0 and state_delta

    ddup_delta, ddup_bytes, ddup_meta = fit_ddup_baseline(adapter, rows, gd_ex, steps=15)
    _assert_state_identical(adapter.model, clean_snap)
    assert ddup_meta["ood_detected"] is True and ddup_bytes > 0 and ddup_delta

    limao_wrap, limao_bytes, limao_meta = fit_limao_modular_baseline(adapter, rows, gd_ex, steps=20)
    _assert_state_identical(adapter.model, clean_snap)
    assert limao_bytes > 0 and limao_meta["feature_layer"] == "hidden_layer"
    preds_l = limao_wrap.predict_cardinalities(gd_ex)
    assert preds_l.shape == (len(gd_ex),) and np.all(np.isfinite(preds_l))
