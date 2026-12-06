"""Stage 1 (M1) Live PG 13.1 V7 development evaluation on same-db-xtable-r1 (val_judge + 700 Golden).

Strictly development-only: NEVER touches holdout_test!
Compares:
  - price (baseline)
  - old_fixed_wsp (equal-weight linear -> output, clamp=3.5)
  - prefusion_weighted_only (plan-critical weighted linear -> output, clamp=6.5, no unfolding)
  - Route-and-Unfold arms (Pre-Fusion Routing linear->output + 1024-D final_linear2 Nullspace Unfolding)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    PreFusionStageConfig,
    RouteAndUnfoldConfig,
    default_price_stages,
    fit_pre_fusion_sequential,
    fit_route_and_unfold,
    save_lowrank_patch,
)
from wsp_card.runs.gate3_judge import _ReplayCache

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


@torch.no_grad()
def run_stage1_eval(workload_dir: Path, out_dir: Path, *, mode: str = "r1"):
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt = json.loads((workload_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(receipt["stats_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    sup_stmts, _, sup_map = hh.load_role_db(workload_dir / "support/evidence.sqlite", stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    val_stmts, val_roots, val_map = hh.load_role_db(workload_dir / "val_judge/evidence.sqlite", stats)
    val_rows = hh.build_support_rows(val_stmts, val_map, stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(workload_dir / "golden/evidence.sqlite", stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_4x = gd_tpcds_multi + list(imdb_multi)
    gd_w_4x = [1] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    gd_w_8x = [1] * len(gd_tpcds_multi) + [int(8 * w) for w in imdb_weights]
    gd_w_12x = [1] * len(gd_tpcds_multi) + [int(12 * w) for w in imdb_weights]
    gd_w_16x = [1] * len(gd_tpcds_multi) + [int(16 * w) for w in imdb_weights]
    gd_w_24x = [1] * len(gd_tpcds_multi) + [int(24 * w) for w in imdb_weights]
    gd_w_48x = [1] * len(gd_tpcds_multi) + [int(48 * w) for w in imdb_weights]

    val_exs = [r.example for r in val_rows]
    val_truth = np.array([r.truth for r in val_rows], dtype=np.float64)
    is_w2_date = np.array([r.table_count == 2 and "date_dim" in r.record.join_subgraph_sig for r in val_rows])
    is_w3_date = np.array([r.table_count == 3 and "date_dim" in r.record.join_subgraph_sig for r in val_rows])
    is_w5 = np.array([r.table_count == 5 for r in val_rows])

    patches: dict[str, tuple[dict[str, torch.Tensor], dict, int]] = {}

    if mode == "r1":
        # 1. Old locked fixed_wsp baseline (linear -> output, equal-weighted, clamp=3.5)
        d_old, m_old = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_4x, gd_w_4x, default_price_stages(), batch_size=128)
        rec_old = save_lowrank_patch(out_dir / "old_fixed_wsp.pt", d_old)
        patches["old_fixed_wsp"] = (d_old, {"stages": m_old}, int(rec_old["bytes"]))

        # 2. Pure pre-fusion plan-critical weighted (NO final_linear2 unfolding ablation)
        d_prew, m_prew = fit_pre_fusion_sequential(
            adapter, sup_rows, gd_all_4x, gd_w_4x,
            (
                PreFusionStageConfig(
                    layer="linear", rank=16, lam_rel=1e-4, mu_rel=0.12, error_threshold=1.5, residual_clamp=6.5,
                    max_per_sign=2000, width_weight_power=2.0, tail_weight_beta=1.0, tail_weight_power=1.5,
                    min_width=2, max_width=3, match_anchor_width=True,
                ),
                PreFusionStageConfig(
                    layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5, residual_clamp=6.5,
                    max_per_sign=2000, width_weight_power=1.5, tail_weight_beta=1.0,
                ),
            ),
            batch_size=128,
        )
        rec_prew = save_lowrank_patch(out_dir / "prefusion_weighted_only.pt", d_prew)
        patches["prefusion_weighted_only"] = (d_prew, {"stages": m_prew}, int(rec_prew["bytes"]))

        ru_specs = {
            "ru_p3_full": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=1e-5, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=True, polish_mu_rel=0.10,
            ), gd_w_8x, 1.0),
            "ru_p3_cap008": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=1e-5, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.08,
                enable_polish=True, polish_mu_rel=0.10,
            ), gd_w_8x, 1.0),
            "ru_p3_cap005": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=1e-5, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.05,
                enable_polish=True, polish_mu_rel=0.10,
            ), gd_w_8x, 1.0),
            "ru_p3_cap003": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=1e-5, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.03,
                enable_polish=True, polish_mu_rel=0.12,
            ), gd_w_8x, 1.0),
            "ru_a40_cap006": (RouteAndUnfoldConfig(
                alpha_route=-4.0, lam_pre=8e-6, mu_pre=0.20, lam_unfold=8e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.06,
                enable_polish=True, polish_mu_rel=0.10,
            ), gd_w_8x, 1.0),
            "ru_nopol_cap006": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=1e-5, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.06,
                enable_polish=False,
            ), gd_w_8x, 1.0),
            "ru_tight_safe": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=5e-6, mu_pre=0.20, lam_unfold=5e-6, mu_unfold=0.06,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.04,
                enable_polish=True, polish_mu_rel=0.15,
            ), gd_w_8x, 1.0),
        }
    elif mode == "r2":
        # r2: Zero-regression IMDB/TPC-DS 700 Golden protection around the ru_p3_cap008 sweet spot!
        ru_specs = {
            "ru_g24_cap008": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=5e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.08,
                enable_polish=True, polish_mu_rel=0.12,
            ), gd_w_24x, 3.0),
            "ru_g48_cap008": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.08,
                enable_polish=True, polish_mu_rel=0.12,
            ), gd_w_48x, 4.0),
            "ru_g48_cap006": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.06,
                enable_polish=True, polish_mu_rel=0.14,
            ), gd_w_48x, 4.0),
            "ru_g48_cap005": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=2e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.05,
                enable_polish=True, polish_mu_rel=0.15,
            ), gd_w_48x, 4.0),
            "ru_g48_a38_cap007": (RouteAndUnfoldConfig(
                alpha_route=-3.8, lam_pre=8e-6, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.07,
                enable_polish=True, polish_mu_rel=0.12,
            ), gd_w_48x, 4.0),
            "ru_g48_nopol_cap007": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=1e-5, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.07,
                enable_polish=False,
            ), gd_w_48x, 4.0),
        }
    elif mode == "r3":
        # r3: Ultra-tight 1024-D rank-13 nullspace unfolding (balanced 12x-16x IMDB, strictly positive)
        ru_specs = {
            "ru_r3_lu1e-6_c040": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=1e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.040,
                enable_polish=True, polish_mu_rel=0.12,
            ), gd_w_12x, 2.0),
            "ru_r3_lu2e-6_c045": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=2e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.045,
                enable_polish=True, polish_mu_rel=0.14,
            ), gd_w_16x, 2.5),
            "ru_r3_lu3e-6_c045": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.045,
                enable_polish=True, polish_mu_rel=0.15,
            ), gd_w_16x, 2.5),
            "ru_r3_lu5e-6_c045": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=5e-6, mu_unfold=0.06,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.045,
                enable_polish=True, polish_mu_rel=0.15,
            ), gd_w_16x, 2.5),
            "ru_r3_lu3e-6_c035": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=3e-6, mu_unfold=0.06,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.035,
                enable_polish=True, polish_mu_rel=0.15,
            ), gd_w_16x, 2.5),
            "ru_r3_lu5e-7_c025": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=5e-6, mu_pre=0.22, lam_unfold=5e-7, mu_unfold=0.06,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.025,
                enable_polish=True, polish_mu_rel=0.16,
            ), gd_w_16x, 2.5),
        }
    elif mode == "r4":
        # r4: Balanced TPC-DS + IMDB Golden weights targeting strict 0/700 + r50<=1.01 + Imp>=140 + PE99<=1.35
        gd_t2_i4 = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
        gd_t2_i6 = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]
        gd_t2_i8 = [2] * len(gd_tpcds_multi) + [int(8 * w) for w in imdb_weights]
        gd_t1_i10 = [1] * len(gd_tpcds_multi) + [int(10 * w) for w in imdb_weights]
        ru_specs = {
            "ru_r4_t2i4_lu1_m08_np": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.08,
                width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i4, 3.0),
            "ru_r4_t2i6_lu1_m08_np": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.08,
                width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i6, 3.0),
            "ru_r4_t2i8_lu1_m07_np": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.07,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.050, enable_polish=False,
            ), gd_t2_i8, 3.0),
            "ru_r4_t2i8_lu2_c45_p14": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=2e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.045,
                enable_polish=True, polish_mu_rel=0.14,
            ), gd_t2_i8, 2.5),
            "ru_r4_t1i10_lu2_c42_p14": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=2e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.042,
                enable_polish=True, polish_mu_rel=0.14,
            ), gd_t1_i10, 2.5),
            "ru_r4_t2i6_lu2_c42_p18": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=2e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.042,
                enable_polish=True, polish_mu_rel=0.18,
            ), gd_t2_i6, 2.5),
            "ru_r4_t2i8_lu15_c42_p16": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.20, lam_unfold=1.5e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, unfold_golden_rms_cap=0.042,
                enable_polish=True, polish_mu_rel=0.16,
            ), gd_t2_i8, 2.5),
        }
    else:
        # r5: Zero-polish balanced t2i4/t2i5 tightening w3 & PE99 while holding strict 0/700 + r50 <= 1.010
        gd_t2_i4 = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
        gd_t2_i5 = [2] * len(gd_tpcds_multi) + [int(5 * w) for w in imdb_weights]
        ru_specs = {
            "ru_r5_t2i4_m08_np": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.08,
                width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i4, 3.0),
            "ru_r5_t2i4_m05_np": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1e-6, mu_unfold=0.05,
                width_weight_power=0.5, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i4, 3.0),
            "ru_r5_t2i4_w02_m05": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1.5e-6, mu_unfold=0.05,
                width_weight_power=0.2, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i4, 3.0),
            "ru_r5_t2i5_w02_m05": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1.5e-6, mu_unfold=0.05,
                width_weight_power=0.2, tail_weight_beta=0.5, enable_polish=False,
            ), gd_t2_i5, 3.0),
            "ru_r5_t2i5_m06_p35": (RouteAndUnfoldConfig(
                alpha_route=-3.5, lam_pre=8e-6, mu_pre=0.18, lam_unfold=1.5e-6, mu_unfold=0.06,
                width_weight_power=0.2, tail_weight_beta=0.5, enable_polish=True, polish_mu_rel=0.35,
            ), gd_t2_i5, 3.0),
        }

    for name, (cfg, gw, gew) in ru_specs.items():
        d, meta = fit_route_and_unfold(adapter, sup_rows, gd_all_4x, gw, cfg, batch_size=128, golden_extra_weights=gew)
        rec = save_lowrank_patch(out_dir / f"{name}.pt", d)
        patches[name] = (d, meta, int(rec["bytes"]))
        print(f"[Fit] {name:24s} | bytes={rec['bytes']:6d} | gold_rms={meta['stages']['stage3_nullspace_unfold']['golden_rms']:.4f} "
              f"scale={meta['stages']['stage3_nullspace_unfold']['rms_scale_applied']:.3f}", flush=True)

    results = {}
    started_t = started_i = False
    try:
        rt = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-l", str(out_dir / "pg_tpcds.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started_t = True
        imdb_opts = (
            f"-k {IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-l", str(out_dir / "pg_imdb.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started_i = True

        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for idx, arm in enumerate(["price", *patches.keys()]):
                ta = perf_counter()
                predict = None
                pbytes = 0
                if arm != "price":
                    deltas, _, pbytes = patches[arm]
                    for lname, delta in deltas.items():
                        adapter.apply_delta(lname, delta)
                    predict = adapter.predict_cardinalities
                try:
                    # Measure w2_date / w3_date / w5 Q95 on val_judge
                    vpreds = adapter.predict_cardinalities(val_exs)
                    vq = np.maximum(np.maximum(1.0, vpreds) / np.maximum(1.0, val_truth),
                                    np.maximum(1.0, val_truth) / np.maximum(1.0, vpreds))
                    w_stats = {
                        "w2_date_q95": float(np.percentile(vq[is_w2_date], 95)),
                        "w2_date_q50": float(np.percentile(vq[is_w2_date], 50)),
                        "w3_date_q95": float(np.percentile(vq[is_w3_date], 95)),
                        "w5_q95": float(np.percentile(vq[is_w5], 95)),
                        "all_multi_q99": float(np.percentile(vq, 99)),
                    }
                    val_m, _ = hh.eval_role_pg(client, val_stmts, val_roots, val_map, "val_judge",
                                               predict, len(val_roots), cache, record_cache=(idx == 0))
                    gd_m, gd_q = hh.eval_role_pg(client, gd_stmts, gd_roots, gd_map, "golden",
                                                 predict, len(gd_roots), cache, record_cache=(idx == 0))
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                finally:
                    adapter.rollback()

                vr, vs = val_m["root"], val_m["subquery"]
                gold = gd_m["root"]
                g700_reg = int(gold["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                pe = (vr.get("p_error") or {}).get("candidate") or {"p50": float("nan"), "p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                rec = {
                    "arm": arm,
                    "patch_bytes": pbytes,
                    "width_q_stats": w_stats,
                    "val_root": vr,
                    "val_subquery": vs,
                    "golden_tpcds": gold,
                    "golden_imdb": imdb_m,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gold["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                    "elapsed_s": round(perf_counter() - ta, 2),
                }
                results[arm] = rec
                imp_v = vr.get("plan_improvements_5pct")
                reg_v = vr.get("plan_regressions")
                cost_v = vr.get("total_cost_change_pct")
                print(
                    f"[PG val_judge] {arm:22s} | {pbytes/1024:5.1f}KB | w2Q95={w_stats['w2_date_q95']:5.1f} w3Q95={w_stats['w3_date_q95']:5.1f} "
                    f"| rtQ99={vr['q_error']['candidate']['p99']:5.1f} "
                    f"| PE50={pe['p50']:.3f} PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} "
                    f"| Imp={0 if imp_v is None else int(imp_v):3d} Reg={-1 if reg_v is None else int(reg_v):2d} Cost={0.0 if cost_v is None else float(cost_v):+6.2f}% "
                    f"| gd700={g700_reg:2d}/700 (t={gold['plan_regressions']},i={imdb_m['plan_regressions']}) r50={g700_r50:.4f}",
                    flush=True,
                )
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")

    report = {"schema": 1, "scope": "stage1_m1_dev_val_judge_only", "arms": results, "elapsed_s": round(perf_counter() - t0, 2)}
    (out_dir / "stage1_m1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_dir / 'stage1_m1_report.json'} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-xtable-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "stage1-m1-val-r1")
    p.add_argument("--mode", choices=("r1", "r2", "r3", "r4", "r5"), default="r1")
    args = p.parse_args()
    run_stage1_eval(args.workload, args.out, mode=args.mode)
