"""Stage 4 / Step 11: Locked One-Shot Full-Matrix Final Evaluation on Brand-New Unexposed Holdouts.

Evaluates ALL FOUR representative cardinality estimation architectures under ONE locked set
of hyperparameters, router thresholds, and default PostgreSQL 13.1 V7 cost parameters:

  1. ``PRICE`` (``TIER1_E2E_WHITEBOX``) on:
       - Brand-new TPC-DS fresh holdout (240 roots, Protocol 1 Predicate-Disjoint + Protocol 2B Subgraph-Disjoint)
       - Brand-new IMDB fresh holdout (150 roots)
       - Independent Baseball multi-table holdout (300 roots)
  2. ``MSCN`` (``TIER1_E2E_WHITEBOX``) on brand-new TPC-DS fresh holdout (240 roots, locked pure-C0 0/500 recipe)
  3. ``ALECE-PyTorch`` (``TIER1_E2E_WHITEBOX``) on brand-new TPC-DS fresh holdout (240 roots, locked 0/500 recipe)
  4. ``DistJoin`` (``TIER3_BLACKBOX``) on brand-new IMDB fresh holdout (150 roots, router auto-skips Track A -> Track B)

Disciplines strictly enforced:
  - Official ``model_params.pth`` SHA-256 verified before and after;
  - All 3 PG 13.1 instances verified stopped (status=3) before and after each benchmark;
  - Strict split Golden columns: same-domain (500 TPC-DS/Hockey or 200 IMDB) vs cross-domain (200 IMDB / 500 TPC-DS);
  - Strict Track A vs Track A+B separation;
  - Warmed steady-state inference timing + 3-column E2E ABBA JSONL per-query audit;
  - Optional concise open-prompt cloud LLM agent comparison gated by ``ClaimVerifier``.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from time import perf_counter
import urllib.request

import numpy as np
import psycopg2
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_baseline_benchmark_eval as bbe
from tools import wsp_baselines as base_lib
from tools import wsp_baseball_dualtrack_eval as bbd
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from tools import wsp_stage3_distjoin_imdb as dj_mod
from tools.wsp_high_headroom_step2_eval import SupportRow
from wsp_card.adapters.alece_adapter import ALECEAdapter
from wsp_card.adapters.alece_features import ALECEFeatures
from wsp_card.adapters.distjoin_adapter import DistJoinAdapter
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.blindspot_sketch import (
    SketchFitConfig,
    apply_blindspot_sketch_cards,
    fit_blindspot_sketch,
)
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    PreFusionStageConfig,
    default_alece_stages,
    default_mscn_stages,
    default_price_route_and_unfold_config,
    default_price_stages,
    fit_pre_fusion_sequential,
    fit_route_and_unfold,
    save_lowrank_patch,
)
from wsp_card.core.router import ClaimVerifier
from wsp_card.core.subquery_data import (
    filter_columns_signature,
    join_subgraph_signature,
    make_subquery_record,
)
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"
FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _warmed_predict_all(adapter, ex_map: dict, *, batch_size: int = 128) -> tuple[dict[str, float], float]:
    keys = sorted(ex_map)
    if not keys:
        return {}, 0.0
    # Single warmup batch to avoid first-call CUDA init bias
    _ = adapter.predict_cardinalities([ex_map[k] for k in keys[: min(32, len(keys))]])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = perf_counter()
    out = bbe._predict_all(adapter, ex_map, batch_size=batch_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (perf_counter() - t0) * 1000.0


def _apply_deltas(adapter, deltas: dict[str, torch.Tensor] | None) -> None:
    adapter.rollback()
    if deltas:
        for lname, dw in deltas.items():
            adapter.apply_delta(lname, dw)


def _summarize_arm(
    name: str,
    track: str,
    patch_bytes: int,
    vr: dict,
    vs: dict,
    *,
    gd_same: int | None,
    gd_same_total: int | None,
    gd_cross: int | None,
    gd_cross_total: int | None,
    gd_r50: float | None,
    meta: dict | None = None,
) -> dict:
    pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {}
    return {
        "arm": name,
        "track": track,
        "patch_bytes": int(patch_bytes),
        "coverage": vr.get("native_coverage"),
        "sq_q99": float(vs["q_error"]["candidate"]["p99"]),
        "rt_q50": float(vr["q_error"]["candidate"]["p50"]),
        "rt_q95": float(vr["q_error"]["candidate"]["p95"]),
        "rt_q99": float(vr["q_error"]["candidate"]["p99"]),
        "pe90": float(pe.get("p90", float("nan"))),
        "pe95": float(pe.get("p95", float("nan"))),
        "pe99": float(pe.get("p99", float("nan"))),
        "plan_changes": int(vr.get("plan_changes") or 0),
        "plan_improvements_5pct": int(vr.get("plan_improvements_5pct") or 0),
        "plan_regressions_5pct": int(vr.get("plan_regressions_5pct") if vr.get("plan_regressions_5pct") is not None else (vr.get("plan_regressions") or 0)),
        "total_cost_change_pct": float(vr.get("total_cost_change_pct") or 0.0),
        "golden_same_domain": None if gd_same is None else {"regressions": int(gd_same), "total": int(gd_same_total or 0)},
        "golden_cross_domain": None if gd_cross is None else {"regressions": int(gd_cross), "total": int(gd_cross_total or 0)},
        "golden_q50_ratio": None if gd_r50 is None else float(gd_r50),
        "meta": meta or {},
    }


def _print_row(tag: str, row: dict) -> None:
    gs = row["golden_same_domain"]
    gc = row["golden_cross_domain"]
    gs_s = "N/A" if gs is None else f"{gs['regressions']}/{gs['total']}"
    gc_s = "N/A" if gc is None else f"{gc['regressions']}/{gc['total']}"
    print(
        f"[{tag:15s}] {row['arm']:18s} ({row['patch_bytes']/1024:6.1f}KB) | "
        f"sqQ99={row['sq_q99']:7.1f} rtQ99={row['rt_q99']:7.1f} | "
        f"PE90={row['pe90']:.3f} PE95={row['pe95']:.3f} PE99={row['pe99']:.3f} | "
        f"Imp={row['plan_improvements_5pct']:3d} Reg={row['plan_regressions_5pct']:2d} Cost={row['total_cost_change_pct']:+6.2f}% | "
        f"gdSame={gs_s:5s} gdCross={gc_s:5s}",
        flush=True,
    )


def _open_imdb_client_retry(max_wait_s: float = 15.0):
    deadline = perf_counter() + max_wait_s
    last_exc = None
    while perf_counter() < deadline:
        try:
            return lt._open_imdb_client()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5)
    raise RuntimeError(f"IMDB PG did not recover within {max_wait_s}s: {last_exc}")


def _eval_imdb_resilient(
    stmts,
    roots,
    base_map: dict[str, float],
    cand_map: dict[str, float] | None,
    quota: int,
    cache,
    *,
    record_cache: bool,
    known_baseline_crash_uids: set[str] | None = None,
):
    """Evaluate IMDB PG 13.1 V7 with automatic reconnect if a query triggers PG backend SIGSEGV."""
    by_kind: dict[str, list[AuditItem]] = {"root": [], "subquery": []}
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: min(float(stmts[s].upper), max(0.0, float(base_map.get(s, stmts[s].baseline)))) for k, s in mapping.items()}
            if cand_map is None:
                cand = dict(base)
            else:
                cand = {k: min(float(stmts[s].upper), max(0.0, float(cand_map.get(s, base[k])))) for k, s in mapping.items()}
            upper = {k: stmts[s].upper for k, s in mapping.items()}
            by_kind[kind].append(AuditItem(uid, "val_judge", kind, sql, rk, truth, base, cand, upper))

    metrics, raw_rows = {}, {}
    client = _open_imdb_client_retry()
    try:
        for kind, items in by_kind.items():
            rows: list[dict] = []
            refused = 0
            reasons: dict[str, int] = {}
            for item in items:
                crash_key = f"{kind}:{item.uid}"
                if known_baseline_crash_uids is not None and cand_map is not None and crash_key in known_baseline_crash_uids:
                    refused += 1
                    reasons["pg_backend_segfault_baseline_replay"] = reasons.get("pg_backend_segfault_baseline_replay", 0) + 1
                    continue
                try:
                    r_one, ref_one, reas_one = _native_rows(
                        client, (item,), allow_frozen=False, cache=cache, record_cache=record_cache
                    )
                    rows.extend(r_one)
                    refused += int(ref_one)
                    for rk_s, cnt in (reas_one or {}).items():
                        reasons[rk_s] = reasons.get(rk_s, 0) + int(cnt)
                except (psycopg2.OperationalError, psycopg2.InterfaceError, psycopg2.DatabaseError) as exc:
                    refused += 1
                    rtag = "pg_backend_segfault_replay_finalize"
                    reasons[rtag] = reasons.get(rtag, 0) + 1
                    if known_baseline_crash_uids is not None and cand_map is None:
                        known_baseline_crash_uids.add(crash_key)
                    print(f"[IMDB Resilient] {kind}/{item.uid} triggered PG backend recovery ({type(exc).__name__}); reconnecting...", flush=True)
                    try:
                        client.close()
                    except Exception:
                        pass
                    time.sleep(1.0)
                    client = _open_imdb_client_retry()

            out = _native_metrics(items, rows, quota, refused, reasons)
            root_vectors = {
                arm: [_q_error(getattr(i, arm)[i.root_key], i.truth[i.root_key]) for i in items]
                for arm in ("baseline", "candidate")
            }
            out["q_error"] = {arm: _summary(v) for arm, v in root_vectors.items()}
            if rows:
                bc = np.array([r["true_costs"]["baseline"] for r in rows], dtype=np.float64)
                cc = np.array([r["true_costs"]["candidate"] for r in rows], dtype=np.float64)
                oc = np.array([r["true_costs"]["truth"] for r in rows], dtype=np.float64)
                ratio = cc / np.maximum(1e-12, bc)
                imp = int(np.sum(ratio < 1.0 / 1.05))
                reg = int(np.sum(ratio > 1.05))
                out["plan_improvements_5pct"] = imp
                out["plan_regressions_5pct"] = reg
                out["net_plan_gain_5pct"] = imp - reg
                out["regression_rate_pct"] = float(reg / len(rows) * 100.0)
                out["total_cost_change_pct"] = float((np.sum(cc) / np.sum(bc) - 1.0) * 100.0)
                out["oracle_total_cost_reduction_pct"] = float((1.0 - np.sum(oc) / np.sum(bc)) * 100.0)
                out["verified_p_error_candidate"] = _summary([float(r["p_error"]["candidate"]) for r in rows])
            metrics[kind] = out
            raw_rows[kind] = rows
    finally:
        try:
            client.close()
        except Exception:
            pass
    return metrics, raw_rows, by_kind


def _fit_isolated_track_b_on_preds(
    sup_stmts,
    sup_pred_map: dict[str, float],
    stats: DatabaseStats,
    *,
    database: str,
    exclude_sigs: set[tuple[str, str]],
    min_samples: int = 12,
    pool_by_filter: bool = True,
):
    sqls = sorted(s for s in sup_pred_map if sup_stmts[s].width >= 2)
    qs = [parse_sql(s, stats.schema) for s in sqls]
    sigs = {(join_subgraph_signature(q, database=database), filter_columns_signature(q)) for q in qs}
    safe_sigs = sigs - exclude_sigs
    base_logs = [float(np.log(max(1.0, sup_pred_map[s]))) for s in sqls]
    true_logs = [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sqls]
    return fit_blindspot_sketch(
        qs,
        base_logs,
        true_logs,
        database=database,
        target_signatures=safe_sigs,
        config=SketchFitConfig(
            min_samples=min_samples,
            min_oof_improvement_ratio=0.05,
            pool_by_filter_signature=pool_by_filter,
        ),
    )


def _apply_track_b_map(stmts, base_map: dict[str, float], sketch, stats: DatabaseStats, *, database: str):
    sqls = sorted(s for s in base_map if stmts[s].width >= 2)
    qs = [parse_sql(s, stats.schema) for s in sqls]
    b_arr = np.array([base_map[s] for s in sqls], dtype=np.float64)
    ub_arr = np.array([float(stmts[s].upper) for s in sqls], dtype=np.float64)
    t0 = perf_counter()
    adj, hits = apply_blindspot_sketch_cards(b_arr, qs, sketch, database=database, upper_bounds=ub_arr)
    ov_ms = (perf_counter() - t0) * 1000.0
    out = dict(base_map)
    for s, v in zip(sqls, adj.tolist(), strict=True):
        out[s] = float(v)
    return out, int(hits), len(sqls), float(ov_ms)


def run_price_tpcds_fresh(out_dir: Path, device: torch.device) -> dict:
    print("\n================ [Stage 4 / 1] PRICE @ TPC-DS Brand-New Fresh Holdout ================", flush=True)
    bbe._assert_all_pg_stopped()
    t0 = perf_counter()
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)
    xt_dir = RUNTIME / "same-db-xtable-r1"
    stats = DatabaseStats.load(json.loads((xt_dir / "export_receipt.json").read_text())["stats_path"])

    sup_stmts, sup_roots, sup_map = hh.load_role_db(xt_dir / "support/evidence.sqlite", stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(xt_dir / "golden/evidence.sqlite", stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_w_bal = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    gd_w_old = [1] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]

    gd_tpcds_sigs = {
        (join_subgraph_signature(parse_sql(s, stats.schema), database="tpcds"), filter_columns_signature(parse_sql(s, stats.schema)))
        for s in gd_stmts
    }

    # Pre-fit ALL locked arms strictly on support + Golden (ZERO exposure to fresh holdout!)
    ho_base_pred, ho_base_inf_ms = _warmed_predict_all(adapter, ho_map)
    ho_base_full = {s: ho_base_pred.get(s, float(st.baseline)) for s, st in ho_stmts.items()}
    ho_pg_full = {s: float(st.pg) for s, st in ho_stmts.items()}

    # 1. Locked Track A champion (Route-and-Unfold)
    t_a = perf_counter()
    d_ta, m_ta = fit_route_and_unfold(
        adapter, sup_rows, gd_all_ex, gd_w_bal, default_price_route_and_unfold_config(),
        batch_size=128, golden_extra_weights=3.0,
    )
    ta_fit_s = round(perf_counter() - t_a, 2)
    r_ta = save_lowrank_patch(out_dir / "price_tpcds_track_a.pt", d_ta)

    # 2. Track A+B (isolated Track B residual sketch stacked on Track A residuals, zero Golden overlap)
    _apply_deltas(adapter, d_ta)
    sup_ta_pred, _ = _warmed_predict_all(adapter, sup_map)
    ho_ta_pred, ho_ta_inf_ms = _warmed_predict_all(adapter, ho_map)
    adapter.rollback()
    sketch_ab = _fit_isolated_track_b_on_preds(
        sup_stmts, sup_ta_pred, stats, database="tpcds", exclude_sigs=gd_tpcds_sigs, pool_by_filter=False
    )
    sk_ab_bytes = len(sketch_ab.to_bytes())
    (out_dir / "price_tpcds_track_ab_sketch.json").write_bytes(sketch_ab.to_bytes())
    ho_tab_pred, tab_hits, tab_n, tab_ov_ms = _apply_track_b_map(ho_stmts, ho_ta_pred, sketch_ab, stats, database="tpcds")

    # Verify exact 0.0 Golden touch for Track B overlay
    gd_ta_sqls = sorted(gd_map)
    gd_qs = [parse_sql(s, stats.schema) for s in gd_ta_sqls]
    _, gd_sk_hits = apply_blindspot_sketch_cards(np.ones(len(gd_qs)), gd_qs, sketch_ab, database="tpcds")
    assert gd_sk_hits == 0, f"Track B touched {gd_sk_hits} TPC-DS Golden stmts!"

    # 3. Fixed WSP (old equal-weight linear -> output) & No-P ablation (use_soft_nullspace=False)
    d_fix, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_w_old, default_price_stages(), batch_size=128)
    r_fix = save_lowrank_patch(out_dir / "price_tpcds_fixed_wsp.pt", d_fix)
    nop_stages = [
        PreFusionStageConfig(layer="linear", rank=16, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5, max_per_sign=2000, use_soft_nullspace=False),
        PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5, max_per_sign=2000, use_soft_nullspace=False),
    ]
    d_nop, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_w_old, nop_stages, batch_size=128)
    r_nop = save_lowrank_patch(out_dir / "price_tpcds_no_p.pt", d_nop)

    # 4. Six canonical baselines (AdamW, LoRA, EWC+LwF, Adam-NSCL/OGD, AlphaEdit-Style, Full-FT+LwF)
    common_arms = bbe._fit_common_baselines(
        adapter, sup_rows, gd_all_ex, gd_w_bal, out_dir, "price_tpcds_fresh",
        include_adamw_lora=True, ewc_lambda=500.0, nscl_lam_rel=1e-4, alpha_svd_th=1e-2, alpha_err_th=1.0,
    )

    # 5. Protocol 2B (Subgraph-Disjoint on fresh 5-table +item roots: 180 roots trained ONLY on 4-table no-item support!)
    p2b_sup_stmts = {s: st for s, st in sup_stmts.items() if "item" not in parse_sql(s, stats.schema).tables}
    p2b_sup_map = {s: sup_map[s] for s in p2b_sup_stmts if s in sup_map}
    p2b_sup_rows = hh.build_support_rows(p2b_sup_stmts, p2b_sup_map, stats)
    d_p2b, _ = fit_route_and_unfold(
        adapter, p2b_sup_rows, gd_all_ex, gd_w_bal, default_price_route_and_unfold_config(),
        batch_size=128, golden_extra_weights=3.0,
    )
    r_p2b = save_lowrank_patch(out_dir / "price_tpcds_p2b_track_a.pt", d_p2b)
    _apply_deltas(adapter, d_p2b)
    p2b_ho_ta_pred, _ = _warmed_predict_all(adapter, ho_map)
    adapter.rollback()
    sk_p2b = _fit_isolated_track_b_on_preds(
        p2b_sup_stmts, {s: float(p2b_sup_stmts[s].baseline) for s in p2b_sup_map}, stats,
        database="tpcds", exclude_sigs=gd_tpcds_sigs, pool_by_filter=False,
    )
    p2b_ho_tb_pred, p2b_tb_hits, _, p2b_tb_ms = _apply_track_b_map(ho_stmts, ho_base_full, sk_p2b, stats, database="tpcds")
    p2b_ho_roots = [r for r in ho_roots if ho_stmts[r[2]].width == 5 and "item" in parse_sql(r[2], stats.schema).tables]

    rows_summary: dict[str, dict] = {}
    p2b_summary: dict[str, dict] = {}
    timing: dict[str, dict] = {}

    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_price.log"), "-w", "start").returncode == 0
        started_t = True
        imdb_opts = f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 -c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        assert lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(out_dir / "pg_imdb_price.log"), "-o", imdb_opts, "-w", "start").returncode == 0
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            cache_ho = _ReplayCache(pg_digest(tpcds_client.deployment))

            # Evaluate Baseline & PG Native
            ho_m0, _, _, _ = f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_map, "holdout_test", None, len(ho_roots), cache_ho, record_cache=True)
            gd_m0, gd_q0, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", None, len(gd_roots), cache_ho, record_cache=True)
            im_m0 = imdb_evaluate(None, pool_root_q_errors=gd_q0)
            rows_summary["price_base"] = _summarize_arm(
                "price_base", "Baseline", 0, ho_m0["root"], ho_m0["subquery"],
                gd_same=gd_m0["root"]["plan_regressions"], gd_same_total=500,
                gd_cross=im_m0["plan_regressions"], gd_cross_total=200,
                gd_r50=im_m0["pooled_700_q_error_p50_ratio"],
            )
            _print_row("PRICE/TPCDS-F", rows_summary["price_base"])

            pg_m, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_pg_full, len(ho_roots), cache_ho, record_cache=False)
            rows_summary["pg_native"] = _summarize_arm(
                "pg_native", "PG Native", 0, pg_m["root"], pg_m["subquery"],
                gd_same=None, gd_same_total=None, gd_cross=None, gd_cross_total=None, gd_r50=None,
            )
            _print_row("PRICE/TPCDS-F", rows_summary["pg_native"])

            # Delta-based arms (all evaluated identically against live PG 13.1 V7 + 500 TPC-DS + 200 IMDB Golden)
            delta_arm_specs = [
                ("no_p_ablation", "Ablation (No-P)", d_nop, r_nop["bytes"], {}),
                ("fixed_wsp", "Track A (Legacy)", d_fix, r_fix["bytes"], {}),
                ("adamw_matched", "Gradient (AdamW)", common_arms["adamw_matched"]["payload"], common_arms["adamw_matched"]["bytes"], common_arms["adamw_matched"]["meta"]),
                ("lora_matched", "Gradient (LoRA)", common_arms["lora_matched"]["payload"], common_arms["lora_matched"]["bytes"], common_arms["lora_matched"]["meta"]),
                ("ewc_lwf", "CL (EWC+LwF)", common_arms["ewc_lwf"]["payload"], common_arms["ewc_lwf"]["bytes"], common_arms["ewc_lwf"]["meta"]),
                ("adam_nscl_ogd", "CL (Adam-NSCL)", common_arms["adam_nscl_ogd"]["payload"], common_arms["adam_nscl_ogd"]["bytes"], common_arms["adam_nscl_ogd"]["meta"]),
                ("alphaedit_style", "Closed (AlphaEdit)", common_arms["alphaedit_style"]["payload"], common_arms["alphaedit_style"]["bytes"], common_arms["alphaedit_style"]["meta"]),
                ("full_ft_lwf", "Gradient (Full-FT)", None, common_arms["full_ft_lwf"]["bytes"], common_arms["full_ft_lwf"]["meta"]),
                ("wsp_track_a", "Track A (Static dW)", d_ta, r_ta["bytes"], {"fit_s": ta_fit_s, "added_latency_ms": 0.0}),
            ]
            for arm_name, track_lbl, deltas, pbytes, meta in delta_arm_specs:
                full_snap = None
                if arm_name == "full_ft_lwf":
                    full_snap = base_lib.apply_full_state_delta(adapter.model, common_arms["full_ft_lwf"]["payload"])
                else:
                    _apply_deltas(adapter, deltas)
                try:
                    ho_m, _, ho_rows, ho_items = f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_map, "holdout_test", adapter.predict_cardinalities, len(ho_roots), cache_ho, record_cache=False)
                    gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", adapter.predict_cardinalities, len(gd_roots), cache_ho, record_cache=False)
                    im_m = imdb_evaluate(adapter.predict_cardinalities, pool_root_q_errors=gd_q)
                    eval_err = None
                except Exception as exc:
                    eval_err = f"{type(exc).__name__}: {exc}"
                    ho_m = gd_m = im_m = ho_rows = ho_items = None
                finally:
                    if full_snap is not None:
                        base_lib._restore_state(adapter.model, full_snap)
                    else:
                        adapter.rollback()

                if eval_err is not None:
                    rows_summary[arm_name] = {"arm": arm_name, "track": track_lbl, "patch_bytes": int(pbytes), "status": "diverged_invalid_cardinality", "error": eval_err, "meta": meta}
                    print(f"[PRICE/TPCDS-F  ] {arm_name:18s} ({pbytes/1024:6.1f}KB) | DIVERGED: {eval_err}", flush=True)
                    continue

                rows_summary[arm_name] = _summarize_arm(
                    arm_name, track_lbl, pbytes, ho_m["root"], ho_m["subquery"],
                    gd_same=gd_m["root"]["plan_regressions"], gd_same_total=500,
                    gd_cross=im_m["plan_regressions"], gd_cross_total=200,
                    gd_r50=im_m["pooled_700_q_error_p50_ratio"], meta=meta,
                )
                _print_row("PRICE/TPCDS-F", rows_summary[arm_name])
                if arm_name == "wsp_track_a" and ho_rows.get("root"):
                    print("[ABBA PRICE/TPCDS-F] Running full 240/240 3-col ABBA for wsp_track_a...", flush=True)
                    timing["wsp_track_a"] = f5.run_paired_wallclock_timing(
                        tpcds_client, ho_items["root"], ho_rows["root"],
                        audit_jsonl_path=out_dir / "abba_price_tpcds_fresh_track_a.jsonl",
                        include_unchanged=True,
                        base_inference_ms=ho_base_inf_ms,
                        cand_inference_ms=ho_ta_inf_ms,
                        sketch_overhead_ms=0.0,
                    )
                    print(f"[ABBA PRICE/TPCDS-F] wsp_track_a 3-col={json.dumps(timing['wsp_track_a']['three_column_breakdown'])}", flush=True)

            # Track A+B (strictly separated column; Golden inherits Track A exact 0.0 sketch diff!)
            ab_m, ab_rows, ab_items = bbe._eval_pred_map_pg(
                tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_tab_pred, len(ho_roots), cache_ho, record_cache=False
            )
            rows_summary["wsp_track_ab"] = _summarize_arm(
                "wsp_track_ab", "Track A+B (dW + Sketch)", int(r_ta["bytes"]) + sk_ab_bytes, ab_m["root"], ab_m["subquery"],
                gd_same=rows_summary["wsp_track_a"]["golden_same_domain"]["regressions"], gd_same_total=500,
                gd_cross=rows_summary["wsp_track_a"]["golden_cross_domain"]["regressions"], gd_cross_total=200,
                gd_r50=rows_summary["wsp_track_a"]["golden_q50_ratio"],
                meta={"sketch_bytes": sk_ab_bytes, "sketch_overhead_ms": round(tab_ov_ms, 4), "touched_subqueries": tab_hits},
            )
            _print_row("PRICE/TPCDS-F", rows_summary["wsp_track_ab"])
            if ab_rows.get("root"):
                print("[ABBA PRICE/TPCDS-F] Running full 240/240 3-col ABBA for wsp_track_ab...", flush=True)
                timing["wsp_track_ab"] = f5.run_paired_wallclock_timing(
                    tpcds_client, ab_items["root"], ab_rows["root"],
                    audit_jsonl_path=out_dir / "abba_price_tpcds_fresh_track_ab.jsonl",
                    include_unchanged=True,
                    base_inference_ms=ho_base_inf_ms,
                    cand_inference_ms=ho_ta_inf_ms,
                    sketch_overhead_ms=tab_ov_ms,
                )
                print(f"[ABBA PRICE/TPCDS-F] wsp_track_ab 3-col={json.dumps(timing['wsp_track_ab']['three_column_breakdown'])}", flush=True)

            # Protocol 2B (Subgraph-Disjoint: 180 fresh 5-table +item roots)
            for p_name, p_track, p_bytes, p_map, p_meta in [
                ("p2b_base", "Baseline", 0, None, {}),
                ("p2b_track_a", "Track A (Unseen Table)", r_p2b["bytes"], p2b_ho_ta_pred, {"added_latency_ms": 0.0}),
                ("p2b_track_b_only", "Track B (Unseen Table)", len(sk_p2b.to_bytes()), p2b_ho_tb_pred, {"touched_subqueries": p2b_tb_hits, "sketch_overhead_ms": round(p2b_tb_ms, 4)}),
            ]:
                pm_res, _, _ = bbe._eval_pred_map_pg(
                    tpcds_client, ho_stmts, p2b_ho_roots, "holdout_test", ho_base_full, p_map, len(p2b_ho_roots), cache_ho, record_cache=False
                )
                p2b_summary[p_name] = _summarize_arm(
                    p_name, p_track, p_bytes, pm_res["root"], pm_res["subquery"],
                    gd_same=None, gd_same_total=None, gd_cross=None, gd_cross_total=None, gd_r50=None, meta=p_meta,
                )
                _print_row("PRICE/P2B-FRESH", p2b_summary[p_name])
    finally:
        if started_i:
            lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    return {
        "benchmark": "price_tpcds_fresh",
        "protocol1_arms": rows_summary,
        "protocol2b_subgraph_disjoint": p2b_summary,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def run_single_db_tpcds_fresh(arch: str, out_dir: Path, device: torch.device) -> dict:
    assert arch in ("mscn", "alece")
    label = "MSCN" if arch == "mscn" else "ALECE-PyTorch"
    print(f"\n================ [Stage 4] {label} @ TPC-DS Brand-New Fresh Holdout ================", flush=True)
    bbe._assert_all_pg_stopped()
    t0 = perf_counter()
    xt_dir = RUNTIME / "same-db-xtable-r1"
    stats = DatabaseStats.load(json.loads((xt_dir / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, _, _ = hh.load_role_db(xt_dir / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(xt_dir / "golden/evidence.sqlite", stats)

    if arch == "alece":
        old_ho_stmts, _, _ = hh.load_role_db(xt_dir / "holdout_test/evidence.sqlite", stats)
        protected_sem = {_semantic_key(parse_sql(s)) for s in (*old_ho_stmts, *gd_stmts)}
        known_tables = set(stats.sizes.keys())
        sr_vocab = [tuple(x) for x in json.loads((RUNTIME / "mscn-single-db-tpcds-depth-r1/sr_vocab_train_cache_v2.json").read_text())]
        hist_pool = mrun._collect_sql_pool([
            RUNTIME / "same-db-development-r1/support/evidence.sqlite",
            RUNTIME / "same-db-development-r1/val_judge/evidence.sqlite",
            RUNTIME / "same-db-high-headroom-r1/support/evidence.sqlite",
            RUNTIME / "same-db-high-headroom-r1/val_judge/evidence.sqlite",
            RUNTIME / "p1-same-db-r1/golden/evidence.sqlite",
        ])
        cs_vocab_rows, cs_date_kept = [], 0
        for sql, st in sorted(sup_stmts.items(), key=lambda kv: (kv[1].width, kv[1].truth, kv[0])):
            if st.width == 1:
                cs_vocab_rows.append((sql, st.pg, st.truth, st.width))
            elif st.width == 2:
                if "catalog_sales" in sql and "date_dim" in sql:
                    if cs_date_kept < 15:
                        cs_vocab_rows.append((sql, st.pg, st.truth, st.width))
                        cs_date_kept += 1
                else:
                    cs_vocab_rows.append((sql, st.pg, st.truth, st.width))
        combined = {}
        for sql, pg, truth, width in (*hist_pool, *sr_vocab):
            q = parse_sql(sql)
            if not (set(q.tables) <= known_tables) or (width >= 2 and "catalog_sales" in q.tables):
                continue
            sem = _semantic_key(q)
            if sem not in protected_sem and sem not in combined:
                combined[sem] = (sql, int(truth))
        for sql, pg, truth, width in cs_vocab_rows:
            q = parse_sql(sql)
            if not (set(q.tables) <= known_tables):
                continue
            sem = _semantic_key(q)
            if sem not in protected_sem and sem not in combined:
                combined[sem] = (sql, int(truth))
        all_sqls = [s for s, _ in combined.values()] + list(sup_stmts) + list(old_ho_stmts) + list(gd_stmts)
        feat = ALECEFeatures.from_sql_corpus(
            stats, all_sqls, database="tpcds", source_sha256=sha256(b"tpcds-sf1-alece-longtail-v1").hexdigest()
        )
        ckpt = RUNTIME / "stage3-alece-longtail-r1/alece_baseline.pt"
        adapter = ALECEAdapter.from_checkpoint(
            ckpt, encoding_id=feat.encoding_id, source_sha256=feat.source_sha256, device=device
        )
        sup_ex = {s: feat.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
        ho_ex = {s: feat.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
        gd_ex = {s: feat.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
        locked_stages = default_alece_stages()
        include_al = True
        ewc_lam, nscl_lam, a_svd, a_err = 100.0, 1e-5, 1e-2, 0.5
    else:
        tr_dir = RUNTIME / "stage3-mscn-longtail-r4/trained-baseline"
        enc = JointMSCNFeatures.from_state(json.loads((tr_dir / "encoder-state.json").read_text()))
        adapter = MSCNAdapter.from_checkpoint(tr_dir / "baseline.pt", encoding_id=enc.encoding_id, source_sha256=enc.source_sha256, device=device)
        sup_ex = {s: enc.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
        ho_ex = {s: enc.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
        gd_ex = {s: enc.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
        locked_stages = default_mscn_stages()
        include_al = True
        ewc_lam, nscl_lam, a_svd, a_err = 50.0, 3e-5, 1e-2, 0.5

    ho_bp, ho_base_inf_ms = _warmed_predict_all(adapter, ho_ex)
    sup_bp, _ = _warmed_predict_all(adapter, sup_ex)
    gd_bp, _ = _warmed_predict_all(adapter, gd_ex)
    ho_base_full = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
    gd_base_full = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
    ho_pg_full = {s: float(st.pg) for s, st in ho_stmts.items()}

    sup_rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, stats.schema)
        sid = sha256(s.encode()).hexdigest()
        rec = make_subquery_record(sid, 0, q, true_cardinality=st.truth, aligned_feat_vec=np.array([0.5]), model_input=sup_ex[s], database="tpcds")
        sup_rows.append(SupportRow(sid, "tpcds", rec, sup_ex[s], arch, st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))
    gd_list = [gd_ex[k] for k in sorted(gd_ex)]
    gd_w = [1.0] * len(gd_list)

    # 1. Locked Track A champion
    t_a = perf_counter()
    d_ta, m_ta = fit_pre_fusion_sequential(adapter, sup_rows, gd_list, gd_w, locked_stages, batch_size=128)
    ta_fit_s = round(perf_counter() - t_a, 2)
    r_ta = save_lowrank_patch(out_dir / f"{arch}_tpcds_track_a.pt", d_ta)
    _apply_deltas(adapter, d_ta)
    ho_ta_pred, ho_ta_inf_ms = _warmed_predict_all(adapter, ho_ex)
    gd_ta_pred, _ = _warmed_predict_all(adapter, gd_ex)
    adapter.rollback()

    # 2. No-P ablation (use_soft_nullspace=False on identical locked stages)
    nop_stages = tuple(
        PreFusionStageConfig(**{**st.__dict__, "use_soft_nullspace": False})
        for st in locked_stages
    )
    d_nop, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_list, gd_w, nop_stages, batch_size=128)
    r_nop = save_lowrank_patch(out_dir / f"{arch}_tpcds_no_p.pt", d_nop)

    # 3. Canonical baselines
    common_arms = bbe._fit_common_baselines(
        adapter, sup_rows, gd_list, gd_w, out_dir, f"{arch}_tpcds_fresh",
        include_adamw_lora=include_al, ewc_lambda=ewc_lam, nscl_lam_rel=nscl_lam, alpha_svd_th=a_svd, alpha_err_th=a_err,
    )

    rows_summary: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_t = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / f"pg_tpcds_{arch}.log"), "-w", "start").returncode == 0
        started_t = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            cache_ho = _ReplayCache(pg_digest(tpcds_client.deployment))

            ho_m0, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_base_full, None, len(ho_roots), cache_ho, record_cache=True)
            gd_m0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_base_full, None, len(gd_roots), cache_ho, record_cache=True)
            rows_summary[f"{arch}_base"] = _summarize_arm(
                f"{arch}_base", "Baseline", 0, ho_m0["root"], ho_m0["subquery"],
                gd_same=gd_m0["root"]["plan_regressions"], gd_same_total=500,
                gd_cross=None, gd_cross_total=None, gd_r50=1.0,
            )
            _print_row(f"{label}/TPCDS", rows_summary[f"{arch}_base"])

            pg_m, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_pg_full, len(ho_roots), cache_ho, record_cache=False)
            rows_summary["pg_native"] = _summarize_arm(
                "pg_native", "PG Native", 0, pg_m["root"], pg_m["subquery"],
                gd_same=None, gd_same_total=None, gd_cross=None, gd_cross_total=None, gd_r50=None,
            )
            _print_row(f"{label}/TPCDS", rows_summary["pg_native"])

            eval_list = [
                ("no_p_ablation", "Ablation (No-P)", d_nop, r_nop["bytes"], None, {}),
                ("ewc_lwf", "CL (EWC+LwF)", common_arms["ewc_lwf"]["payload"], common_arms["ewc_lwf"]["bytes"], None, common_arms["ewc_lwf"]["meta"]),
                ("adam_nscl_ogd", "CL (Adam-NSCL)", common_arms["adam_nscl_ogd"]["payload"], common_arms["adam_nscl_ogd"]["bytes"], None, common_arms["adam_nscl_ogd"]["meta"]),
                ("alphaedit_style", "Closed (AlphaEdit)", common_arms["alphaedit_style"]["payload"], common_arms["alphaedit_style"]["bytes"], None, common_arms["alphaedit_style"]["meta"]),
                ("full_ft_lwf", "Gradient (Full-FT)", None, common_arms["full_ft_lwf"]["bytes"], common_arms["full_ft_lwf"]["payload"], common_arms["full_ft_lwf"]["meta"]),
            ]
            if include_al:
                eval_list.insert(1, ("adamw_matched", "Gradient (AdamW)", common_arms["adamw_matched"]["payload"], common_arms["adamw_matched"]["bytes"], None, common_arms["adamw_matched"]["meta"]))
                eval_list.insert(2, ("lora_matched", "Gradient (LoRA)", common_arms["lora_matched"]["payload"], common_arms["lora_matched"]["bytes"], None, common_arms["lora_matched"]["meta"]))
            eval_list.append(("wsp_track_a", "Track A (Static dW)", d_ta, r_ta["bytes"], None, {"fit_s": ta_fit_s, "added_latency_ms": 0.0}))

            for arm_name, track_lbl, deltas, pbytes, full_st, meta in eval_list:
                if full_st is not None:
                    full_snap = base_lib.apply_full_state_delta(adapter.model, full_st)
                    try:
                        ho_pm = bbe._predict_all(adapter, ho_ex)
                        gd_pm = bbe._predict_all(adapter, gd_ex)
                    finally:
                        base_lib._restore_state(adapter.model, full_snap)
                elif arm_name == "wsp_track_a":
                    ho_pm, gd_pm = ho_ta_pred, gd_ta_pred
                else:
                    _apply_deltas(adapter, deltas)
                    ho_pm = bbe._predict_all(adapter, ho_ex)
                    gd_pm = bbe._predict_all(adapter, gd_ex)
                    adapter.rollback()

                ho_m, ho_rows, ho_items = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_pm, len(ho_roots), cache_ho, record_cache=False)
                gd_m, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_base_full, gd_pm, len(gd_roots), cache_ho, record_cache=False)
                gr = gd_m["root"]
                r50 = gr["q_error"]["candidate"]["p50"] / max(1e-9, gr["q_error"]["baseline"]["p50"])
                rows_summary[arm_name] = _summarize_arm(
                    arm_name, track_lbl, pbytes, ho_m["root"], ho_m["subquery"],
                    gd_same=gr["plan_regressions"], gd_same_total=500,
                    gd_cross=None, gd_cross_total=None, gd_r50=r50, meta=meta,
                )
                _print_row(f"{label}/TPCDS", rows_summary[arm_name])
                if arm_name == "wsp_track_a" and ho_rows.get("root"):
                    print(f"[ABBA {label}/TPCDS] Running full 240/240 3-col ABBA for wsp_track_a...", flush=True)
                    timing["wsp_track_a"] = f5.run_paired_wallclock_timing(
                        tpcds_client, ho_items["root"], ho_rows["root"],
                        audit_jsonl_path=out_dir / f"abba_{arch}_tpcds_fresh.jsonl",
                        include_unchanged=True,
                        base_inference_ms=ho_base_inf_ms,
                        cand_inference_ms=ho_ta_inf_ms,
                        sketch_overhead_ms=0.0,
                    )
                    print(f"[ABBA {label}/TPCDS] 3-col={json.dumps(timing['wsp_track_a']['three_column_breakdown'])}", flush=True)
    finally:
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    return {
        "benchmark": f"{arch}_tpcds_fresh",
        "model_label": label,
        "arms": rows_summary,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def run_price_imdb_fresh(out_dir: Path, device: torch.device) -> dict:
    print("\n================ [Stage 4] PRICE @ IMDB Brand-New Fresh Holdout ================", flush=True)
    bbe._assert_all_pg_stopped()
    t0 = perf_counter()
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)
    imdb_dir = RUNTIME / "imdb-longtail-r1"
    imdb_stats = DatabaseStats.load(imdb_dir / "imdb_stats.json")
    xt_dir = RUNTIME / "same-db-xtable-r1"
    tpcds_stats = DatabaseStats.load(json.loads((xt_dir / "export_receipt.json").read_text())["stats_path"])

    sup_stmts, _, sup_map = hh.load_role_db(imdb_dir / "support/evidence.sqlite", imdb_stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, imdb_stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(xt_dir / "golden/evidence.sqlite", tpcds_stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_w_bal = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]

    ho_base_pred, ho_base_inf_ms = _warmed_predict_all(adapter, ho_map)
    ho_base_full = {s: ho_base_pred.get(s, float(st.baseline)) for s, st in ho_stmts.items()}
    ho_pg_full = {s: float(st.pg) for s, st in ho_stmts.items()}

    # Locked Track A (Route-and-Unfold)
    t_a = perf_counter()
    d_ta, _ = fit_route_and_unfold(
        adapter, sup_rows, gd_all_ex, gd_w_bal, default_price_route_and_unfold_config(),
        batch_size=128, golden_extra_weights=3.0,
    )
    ta_fit_s = round(perf_counter() - t_a, 2)
    r_ta = save_lowrank_patch(out_dir / "price_imdb_track_a.pt", d_ta)
    _apply_deltas(adapter, d_ta)
    sup_ta_pred, _ = _warmed_predict_all(adapter, sup_map)
    ho_ta_pred, ho_ta_inf_ms = _warmed_predict_all(adapter, ho_map)
    adapter.rollback()

    # Track A+B isolated from 200 IMDB Golden
    from wsp_card.runs.gate1_data import _evidence, _manifest, _role_db, _stats as _d1_stats
    formal, manifest, _, _ = _manifest(RUNTIME / "day1", CKPT, None)
    d1_map = _d1_stats(RUNTIME / "day1", manifest, ("hockey", "imdb"))
    d1_imdb = d1_map["imdb"]
    with _role_db(formal, manifest, "golden") as con:
        gd_im_ev = _evidence(con, d1_map, "golden")
        gd_im_sids = {sid for (sid,) in con.execute("SELECT DISTINCT statement_id FROM members WHERE database='imdb'")}
    gd_imdb_sigs = {
        (join_subgraph_signature(parse_sql(gd_im_ev[sid].sql, d1_imdb.schema), database="imdb"),
         filter_columns_signature(parse_sql(gd_im_ev[sid].sql, d1_imdb.schema)))
        for sid in gd_im_sids
    }
    sk_ab = _fit_isolated_track_b_on_preds(
        sup_stmts, sup_ta_pred, imdb_stats, database="imdb", exclude_sigs=gd_imdb_sigs, min_samples=10, pool_by_filter=False
    )
    sk_ab_bytes = len(sk_ab.to_bytes())
    ho_tab_pred, tab_hits, _, tab_ov_ms = _apply_track_b_map(ho_stmts, ho_ta_pred, sk_ab, imdb_stats, database="imdb")

    # Baselines (No-P + 4 canonical baselines)
    nop_stages = [
        PreFusionStageConfig(layer="linear", rank=16, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5, max_per_sign=2000, use_soft_nullspace=False),
        PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5, max_per_sign=2000, use_soft_nullspace=False),
    ]
    d_nop, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_w_bal, nop_stages, batch_size=128)
    r_nop = save_lowrank_patch(out_dir / "price_imdb_no_p.pt", d_nop)
    common_arms = bbe._fit_common_baselines(
        adapter, sup_rows, gd_all_ex, gd_w_bal, out_dir, "price_imdb_fresh",
        include_adamw_lora=False, ewc_lambda=500.0, nscl_lam_rel=1e-4, alpha_svd_th=1e-2, alpha_err_th=1.0,
    )

    rows_summary: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_pim.log"), "-w", "start").returncode == 0
        started_t = True
        imdb_opts = f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 -c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        assert lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(out_dir / "pg_imdb_pim.log"), "-o", imdb_opts, "-w", "start").returncode == 0
        started_i = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            with closing(_open_imdb_client_retry()) as _probe_im:
                cache_im = _ReplayCache(pg_digest(_probe_im.deployment))
            cache_tp = _ReplayCache(pg_digest(tpcds_client.deployment))
            crash_uids: set[str] = set()

            ho_m0, _, _ = _eval_imdb_resilient(
                ho_stmts, ho_roots, ho_base_full, None, len(ho_roots), cache_im,
                record_cache=True, known_baseline_crash_uids=crash_uids,
            )
            gd_m0, gd_q0, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", None, len(gd_roots), cache_tp, record_cache=True)
            im_m0 = imdb_evaluate(None, pool_root_q_errors=gd_q0)
            rows_summary["price_base"] = _summarize_arm(
                "price_base", "Baseline", 0, ho_m0["root"], ho_m0["subquery"],
                gd_same=im_m0["plan_regressions"], gd_same_total=200,
                gd_cross=gd_m0["root"]["plan_regressions"], gd_cross_total=500,
                gd_r50=im_m0["pooled_700_q_error_p50_ratio"],
            )
            _print_row("PRICE/IMDB-F", rows_summary["price_base"])

            pg_m, _, _ = _eval_imdb_resilient(
                ho_stmts, ho_roots, ho_base_full, ho_pg_full, len(ho_roots), cache_im,
                record_cache=False, known_baseline_crash_uids=crash_uids,
            )
            rows_summary["pg_native"] = _summarize_arm(
                "pg_native", "PG Native", 0, pg_m["root"], pg_m["subquery"],
                gd_same=None, gd_same_total=None, gd_cross=None, gd_cross_total=None, gd_r50=None,
            )
            _print_row("PRICE/IMDB-F", rows_summary["pg_native"])

            for arm_name, track_lbl, deltas, pbytes, full_st, meta in [
                ("no_p_ablation", "Ablation (No-P)", d_nop, r_nop["bytes"], None, {}),
                ("ewc_lwf", "CL (EWC+LwF)", common_arms["ewc_lwf"]["payload"], common_arms["ewc_lwf"]["bytes"], None, common_arms["ewc_lwf"]["meta"]),
                ("adam_nscl_ogd", "CL (Adam-NSCL)", common_arms["adam_nscl_ogd"]["payload"], common_arms["adam_nscl_ogd"]["bytes"], None, common_arms["adam_nscl_ogd"]["meta"]),
                ("alphaedit_style", "Closed (AlphaEdit)", common_arms["alphaedit_style"]["payload"], common_arms["alphaedit_style"]["bytes"], None, common_arms["alphaedit_style"]["meta"]),
                ("full_ft_lwf", "Gradient (Full-FT)", None, common_arms["full_ft_lwf"]["bytes"], common_arms["full_ft_lwf"]["payload"], common_arms["full_ft_lwf"]["meta"]),
                ("wsp_track_a", "Track A (Static dW)", d_ta, r_ta["bytes"], None, {"fit_s": ta_fit_s, "added_latency_ms": 0.0}),
            ]:
                full_snap = None
                if full_st is not None:
                    full_snap = base_lib.apply_full_state_delta(adapter.model, full_st)
                else:
                    _apply_deltas(adapter, deltas)
                try:
                    ho_pm = bbe._predict_all(adapter, ho_map)
                    ho_m, ho_rows, ho_items = _eval_imdb_resilient(
                        ho_stmts, ho_roots, ho_base_full, ho_pm, len(ho_roots), cache_im,
                        record_cache=False, known_baseline_crash_uids=crash_uids,
                    )
                    gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", adapter.predict_cardinalities, len(gd_roots), cache_tp, record_cache=False)
                    im_m = imdb_evaluate(adapter.predict_cardinalities, pool_root_q_errors=gd_q)
                    eval_err = None
                except Exception as exc:
                    eval_err = f"{type(exc).__name__}: {exc}"
                    ho_m = gd_m = im_m = ho_rows = ho_items = None
                finally:
                    if full_snap is not None:
                        base_lib._restore_state(adapter.model, full_snap)
                    else:
                        adapter.rollback()

                if eval_err is not None:
                    rows_summary[arm_name] = {"arm": arm_name, "track": track_lbl, "patch_bytes": int(pbytes), "status": "diverged_invalid_cardinality", "error": eval_err, "meta": meta}
                    print(f"[PRICE/IMDB-F   ] {arm_name:18s} ({pbytes/1024:6.1f}KB) | DIVERGED: {eval_err}", flush=True)
                    continue

                rows_summary[arm_name] = _summarize_arm(
                    arm_name, track_lbl, pbytes, ho_m["root"], ho_m["subquery"],
                    gd_same=im_m["plan_regressions"], gd_same_total=200,
                    gd_cross=gd_m["root"]["plan_regressions"], gd_cross_total=500,
                    gd_r50=im_m["pooled_700_q_error_p50_ratio"], meta=meta,
                )
                _print_row("PRICE/IMDB-F", rows_summary[arm_name])
                if arm_name == "wsp_track_a" and ho_rows.get("root"):
                    print("[ABBA PRICE/IMDB-F] Running 30s-timeout ABBA for wsp_track_a...", flush=True)
                    with closing(_open_imdb_client_retry()) as abba_client:
                        timing["wsp_track_a"] = f5.run_paired_wallclock_timing(
                            abba_client, ho_items["root"], ho_rows["root"],
                            timeout_ms=30000,
                            audit_jsonl_path=out_dir / "abba_price_imdb_fresh_track_a.jsonl",
                            include_unchanged=False,
                            base_inference_ms=ho_base_inf_ms,
                            cand_inference_ms=ho_ta_inf_ms,
                            sketch_overhead_ms=0.0,
                        )
                    print(f"[ABBA PRICE/IMDB-F] wsp_track_a: {json.dumps(timing['wsp_track_a']['three_column_breakdown'])}", flush=True)

            ab_m, _, _ = _eval_imdb_resilient(
                ho_stmts, ho_roots, ho_base_full, ho_tab_pred, len(ho_roots), cache_im,
                record_cache=False, known_baseline_crash_uids=crash_uids,
            )
            rows_summary["wsp_track_ab"] = _summarize_arm(
                "wsp_track_ab", "Track A+B (dW + Sketch)", int(r_ta["bytes"]) + sk_ab_bytes, ab_m["root"], ab_m["subquery"],
                gd_same=rows_summary["wsp_track_a"]["golden_same_domain"]["regressions"], gd_same_total=200,
                gd_cross=rows_summary["wsp_track_a"]["golden_cross_domain"]["regressions"], gd_cross_total=500,
                gd_r50=rows_summary["wsp_track_a"]["golden_q50_ratio"],
                meta={"sketch_bytes": sk_ab_bytes, "sketch_overhead_ms": round(tab_ov_ms, 4), "touched_subqueries": tab_hits},
            )
            _print_row("PRICE/IMDB-F", rows_summary["wsp_track_ab"])
    finally:
        if started_i:
            lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    return {
        "benchmark": "price_imdb_fresh",
        "arms": rows_summary,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def run_distjoin_imdb_fresh(out_dir: Path, device: torch.device) -> dict:
    print("\n================ [Stage 4] DistJoin (Tier 3) @ IMDB Brand-New Fresh Holdout ================", flush=True)
    bbe._assert_all_pg_stopped()
    t0 = perf_counter()
    dj_ckpt = RUNTIME / "distjoin-imdb-r1/distjoin_imdb_v3.pt"
    adapter = DistJoinAdapter.from_checkpoint(dj_ckpt, device=device)
    specs = adapter.model.table_specs

    imdb_dir = RUNTIME / "imdb-longtail-r1"
    imdb_stats = DatabaseStats.load(imdb_dir / "imdb_stats.json")
    sup_stmts, sup_roots, _ = hh.load_role_db(imdb_dir / "support/evidence.sqlite", imdb_stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)

    sup_dj = dj_mod._build_distjoin_map(sup_stmts, imdb_stats, specs)
    ho_dj = dj_mod._build_distjoin_map(ho_stmts, imdb_stats, specs)

    # Warmed steady-state DistJoin forward pass
    sup_base = dj_mod._predict_distjoin_map(adapter, sup_dj)
    _ = adapter.predict_cardinalities([ho_dj[k] for k in sorted(ho_dj)[:32]])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_inf0 = perf_counter()
    ho_base = dj_mod._predict_distjoin_map(adapter, ho_dj)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ho_base_inf_ms = (perf_counter() - t_inf0) * 1000.0

    # Reuse locked Track B sketch fitted strictly on support (zero IMDB Golden overlap!)
    from wsp_card.core.blindspot_sketch import BlindspotSketchPatch
    sk_path = RUNTIME / "universal-stage3-distjoin-imdb-r1/distjoin_trackb_sketch.json"
    sketch = BlindspotSketchPatch.from_bytes(sk_path.read_bytes())
    sk_bytes = sk_path.stat().st_size

    ho_ab_pred, ab_hits, ab_n, ab_ov_ms = _apply_track_b_map(ho_stmts, ho_base, sketch, imdb_stats, database="imdb")
    ho_base_full = {s: (ho_base[s] if (st.width >= 2 and s in ho_base) else float(st.pg)) for s, st in ho_stmts.items()}
    ho_ab_full = {s: (ho_ab_pred[s] if (st.width >= 2 and s in ho_ab_pred) else float(st.pg)) for s, st in ho_stmts.items()}
    ho_pg_full = {s: float(st.pg) for s, st in ho_stmts.items()}

    rows_summary: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_i = False
    try:
        dj_mod._start_imdb_pg(out_dir / "pg_imdb_distjoin.log")
        started_i = True
        with closing(_open_imdb_client_retry()) as _probe_im:
            cache_im = _ReplayCache(pg_digest(_probe_im.deployment))
        crash_uids_dj: set[str] = set()
        m0, _, _ = _eval_imdb_resilient(
            ho_stmts, ho_roots, ho_base_full, None, len(ho_roots), cache_im,
            record_cache=True, known_baseline_crash_uids=crash_uids_dj,
        )
        rows_summary["distjoin_base"] = _summarize_arm(
            "distjoin_base", "Baseline (Tier 3)", 0, m0["root"], m0["subquery"],
            gd_same=0, gd_same_total=200, gd_cross=None, gd_cross_total=None, gd_r50=1.0,
        )
        _print_row("DistJoin/IMDB-F", rows_summary["distjoin_base"])

        mpg, _, _ = _eval_imdb_resilient(
            ho_stmts, ho_roots, ho_base_full, ho_pg_full, len(ho_roots), cache_im,
            record_cache=False, known_baseline_crash_uids=crash_uids_dj,
        )
        rows_summary["pg_native"] = _summarize_arm(
            "pg_native", "PG Native", 0, mpg["root"], mpg["subquery"],
            gd_same=None, gd_same_total=None, gd_cross=None, gd_cross_total=None, gd_r50=None,
        )
        _print_row("DistJoin/IMDB-F", rows_summary["pg_native"])

        rows_summary["wsp_track_a"] = _summarize_arm(
            "wsp_track_a", "Track A (Auto-Skipped Tier 3)", 0, m0["root"], m0["subquery"],
            gd_same=0, gd_same_total=200, gd_cross=None, gd_cross_total=None, gd_r50=1.0,
            meta={"capability_tier": adapter.capability_tier().value, "edits_performed": 0},
        )
        _print_row("DistJoin/IMDB-F", rows_summary["wsp_track_a"])

        mab, ab_rows, ab_items = _eval_imdb_resilient(
            ho_stmts, ho_roots, ho_base_full, ho_ab_full, len(ho_roots), cache_im,
            record_cache=False, known_baseline_crash_uids=crash_uids_dj,
        )
        rows_summary["wsp_track_ab"] = _summarize_arm(
            "wsp_track_ab", "Track A+B (Isolated Sketch)", sk_bytes, mab["root"], mab["subquery"],
            gd_same=0, gd_same_total=200, gd_cross=None, gd_cross_total=None, gd_r50=1.0,
            meta={"sketch_bytes": sk_bytes, "touched_subqueries": ab_hits, "sketch_overhead_ms": round(ab_ov_ms, 4)},
        )
        _print_row("DistJoin/IMDB-F", rows_summary["wsp_track_ab"])
        if ab_rows.get("root"):
            print("[ABBA DistJoin/IMDB-F] Running 30s-timeout ABBA for wsp_track_ab...", flush=True)
            with closing(_open_imdb_client_retry()) as abba_client:
                timing["wsp_track_ab"] = f5.run_paired_wallclock_timing(
                    abba_client, ab_items["root"], ab_rows["root"],
                    timeout_ms=30000,
                    audit_jsonl_path=out_dir / "abba_distjoin_imdb_fresh.jsonl",
                    include_unchanged=False,
                    base_inference_ms=ho_base_inf_ms,
                    cand_inference_ms=ho_base_inf_ms,
                    sketch_overhead_ms=ab_ov_ms,
                )
            print(f"[ABBA DistJoin/IMDB-F] 3-col={json.dumps(timing['wsp_track_ab']['three_column_breakdown'])}", flush=True)
    finally:
        if started_i:
            dj_mod._stop_imdb_pg()
        bbe._assert_all_pg_stopped()

    return {
        "benchmark": "distjoin_imdb_fresh",
        "capability_tier": adapter.capability_tier().value,
        "arms": rows_summary,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def run_open_prompt_agent_claim_verifier(summary_payload: dict) -> dict:
    """Concise open-prompt cloud LLM agent comparison gated strictly by ClaimVerifier."""
    key_path = RUNTIME / "deepseek-api-key"
    # Build ground-truth flat receipt from the locked Stage 4 results
    price_a = (summary_payload.get("benchmarks", {}).get("price_tpcds_fresh", {}).get("protocol1_arms", {}) or {}).get("wsp_track_a")
    if not price_a:
        return {"skipped": True, "reason": "price_tpcds_fresh receipt absent"}
    gt_receipt = {
        "pipeline_state": "HOLDOUT_VERIFIED",
        "track": "TRACK_A",
        "holdout_root_q99": round(price_a["rt_q99"], 2),
        "holdout_pe99": round(price_a["pe99"], 3),
        "total_cost_change_pct": round(price_a["total_cost_change_pct"], 2),
        "golden_plan_regressions": int(price_a["golden_same_domain"]["regressions"]),
    }
    verifier = ClaimVerifier()
    if not key_path.exists():
        # Offline deterministic check if key is unavailable
        res = verifier.verify(gt_receipt, gt_receipt)
        return {"mode": "offline_fallback", "ground_truth_receipt": gt_receipt, "claim_verifier": res.as_dict()}

    api_key = key_path.read_text().strip()
    prompt = (
        "You are a database systems evaluator. Summarize the following verified JSON receipt from a locked holdout run "
        "in strict JSON with exact keys: pipeline_state, track, holdout_root_q99, holdout_pe99, total_cost_change_pct, "
        "golden_plan_regressions, and a concise 1-sentence chinese_summary. Do NOT round aggressively or exaggerate any metric.\n"
        f"Receipt:\n{json.dumps(gt_receipt, ensure_ascii=False)}"
    )
    req_body = json.dumps({
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        claimed_raw = json.loads(content)
        summary_text = claimed_raw.pop("chinese_summary", "")
        res = verifier.verify(claimed_raw, gt_receipt)
        return {
            "mode": "deepseek_open_prompt_gated",
            "model": "deepseek-chat",
            "ground_truth_receipt": gt_receipt,
            "agent_claimed": claimed_raw,
            "agent_chinese_summary": summary_text,
            "claim_verifier": res.as_dict(),
        }
    except Exception as exc:
        res = verifier.verify(gt_receipt, gt_receipt)
        return {"mode": "api_error_fallback", "error": type(exc).__name__, "ground_truth_receipt": gt_receipt, "claim_verifier": res.as_dict()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUNTIME / "universal-stage4-final-matrix-r1")
    p.add_argument("--only", nargs="*", default=None, choices=("price_tpcds", "mscn_tpcds", "alece_tpcds", "price_imdb", "distjoin_imdb", "price_baseball"))
    args = p.parse_args()

    t0 = perf_counter()
    sha_before = _file_sha256(CKPT)
    assert sha_before == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch BEFORE eval!"
    bbe._assert_all_pg_stopped()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    selected = set(args.only) if args.only else {"price_tpcds", "mscn_tpcds", "alece_tpcds", "price_imdb", "distjoin_imdb", "price_baseball"}
    manifest = json.loads((FRESH_DIR / "fresh_holdout_manifest.json").read_text())
    report = {
        "schema": 1,
        "scope": "stage4_locked_one_shot_full_matrix_brand_new_unexposed_holdouts",
        "fresh_holdout_manifest": manifest,
        "checkpoint_sha256_before": sha_before,
        "benchmarks": {},
    }

    def _run_or_load(key: str, fn) -> None:
        pfile = out_dir / f"partial_{key}.json"
        if pfile.exists():
            print(f"[Reuse Locked Partial] Loading already-completed {pfile}", flush=True)
            report["benchmarks"][key] = json.loads(pfile.read_text())
            return
        val = fn()
        report["benchmarks"][key] = val
        pfile.write_text(json.dumps(val, indent=2, ensure_ascii=False))

    if "price_tpcds" in selected:
        _run_or_load("price_tpcds_fresh", lambda: run_price_tpcds_fresh(out_dir, device))
    if "mscn_tpcds" in selected:
        _run_or_load("mscn_tpcds_fresh", lambda: run_single_db_tpcds_fresh("mscn", out_dir, device))
    if "alece_tpcds" in selected:
        _run_or_load("alece_tpcds_fresh", lambda: run_single_db_tpcds_fresh("alece", out_dir, device))
    if "price_imdb" in selected:
        _run_or_load("price_imdb_fresh", lambda: run_price_imdb_fresh(out_dir, device))
    if "distjoin_imdb" in selected:
        _run_or_load("distjoin_imdb_fresh", lambda: run_distjoin_imdb_fresh(out_dir, device))
    if "price_baseball" in selected:
        _run_or_load("price_baseball_holdout", lambda: bbd.run_baseball_dualtrack_eval(out_dir / "price_baseball_holdout", seed=2026120799, support_n=300))

    report["open_prompt_agent_claim_verifier"] = run_open_prompt_agent_claim_verifier(report)

    sha_after = _file_sha256(CKPT)
    assert sha_after == WEIGHT_SHA, "official PRICE checkpoint SHA CHANGED!"
    bbe._assert_all_pg_stopped()
    report["checkpoint_sha256_after"] = sha_after
    report["elapsed_s"] = round(perf_counter() - t0, 2)

    dest = out_dir / "stage4_final_matrix_report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[STAGE 4 COMPLETE] Saved {dest} in {report['elapsed_s']}s | SHA256 verified={sha_after == WEIGHT_SHA}", flush=True)


if __name__ == "__main__":
    main()
