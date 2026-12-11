"""Live PG 13.1 V7 three-tier unlabeled risk-budgeted WSP-Card evaluation.

Evaluates ``strict`` (0% Golden target), ``balanced`` (<=1% Golden target), and
``aggressive`` (<=3% Golden target) risk profiles across:
  - Track A (4 whitebox architectures, identical editable layers as strict baseline):
      * ``PRICE @ TPC-DS fresh (240)`` + 500 TPC-DS & 200 IMDB Golden (+ 240/240 ABBA)
      * ``MSCN @ TPC-DS fresh (240)`` + 500 TPC-DS Golden
      * ``ALECE-PyTorch @ TPC-DS fresh (240)`` + 500 TPC-DS Golden
      * ``QueryFormer (3-Layer & Pre3) @ TPC-DS fresh (240)`` + 500 TPC-DS Golden
      * ``PRICE @ IMDB fresh (150)`` + 200 IMDB & 500 TPC-DS Golden (+ 30s ABBA)
  - Track B (mild relaxation across blackbox / decoupled estimators):
      * ``DistJoin v3 @ IMDB fresh (150)`` + 200 IMDB Golden
      * ``PG 13.1 Native @ IMDB fresh (150)`` + 200 IMDB Golden
      * ``PG 13.1 Native @ TPC-DS fresh (240)`` + 500 TPC-DS Golden
  - Synchronized Step-5 ``RiskAcceptanceGate`` verdicts and matched-risk fair comparison
    against DDUp / AlphaEdit / LIMAO at ``0%``, ``<=1%``, and ``<=3%`` Golden regression budgets.
"""
from __future__ import annotations

from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_distjoin_imdb as dj_mod
from tools import wsp_eval_factorized_trackb as ftb
from tools import wsp_eval_four_methods as fm
from tools import wsp_eval_matrix_closure as mc
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools.wsp_pg_eval_common import (
    CKPT_PRICE,
    RUNTIME,
    WEIGHT_SHA,
    eval_imdb_golden_200,
    eval_imdb_resilient,
    load_imdb_golden_context,
    open_imdb_client_retry,
    rebase_stmts,
    start_imdb_pg,
    stop_imdb_pg,
)
from wsp_card.adapters.distjoin_adapter import DistJoinAdapter
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.factorized_sketch import (
    FactorizedSketchConfig,
    apply_factorized_sketch_cards,
    fit_factorized_soft_nullspace_sketch,
    save_factorized_sketch,
)
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    AutoCalibrateConfig,
    auto_calibrate_pre_fusion,
    factorize_lowrank_patch,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.pipeline import acceptance_gate_for_risk_profile
from wsp_card.runs.gate3_judge import _ReplayCache

OUT_DIR = RUNTIME / "risk-budget-eval-r1"
FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"
IMDB_DIR = RUNTIME / "imdb-longtail-r1"
PROFILES = ("strict", "balanced", "aggressive")


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _fit_or_load_track_a(
    cache_tag: str,
    adapter,
    rows,
    gd_ex,
    gd_w,
    cfg: AutoCalibrateConfig,
) -> tuple[dict[str, torch.Tensor], int, float, dict]:
    """Fit Track-A patch offline and persist to disk cache so Phase 2 is always resumable."""
    cdir = OUT_DIR / "fitted_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    pt_path = cdir / f"{cache_tag}.pt"
    meta_path = cdir / f"{cache_tag}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        deltas = load_lowrank_patch(pt_path) if (meta.get("patch_bytes", 0) > 0 and pt_path.exists()) else {}
        return deltas, int(meta["patch_bytes"]), float(meta["fit_s"]), dict(meta["rep"])

    t0 = perf_counter()
    deltas, rep = auto_calibrate_pre_fusion(adapter, rows, gd_ex, gd_w, config=cfg)
    fit_s = round(perf_counter() - t0, 2)
    if deltas:
        srec = save_lowrank_patch(pt_path, deltas, max_rank=cfg.max_rank)
        pbytes = int(srec["bytes"])
    else:
        pbytes = 0
    rep_light = {k: v for k, v in rep.items() if k not in ("final_stage_metas", "final_pass2_metas", "final_route_meta")}
    meta_path.write_text(json.dumps({"patch_bytes": pbytes, "fit_s": fit_s, "rep": rep_light}, indent=2, ensure_ascii=False))
    return deltas, pbytes, fit_s, rep_light


def _apply_predict_and_restore(adapter, deltas: dict, ho_map: dict, gd_map: dict) -> tuple[dict, dict, float]:
    if not deltas:
        ho_bp, ho_ms = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
        gd_bp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
        return ho_bp, gd_bp, ho_ms
    for lname, dw in deltas.items():
        adapter.apply_delta(lname, dw)
    try:
        ho_cp, ho_ms = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
        gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
    finally:
        adapter.rollback()
    return ho_cp, gd_cp, ho_ms


def _attach_gate_verdict(row: dict, profile: str) -> dict:
    gate = acceptance_gate_for_risk_profile(profile)
    gd_same = row.get("golden_same_domain") or {}
    gd_cross = row.get("golden_cross_domain") or {}
    verdict = gate.evaluate(
        golden_same_regressions=int(gd_same.get("regressions", 0)),
        golden_same_total=int(gd_same.get("total", 0)),
        golden_q50_ratio=float(row.get("golden_q50_ratio", 1.0)),
        golden_cross_regressions=int(gd_cross.get("regressions", 0)) if gd_cross else 0,
        golden_cross_total=int(gd_cross.get("total", 0)) if gd_cross else 0,
        total_cost_change_pct=float(row.get("total_cost_change_pct", 0.0)),
        scope="holdout",
    )
    row["step5_gate_passed"] = bool(verdict.passed)
    row["step5_gate_reason"] = verdict.reason
    row["step5_gate_summary"] = verdict.summary
    return row


def _build_matched_risk_comparison(track_a_results: dict) -> list[dict]:
    """Build fair matched-risk-tier comparison (0%, <=1%, <=3%) vs DDUp / AlphaEdit / LIMAO."""
    ms_path = RUNTIME / "matched-safety-pareto-r1/matched_safety_report.json"
    fm_tp_path = RUNTIME / "four-methods-comparison-r1/four_methods_tpcds_report.json"
    fm_im_path = RUNTIME / "four-methods-comparison-r1/four_methods_imdb_report.json"
    s4_path = RUNTIME / "universal-stage4-final-matrix-r1/stage4_final_matrix_report.json"
    qf_path = RUNTIME / "queryformer-tpcds-r1/queryformer_tpcds_report.json"

    ms = json.loads(ms_path.read_text()) if ms_path.exists() else {}
    fm_tp = json.loads(fm_tp_path.read_text()) if fm_tp_path.exists() else {}
    fm_im = json.loads(fm_im_path.read_text()) if fm_im_path.exists() else {}
    s4 = json.loads(s4_path.read_text()) if s4_path.exists() else {}
    qf = json.loads(qf_path.read_text()) if qf_path.exists() else {}

    def _entry_passes(entry: dict, profile: str) -> bool:
        gate = acceptance_gate_for_risk_profile(profile)
        gs = entry.get("golden_same_domain") or {}
        gc = entry.get("golden_cross_domain") or {}
        v = gate.evaluate(
            golden_same_regressions=int(gs.get("regressions", 0)),
            golden_same_total=int(gs.get("total", 0)),
            golden_q50_ratio=float(entry.get("golden_q50_ratio", 1.0)),
            golden_cross_regressions=int(gc.get("regressions", 0)) if gc else 0,
            golden_cross_total=int(gc.get("total", 0)) if gc else 0,
        )
        return bool(v.passed)

    def _best_in_tier(candidates: list[dict], profile: str) -> dict | None:
        passing = [c for c in candidates if _entry_passes(c, profile)]
        if not passing:
            return None
        # Choose lowest total_cost_change_pct (tie-break by net improvements, then rt_q99)
        passing.sort(
            key=lambda c: (
                float(c.get("total_cost_change_pct", 0.0)),
                -(int(c.get("plan_improvements_5pct", 0)) - int(c.get("plan_regressions_5pct", 0))),
                float(c.get("rt_q99", 1e9)),
            )
        )
        return passing[0]

    # Assemble all verified baseline candidates per benchmark from on-disk receipts
    baseline_pools: dict[str, dict[str, list[dict]]] = {
        "price_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "mscn_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "alece_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "queryformer_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "price_imdb_fresh": {"ddup": [], "alphaedit": [], "limao": []},
    }

    # From matched_safety sweeps (51 configs across MSCN, ALECE, PRICE@IMDB)
    for bkey in ("mscn_tpcds_fresh", "alece_tpcds_fresh", "price_imdb_fresh"):
        sw = (ms.get("sweeps") or {}).get(bkey) or {}
        for m in ("ddup", "alphaedit", "limao"):
            for r in sw.get(m) or []:
                if isinstance(r, dict) and "total_cost_change_pct" in r:
                    baseline_pools[bkey][m].append(r)

    # From four_methods_tpcds_report.json (DDUp & LIMAO defaults across 4 archs)
    for bkey_src, bkey_dst in [
        ("price_tpcds_fresh", "price_tpcds_fresh"),
        ("mscn_tpcds_fresh", "mscn_tpcds_fresh"),
        ("alece_tpcds_fresh", "alece_tpcds_fresh"),
        ("queryformer_tpcds_fresh", "queryformer_tpcds_fresh"),
    ]:
        res_b = (fm_tp.get("results") or {}).get(bkey_src) or {}
        for m in ("ddup", "limao"):
            if m in res_b:
                baseline_pools[bkey_dst][m].append(res_b[m])

    # From four_methods_imdb_report.json (DDUp & LIMAO defaults on PRICE@IMDB)
    for m in ("ddup", "limao"):
        if m in (fm_im.get("results") or {}):
            baseline_pools["price_imdb_fresh"][m].append(fm_im["results"][m])

    # AlphaEdit defaults from stage4_final_matrix_report.json & queryformer_tpcds_report.json
    for bkey in ("price_tpcds_fresh", "mscn_tpcds_fresh", "alece_tpcds_fresh", "price_imdb_fresh"):
        b = (s4.get("benchmarks") or {}).get(bkey) or {}
        arms = b.get("protocol1_arms") or b.get("arms") or {}
        if "alphaedit_style" in arms:
            baseline_pools[bkey]["alphaedit"].append(arms["alphaedit_style"])
    if "alphaedit_style" in (qf.get("arms") or {}):
        baseline_pools["queryformer_tpcds_fresh"]["alphaedit"].append(qf["arms"]["alphaedit_style"])

    # Build WSP pools per benchmark (include our 3 evaluated risk profiles; for QF merge 3layer & pre3)
    wsp_pools: dict[str, list[dict]] = {
        "price_tpcds_fresh": [track_a_results["price_tpcds_fresh"][p] for p in PROFILES if p in track_a_results["price_tpcds_fresh"]],
        "mscn_tpcds_fresh": [track_a_results["mscn_tpcds_fresh"][p] for p in PROFILES if p in track_a_results["mscn_tpcds_fresh"]],
        "alece_tpcds_fresh": [track_a_results["alece_tpcds_fresh"][p] for p in PROFILES if p in track_a_results["alece_tpcds_fresh"]],
        "queryformer_tpcds_fresh": (
            [track_a_results["queryformer_3layer_tpcds_fresh"][p] for p in PROFILES if p in track_a_results["queryformer_3layer_tpcds_fresh"]]
            + [track_a_results["queryformer_pre3_tpcds_fresh"][p] for p in PROFILES if p in track_a_results["queryformer_pre3_tpcds_fresh"]]
        ),
        "price_imdb_fresh": [track_a_results["price_imdb_fresh"][p] for p in PROFILES if p in track_a_results["price_imdb_fresh"]],
    }

    rows: list[dict] = []
    for bkey in ("price_tpcds_fresh", "mscn_tpcds_fresh", "alece_tpcds_fresh", "queryformer_tpcds_fresh", "price_imdb_fresh"):
        for tier in PROFILES:
            for mname, pool in [
                ("WSP-Card", wsp_pools[bkey]),
                ("DDUp", baseline_pools[bkey]["ddup"]),
                ("AlphaEdit", baseline_pools[bkey]["alphaedit"]),
                ("LIMAO", baseline_pools[bkey]["limao"]),
            ]:
                best = _best_in_tier(pool, tier)
                if best is None:
                    rows.append({
                        "benchmark": bkey,
                        "risk_tier": tier,
                        "method": mname,
                        "passed": False,
                        "cost_change_pct": None,
                        "imp": None,
                        "reg": None,
                        "rt_q99": None,
                        "pe99": None,
                        "gd_same": None,
                        "gd_cross": None,
                        "r50": None,
                        "patch_kb": None,
                    })
                else:
                    gs = best.get("golden_same_domain") or {}
                    gc = best.get("golden_cross_domain") or {}
                    rows.append({
                        "benchmark": bkey,
                        "risk_tier": tier,
                        "method": mname,
                        "passed": True,
                        "cost_change_pct": round(float(best.get("total_cost_change_pct", 0.0)), 2),
                        "imp": int(best.get("plan_improvements_5pct", 0)),
                        "reg": int(best.get("plan_regressions_5pct", 0)),
                        "rt_q99": round(float(best.get("rt_q99", 0.0)), 2),
                        "pe99": round(float(best.get("pe99", 0.0)), 3),
                        "gd_same": f"{gs.get('regressions', 0)}/{gs.get('total', 0)}",
                        "gd_cross": f"{gc.get('regressions', 0)}/{gc.get('total', 0)}" if gc else "-",
                        "r50": round(float(best.get("golden_q50_ratio", 1.0)), 4),
                        "patch_kb": round(float(best.get("patch_bytes", 0)) / 1024.0, 1),
                    })
    return rows


def main() -> None:
    t_all = perf_counter()
    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    bbe._assert_all_pg_stopped()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tpcds_stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")

    sup_tp_stmts, sup_tp_roots, sup_tp_price = hh.load_role_db(XT_DIR / "support/evidence.sqlite", tpcds_stats)
    ho_tp_stmts, ho_tp_roots, ho_tp_price = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", tpcds_stats)
    gd_tp_stmts, gd_tp_roots, gd_tp_price = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", tpcds_stats)

    sup_im_stmts, sup_im_roots, sup_im_price = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    ho_im_stmts, ho_im_roots, ho_im_price = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)

    print("\n================ [Risk-Budget Eval] Phase 1: Offline Fitting (ALL PG STOPPED) ================", flush=True)

    # ---- Track A: 1. QueryFormer (3-Layer & Pre3) @ TPC-DS ----
    ad_q, sup_q, ho_q, gd_q = mc._load_queryformer_tpcds_context(tpcds_stats, sup_tp_stmts, ho_tp_stmts, gd_tp_stmts, device)
    sup_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, sup_q)
    ho_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, ho_q)
    gd_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, gd_q)
    sup_q_rows = mc._build_sup_rows("queryformer", sup_tp_stmts, sup_tp_roots, sup_q, sup_q_bp, tpcds_stats)
    gd_q_list = [gd_q[k] for k in sorted(gd_q)]

    qf3_fitted, qfp3_fitted = {}, {}
    for prof in PROFILES:
        d3, pbytes, fit_s, rep3 = _fit_or_load_track_a(
            f"qf3_{prof}", ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list), AutoCalibrateConfig.for_risk_profile(prof)
        )
        ho_c, gd_c, _ = _apply_predict_and_restore(ad_q, d3, ho_q, gd_q)
        qf3_fitted[prof] = (ho_c, gd_c, pbytes, fit_s, rep3)
        print(f"[Fit QF-3L  /{prof:10s}] status={rep3['status']} passes={rep3.get('refinement_passes_used')} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={rep3.get('selected_trial')}", flush=True)

        dp3, pbytes, fit_s, repp3 = _fit_or_load_track_a(
            f"qfp3_{prof}", ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list), AutoCalibrateConfig.for_risk_profile(prof, max_pre_layers=3)
        )
        ho_c, gd_c, _ = _apply_predict_and_restore(ad_q, dp3, ho_q, gd_q)
        qfp3_fitted[prof] = (ho_c, gd_c, pbytes, fit_s, repp3)
        print(f"[Fit QF-Pre3/{prof:10s}] status={repp3['status']} passes={repp3.get('refinement_passes_used')} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={repp3.get('selected_trial')}", flush=True)

    # ---- Track A: 2. MSCN @ TPC-DS ----
    enc_m, ad_m = mc._load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_tp_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_tp_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_tp_stmts.items() if st.width >= 2}
    sup_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, sup_m)
    ho_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
    gd_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    sup_m_rows = mc._build_sup_rows("mscn", sup_tp_stmts, sup_tp_roots, sup_m, sup_m_bp, tpcds_stats)
    gd_m_list = [gd_m[k] for k in sorted(gd_m)]

    mscn_fitted = {}
    for prof in PROFILES:
        dm, pbytes, fit_s, repm = _fit_or_load_track_a(
            f"mscn_{prof}", ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list), AutoCalibrateConfig.for_risk_profile(prof)
        )
        ho_c, gd_c, _ = _apply_predict_and_restore(ad_m, dm, ho_m, gd_m)
        mscn_fitted[prof] = (ho_c, gd_c, pbytes, fit_s, repm)
        print(f"[Fit MSCN   /{prof:10s}] status={repm['status']} passes={repm.get('refinement_passes_used')} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={repm.get('selected_trial')}", flush=True)

    # ---- Track A: 3. ALECE-PyTorch @ TPC-DS ----
    feat_a, ad_a = mc._load_alece_context(tpcds_stats, sup_tp_stmts, gd_tp_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_tp_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_tp_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_tp_stmts.items() if st.width >= 2}
    sup_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, sup_a)
    ho_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
    gd_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    sup_a_rows = mc._build_sup_rows("alece", sup_tp_stmts, sup_tp_roots, sup_a, sup_a_bp, tpcds_stats)
    gd_a_list = [gd_a[k] for k in sorted(gd_a)]

    alece_fitted = {}
    for prof in PROFILES:
        da, pbytes, fit_s, repa = _fit_or_load_track_a(
            f"alece_{prof}", ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list), AutoCalibrateConfig.for_risk_profile(prof)
        )
        ho_c, gd_c, _ = _apply_predict_and_restore(ad_a, da, ho_a, gd_a)
        alece_fitted[prof] = (ho_c, gd_c, pbytes, fit_s, repa)
        print(f"[Fit ALECE  /{prof:10s}] status={repa['status']} passes={repa.get('refinement_passes_used')} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={repa.get('selected_trial')}", flush=True)

    # ---- Track A: 4. PRICE @ TPC-DS & 5. PRICE @ IMDB ----
    ad_p = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    sup_tp_p_rows = hh.build_support_rows(sup_tp_stmts, sup_tp_price, tpcds_stats)
    sup_im_p_rows = hh.build_support_rows(sup_im_stmts, sup_im_price, imdb_stats)
    gd_tpcds_multi = [gd_tp_price[k] for k in sorted(gd_tp_price)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_p_tp_all = gd_tpcds_multi + list(imdb_multi)
    gd_p_tp_w = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    gd_p_im_w = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]
    _, p_tp_base_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_tp_price)
    ho_im_p_bp, p_im_base_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_im_price)
    ho_im_p_base_full = {s: ho_im_p_bp.get(s, float(st.baseline)) for s, st in ho_im_stmts.items()}

    price_tp_fitted = {}
    for prof in PROFILES:
        dp, pbytes, fit_s, repp = _fit_or_load_track_a(
            f"price_tpcds_{prof}", ad_p, sup_tp_p_rows, gd_p_tp_all, gd_p_tp_w, AutoCalibrateConfig.for_risk_profile(prof)
        )
        price_tp_fitted[prof] = (dp, pbytes, fit_s, repp)
        print(f"[Fit PRICE-T/{prof:10s}] status={repp['status']} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={repp.get('selected_trial')}", flush=True)

    price_im_fitted = {}
    for prof in PROFILES:
        dp, pbytes, fit_s, repp = _fit_or_load_track_a(
            f"price_imdb_{prof}", ad_p, sup_im_p_rows, gd_p_tp_all, gd_p_im_w, AutoCalibrateConfig.for_risk_profile(prof)
        )
        price_im_fitted[prof] = (dp, pbytes, fit_s, repp)
        print(f"[Fit PRICE-I/{prof:10s}] status={repp['status']} fit={fit_s}s bytes={pbytes/1024:.1f}KB sel={repp.get('selected_trial')}", flush=True)

    # ---- Track B: 6. DistJoin v3 @ IMDB, 7. PG Native @ IMDB, 8. PG Native @ TPC-DS ----
    ad_dj = DistJoinAdapter.from_checkpoint(RUNTIME / "distjoin-imdb-r1/distjoin_imdb_v3.pt", device=device)
    specs = ad_dj.model.table_specs
    sup_dj_map = dj_mod._build_distjoin_map(sup_im_stmts, imdb_stats, specs)
    ho_dj_map = dj_mod._build_distjoin_map(ho_im_stmts, imdb_stats, specs)
    sup_dj_base = dj_mod._predict_distjoin_map(ad_dj, sup_dj_map)
    ho_dj_base = dj_mod._predict_distjoin_map(ad_dj, ho_dj_map)
    ho_dj_base_full = {s: ho_dj_base.get(s, float(st.pg)) for s, st in ho_im_stmts.items()}

    d1_imdb, gd_ev, gd_sids, gd_sources = load_imdb_golden_context()
    gd_dj_by_sid = {}
    for sid in gd_sids:
        if gd_ev[sid].width >= 2:
            q = parse_sql(gd_ev[sid].sql, d1_imdb.schema)
            if all(t in specs for t in q.tables):
                gd_dj_by_sid[sid] = dj_mod.encode_distjoin_query(q, specs, sql=gd_ev[sid].sql)
    gd_dj_pred_map = dj_mod._predict_distjoin_map(ad_dj, gd_dj_by_sid)
    gd_dj_base_by_sid = {sid: float(gd_ev[sid].pg_rows) for sid in gd_sids}
    gd_dj_base_by_sid.update(gd_dj_pred_map)

    sup_im_pmap = dj_mod._build_parent_map(sup_im_roots)
    sup_dj_sqls = sorted(sup_dj_base)
    gd_im_w2_sids = [sid for sid in gd_sids if gd_ev[sid].width >= 2]
    gd_im_qs = [parse_sql(gd_ev[sid].sql, d1_imdb.schema) for sid in gd_im_w2_sids]

    dj_tb_fitted = {}
    for prof in PROFILES:
        cfg_b = FactorizedSketchConfig.for_risk_profile(prof)
        t0 = perf_counter()
        sk = fit_factorized_soft_nullspace_sketch(
            [parse_sql(s, imdb_stats.schema) for s in sup_dj_sqls],
            [float(np.log(max(1.0, sup_dj_base[s]))) for s in sup_dj_sqls],
            [float(np.log(max(1.0, sup_im_stmts[s].truth))) for s in sup_dj_sqls],
            gd_im_qs,
            [float(np.log(max(1.0, gd_dj_base_by_sid[sid]))) for sid in gd_im_w2_sids],
            support_source_ids=[sup_im_pmap.get(s, s) for s in sup_dj_sqls],
            database="imdb",
            config=cfg_b,
        )
        fit_s = round(perf_counter() - t0, 3)
        pbytes = save_factorized_sketch(OUT_DIR / f"distjoin_imdb_tb_{prof}.json", sk)["bytes"]
        ho_c, ho_hits, _, ov_ms = ftb._apply_factorized_to_map(ho_im_stmts, ho_dj_base_full, sk, imdb_stats)
        gd_c_sid, gd_hits = ftb._apply_factorized_to_golden_sids(gd_ev, gd_sids, gd_dj_base_by_sid, sk, d1_imdb)
        dj_tb_fitted[prof] = (ho_c, gd_c_sid, pbytes, fit_s, ho_hits, gd_hits, ov_ms)
        print(f"[Fit DJ-TB  /{prof:10s}] fit={fit_s}s bytes={pbytes/1024:.1f}KB ho_hits={ho_hits} gd_hits={gd_hits}", flush=True)

    # PG Native @ IMDB Track B
    sup_im_w2 = sorted(s for s, st in sup_im_stmts.items() if st.width >= 2)
    ho_im_pg_base = {s: float(st.pg) for s, st in ho_im_stmts.items()}
    gd_im_pg_base_sid = {sid: float(gd_ev[sid].pg_rows) for sid in gd_sids}
    pg_im_tb_fitted = {}
    for prof in PROFILES:
        cfg_b = FactorizedSketchConfig.for_risk_profile(prof)
        t0 = perf_counter()
        sk = fit_factorized_soft_nullspace_sketch(
            [parse_sql(s, imdb_stats.schema) for s in sup_im_w2],
            [float(np.log(max(1.0, sup_im_stmts[s].pg))) for s in sup_im_w2],
            [float(np.log(max(1.0, sup_im_stmts[s].truth))) for s in sup_im_w2],
            gd_im_qs,
            [float(np.log(max(1.0, gd_im_pg_base_sid[sid]))) for sid in gd_im_w2_sids],
            support_source_ids=[sup_im_pmap.get(s, s) for s in sup_im_w2],
            database="imdb",
            config=cfg_b,
        )
        fit_s = round(perf_counter() - t0, 3)
        pbytes = save_factorized_sketch(OUT_DIR / f"pg_native_imdb_tb_{prof}.json", sk)["bytes"]
        ho_c, ho_hits, _, ov_ms = ftb._apply_factorized_to_map(ho_im_stmts, ho_im_pg_base, sk, imdb_stats)
        gd_c_sid, gd_hits = ftb._apply_factorized_to_golden_sids(gd_ev, gd_sids, gd_im_pg_base_sid, sk, d1_imdb)
        pg_im_tb_fitted[prof] = (ho_c, gd_c_sid, pbytes, fit_s, ho_hits, gd_hits, ov_ms)
        print(f"[Fit PG-IM  /{prof:10s}] fit={fit_s}s bytes={pbytes/1024:.1f}KB ho_hits={ho_hits} gd_hits={gd_hits}", flush=True)

    # PG Native @ TPC-DS Track B
    sup_tp_w2 = sorted(s for s, st in sup_tp_stmts.items() if st.width >= 2)
    ho_tp_w2 = sorted(s for s, st in ho_tp_stmts.items() if st.width >= 2)
    gd_tp_w2 = sorted(s for s, st in gd_tp_stmts.items() if st.width >= 2)
    sup_tp_pmap = dj_mod._build_parent_map(sup_tp_roots)
    pg_tp_ho_base = {s: float(st.pg) for s, st in ho_tp_stmts.items()}
    pg_tp_gd_base = {s: float(st.pg) for s, st in gd_tp_stmts.items()}
    pg_tp_tb_fitted = {}
    for prof in PROFILES:
        cfg_b = FactorizedSketchConfig.for_risk_profile(prof)
        t0 = perf_counter()
        sk = fit_factorized_soft_nullspace_sketch(
            [parse_sql(s, tpcds_stats.schema) for s in sup_tp_w2],
            [float(np.log(max(1.0, sup_tp_stmts[s].pg))) for s in sup_tp_w2],
            [float(np.log(max(1.0, sup_tp_stmts[s].truth))) for s in sup_tp_w2],
            [parse_sql(s, tpcds_stats.schema) for s in gd_tp_w2],
            [float(np.log(max(1.0, gd_tp_stmts[s].pg))) for s in gd_tp_w2],
            support_source_ids=[sup_tp_pmap.get(s, s) for s in sup_tp_w2],
            database="tpcds",
            config=cfg_b,
        )
        fit_s = round(perf_counter() - t0, 3)
        pbytes = save_factorized_sketch(OUT_DIR / f"pg_native_tpcds_tb_{prof}.json", sk)["bytes"]
        ho_c, ho_hits, _, ov_ms = ftb._apply_factorized_to_map(ho_tp_stmts, pg_tp_ho_base, sk, tpcds_stats)
        gd_c, gd_hits, _, _ = ftb._apply_factorized_to_map(gd_tp_stmts, pg_tp_gd_base, sk, tpcds_stats)
        pg_tp_tb_fitted[prof] = (ho_c, gd_c, pbytes, fit_s, ho_hits, gd_hits, ov_ms)
        print(f"[Fit PG-TP  /{prof:10s}] fit={fit_s}s bytes={pbytes/1024:.1f}KB ho_hits={ho_hits} gd_hits={gd_hits}", flush=True)

    # ======================== Phase 2: Live PG 13.1 V7 Evaluation ========================
    print("\n================ [Risk-Budget Eval] Phase 2: Live PG 13.1 V7 Verification ================", flush=True)
    track_a_results: dict[str, dict[str, dict]] = {
        "price_tpcds_fresh": {},
        "mscn_tpcds_fresh": {},
        "alece_tpcds_fresh": {},
        "queryformer_3layer_tpcds_fresh": {},
        "queryformer_pre3_tpcds_fresh": {},
        "price_imdb_fresh": {},
    }
    track_b_results: dict[str, dict[str, dict]] = {
        "distjoin_imdb_fresh": {},
        "pg_native_imdb_fresh": {},
        "pg_native_tpcds_fresh": {},
    }
    timing: dict[str, dict] = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(OUT_DIR / "pg_tpcds_rb.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(OUT_DIR / "pg_imdb_rb.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            # 1. PRICE @ TPC-DS (strict / balanced / aggressive)
            c_pt = _ReplayCache(pg_digest(tpcds_client.deployment))
            f5.eval_holdout_with_rows(tpcds_client, ho_tp_stmts, ho_tp_roots, ho_tp_price, "holdout_test", None, len(ho_tp_roots), c_pt, record_cache=True)
            f5.eval_holdout_with_rows(tpcds_client, gd_tp_stmts, gd_tp_roots, gd_tp_price, "golden", None, len(gd_tp_roots), c_pt, record_cache=True)
            for prof in PROFILES:
                dp, pbytes, fit_s, repp = price_tp_fitted[prof]
                for lname, dw in dp.items():
                    ad_p.apply_delta(lname, dw)
                try:
                    _, p_cand_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_tp_price)
                    hm, _, h_rows, h_items = f5.eval_holdout_with_rows(
                        tpcds_client, ho_tp_stmts, ho_tp_roots, ho_tp_price, "holdout_test", ad_p.predict_cardinalities, len(ho_tp_roots), c_pt, record_cache=False
                    )
                    gm, gq, _, _ = f5.eval_holdout_with_rows(
                        tpcds_client, gd_tp_stmts, gd_tp_roots, gd_tp_price, "golden", ad_p.predict_cardinalities, len(gd_tp_roots), c_pt, record_cache=False
                    )
                    im_g = imdb_evaluate(ad_p.predict_cardinalities, pool_root_q_errors=gq)
                finally:
                    ad_p.rollback()
                row = fm._summarize(
                    hm["root"], hm["subquery"], pbytes,
                    gm["root"]["plan_regressions"], 500, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(im_g["plan_regressions"]), "total": 200},
                    meta={
                        "fit_s": fit_s,
                        "status": repp["status"],
                        "refinement_passes_used": repp.get("refinement_passes_used", 1),
                        "selected_trial": repp.get("selected_trial"),
                        "added_inference_ms": 0.0,
                    },
                )
                track_a_results["price_tpcds_fresh"][prof] = _attach_gate_verdict(row, prof)
                fm._print_row("PRICE-TP", prof, row)
                print(f"    -> Step-5 Gate ({prof}): passed={row['step5_gate_passed']} reason={row['step5_gate_reason']}", flush=True)
                if prof in ("balanced", "aggressive") and dp and h_rows.get("root"):
                    print(f"[ABBA] Running 240/240 ABBA for PRICE-TPCDS/{prof}...", flush=True)
                    timing[f"price_tpcds_{prof}"] = f5.run_paired_wallclock_timing(
                        tpcds_client, h_items["root"], h_rows["root"],
                        audit_jsonl_path=OUT_DIR / f"abba_price_tpcds_{prof}.jsonl",
                        include_unchanged=True,
                        base_inference_ms=p_tp_base_ms,
                        cand_inference_ms=p_cand_ms,
                    )
                    print(f"[ABBA] PRICE-TPCDS/{prof} 3-col={json.dumps(timing[f'price_tpcds_{prof}']['three_column_breakdown'])}", flush=True)

            # 2. QueryFormer (3L & Pre3), MSCN, ALECE @ TPC-DS
            for bkey, ho_bp, gd_bp, fitted_dict in [
                ("queryformer_3layer_tpcds_fresh", ho_q_bp, gd_q_bp, qf3_fitted),
                ("queryformer_pre3_tpcds_fresh", ho_q_bp, gd_q_bp, qfp3_fitted),
                ("mscn_tpcds_fresh", ho_m_bp, gd_m_bp, mscn_fitted),
                ("alece_tpcds_fresh", ho_a_bp, gd_a_bp, alece_fitted),
            ]:
                ho_bf = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_tp_stmts.items()}
                gd_bf = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_tp_stmts.items()}
                c_loc = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_tp_stmts, ho_tp_roots, "holdout_test", ho_bf, None, len(ho_tp_roots), c_loc, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_tp_stmts, gd_tp_roots, "golden", gd_bf, None, len(gd_tp_roots), c_loc, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])
                for prof in PROFILES:
                    ho_cp, gd_cp, pbytes, fit_s, rep = fitted_dict[prof]
                    ho_cf = {s: ho_cp.get(s, float(st.pg)) for s, st in ho_tp_stmts.items()}
                    gd_cf = {s: gd_cp.get(s, float(st.pg)) for s, st in gd_tp_stmts.items()}
                    hm, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_tp_stmts, ho_tp_roots, "holdout_test", ho_bf, ho_cf, len(ho_tp_roots), c_loc, record_cache=False)
                    gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_tp_stmts, gd_tp_roots, "golden", gd_bf, gd_cf, len(gd_tp_roots), c_loc, record_cache=False)
                    r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                    row = fm._summarize(
                        hm["root"], hm["subquery"], pbytes,
                        gm["root"]["plan_regressions"], 500, r50,
                        meta={
                            "fit_s": fit_s,
                            "status": rep["status"],
                            "refinement_passes_used": rep.get("refinement_passes_used", 1),
                            "final_pass2_eta": rep.get("final_pass2_eta", 0.0),
                            "selected_trial": rep.get("selected_trial"),
                            "added_inference_ms": 0.0,
                        },
                    )
                    track_a_results[bkey][prof] = _attach_gate_verdict(row, prof)
                    fm._print_row(bkey[:14], prof, row)
                    print(f"    -> Step-5 Gate ({prof}): passed={row['step5_gate_passed']} reason={row['step5_gate_reason']}", flush=True)

            # 3. PRICE @ IMDB (strict / balanced / aggressive) + 30s ABBA on balanced/aggressive
            with closing(open_imdb_client_retry()) as _p:
                c_im_p = _ReplayCache(pg_digest(_p.deployment))
            crashes_p: set[str] = set()
            eval_imdb_resilient(ho_im_stmts, ho_im_roots, ho_im_p_base_full, None, len(ho_im_roots), c_im_p, record_cache=True, known_baseline_crash_uids=crashes_p)
            for prof in PROFILES:
                dp, pbytes, fit_s, repp = price_im_fitted[prof]
                for lname, dw in dp.items():
                    ad_p.apply_delta(lname, dw)
                try:
                    ho_cp, p_im_cand_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_im_price)
                    ho_cf = {s: ho_cp.get(s, float(st.baseline)) for s, st in ho_im_stmts.items()}
                    hm, h_rows, h_items = eval_imdb_resilient(
                        ho_im_stmts, ho_im_roots, ho_im_p_base_full, ho_cf, len(ho_im_roots), c_im_p, record_cache=False, known_baseline_crash_uids=crashes_p
                    )
                    gm, gq, _, _ = f5.eval_holdout_with_rows(
                        tpcds_client, gd_tp_stmts, gd_tp_roots, gd_tp_price, "golden", ad_p.predict_cardinalities, len(gd_tp_roots), c_pt, record_cache=False
                    )
                    im_g = imdb_evaluate(ad_p.predict_cardinalities, pool_root_q_errors=gq)
                finally:
                    ad_p.rollback()
                row = fm._summarize(
                    hm["root"], hm["subquery"], pbytes,
                    im_g["plan_regressions"], 200, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(gm["root"]["plan_regressions"]), "total": 500},
                    meta={
                        "fit_s": fit_s,
                        "status": repp["status"],
                        "refinement_passes_used": repp.get("refinement_passes_used", 1),
                        "selected_trial": repp.get("selected_trial"),
                        "added_inference_ms": 0.0,
                    },
                )
                track_a_results["price_imdb_fresh"][prof] = _attach_gate_verdict(row, prof)
                fm._print_row("PRICE-IM", prof, row)
                print(f"    -> Step-5 Gate ({prof}): passed={row['step5_gate_passed']} reason={row['step5_gate_reason']}", flush=True)
                if prof in ("balanced", "aggressive") and dp and h_rows.get("root"):
                    print(f"[ABBA] Running 30s changed-plan ABBA for PRICE-IMDB/{prof}...", flush=True)
                    with closing(open_imdb_client_retry()) as im_c:
                        timing[f"price_imdb_{prof}"] = f5.run_paired_wallclock_timing(
                            im_c, h_items["root"], h_rows["root"],
                            timeout_ms=30000,
                            audit_jsonl_path=OUT_DIR / f"abba_price_imdb_{prof}.jsonl",
                            include_unchanged=False,
                            base_inference_ms=p_im_base_ms,
                            cand_inference_ms=p_im_cand_ms,
                        )
                    print(f"[ABBA] PRICE-IMDB/{prof} 3-col={json.dumps(timing[f'price_imdb_{prof}']['three_column_breakdown'])}", flush=True)

            # 4. Track B: PG Native @ TPC-DS (strict / balanced / aggressive)
            c_pg_tp = _ReplayCache(pg_digest(tpcds_client.deployment))
            bbe._eval_pred_map_pg(tpcds_client, ho_tp_stmts, ho_tp_roots, "holdout_test", pg_tp_ho_base, None, len(ho_tp_roots), c_pg_tp, record_cache=True)
            gd0_pg, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_tp_stmts, gd_tp_roots, "golden", pg_tp_gd_base, None, len(gd_tp_roots), c_pg_tp, record_cache=True)
            base_pg_tp_p50 = float(gd0_pg["root"]["q_error"]["baseline"]["p50"])
            for prof in PROFILES:
                ho_c, gd_c, pbytes, fit_s, ho_hits, gd_hits, ov_ms = pg_tp_tb_fitted[prof]
                hm, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_tp_stmts, ho_tp_roots, "holdout_test", pg_tp_ho_base, ho_c, len(ho_tp_roots), c_pg_tp, record_cache=False)
                gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_tp_stmts, gd_tp_roots, "golden", pg_tp_gd_base, gd_c, len(gd_tp_roots), c_pg_tp, record_cache=False)
                r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_pg_tp_p50)
                row = fm._summarize(
                    hm["root"], hm["subquery"], pbytes,
                    gm["root"]["plan_regressions"], 500, r50,
                    meta={"fit_s": fit_s, "ho_hits": ho_hits, "gd_touched": gd_hits, "sketch_overhead_ms": round(ov_ms, 4)},
                )
                track_b_results["pg_native_tpcds_fresh"][prof] = _attach_gate_verdict(row, prof)
                fm._print_row("TB-PG-TP", prof, row)

        # 5. Track B: DistJoin v3 @ IMDB & PG Native @ IMDB
        for bkey, ho_b_map, gd_b_sid, fitted_tb in [
            ("distjoin_imdb_fresh", ho_dj_base_full, gd_dj_base_by_sid, dj_tb_fitted),
            ("pg_native_imdb_fresh", ho_im_pg_base, gd_im_pg_base_sid, pg_im_tb_fitted),
        ]:
            rebased = rebase_stmts(ho_im_stmts, ho_b_map)
            with closing(open_imdb_client_retry()) as _p:
                c_im_tb = _ReplayCache(pg_digest(_p.deployment))
            crashes_tb: set[str] = set()
            eval_imdb_resilient(rebased, ho_im_roots, ho_b_map, None, len(ho_im_roots), c_im_tb, record_cache=True, known_baseline_crash_uids=crashes_tb)
            for prof in PROFILES:
                ho_c, gd_c_sid, pbytes, fit_s, ho_hits, gd_hits, ov_ms = fitted_tb[prof]
                hm, _, _ = eval_imdb_resilient(rebased, ho_im_roots, ho_b_map, ho_c, len(ho_im_roots), c_im_tb, record_cache=False, known_baseline_crash_uids=crashes_tb)
                gd200 = eval_imdb_golden_200(gd_sources, gd_ev, gd_b_sid, gd_c_sid)
                row = fm._summarize(
                    hm["root"], hm["subquery"], pbytes,
                    int(gd200["plan_regressions"]), int(gd200["verified"]), float(gd200["q_error_p50_ratio"]),
                    meta={"fit_s": fit_s, "ho_hits": ho_hits, "gd_touched": gd_hits, "sketch_overhead_ms": round(ov_ms, 4)},
                )
                track_b_results[bkey][prof] = _attach_gate_verdict(row, prof)
                fm._print_row(f"TB-{bkey[:6]}", prof, row)
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA

    matched_rows = _build_matched_risk_comparison(track_a_results)

    # Save JSON report + CSV tables
    report = {
        "scope": "three_tier_unlabeled_risk_budget_wsp_card",
        "profiles": list(PROFILES),
        "checkpoint_sha256": WEIGHT_SHA,
        "track_a": track_a_results,
        "track_b": track_b_results,
        "timing": timing,
        "matched_risk_four_methods": matched_rows,
        "elapsed_s": round(perf_counter() - t_all, 2),
    }
    rep_path = OUT_DIR / "risk_budget_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    csv_rows = []
    for track_label, group in [("TrackA", track_a_results), ("TrackB", track_b_results)]:
        for bkey, pdict in group.items():
            for prof in PROFILES:
                r = pdict[prof]
                gs = r.get("golden_same_domain") or {}
                gc = r.get("golden_cross_domain") or {}
                csv_rows.append({
                    "track": track_label,
                    "benchmark": bkey,
                    "profile": prof,
                    "status": (r.get("meta") or {}).get("status", "ok"),
                    "passes": (r.get("meta") or {}).get("refinement_passes_used", 1),
                    "fit_s": (r.get("meta") or {}).get("fit_s"),
                    "patch_kb": round(r["patch_bytes"] / 1024.0, 1),
                    "sq_q99": round(r["sq_q99"], 2),
                    "rt_q99": round(r["rt_q99"], 2),
                    "pe99": round(r["pe99"], 3),
                    "imp": r["plan_improvements_5pct"],
                    "reg": r["plan_regressions_5pct"],
                    "cost_change_pct": round(r["total_cost_change_pct"], 2),
                    "gd_same": f"{gs.get('regressions', 0)}/{gs.get('total', 0)}",
                    "gd_cross": f"{gc.get('regressions', 0)}/{gc.get('total', 0)}" if gc else "-",
                    "r50": round(r["golden_q50_ratio"], 4),
                    "step5_gate_passed": r["step5_gate_passed"],
                })
    with (OUT_DIR / "risk_budget_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    with (OUT_DIR / "matched_risk_four_methods.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(matched_rows[0].keys()))
        w.writeheader()
        w.writerows(matched_rows)

    print(f"\n[DONE] Risk-Budget Eval finished in {report['elapsed_s']}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
