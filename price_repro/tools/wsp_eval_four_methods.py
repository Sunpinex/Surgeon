"""Four-Way Head-to-Head Evaluation: DDUp (SIGMOD'23) vs LIMAO (VLDB'25) vs AlphaEdit (ICLR'25) vs WSP-Card.

Evaluates all four updating/editing paradigms identically on live PostgreSQL 13.1 V7 across
FIVE brand-new unexposed long-tail benchmarks:
  - TPC-DS fresh (240 roots + 500 TPC-DS Golden): ``PRICE``, ``MSCN``, ``ALECE-PyTorch``, ``QueryFormer``
  - IMDB fresh   (150 roots + 200 IMDB + 500 TPC-DS Golden): ``PRICE``

Runs ``DDUp`` and ``LIMAO`` fresh on the exact same frozen checkpoints, support splits, Golden
sets, and PG 13.1 V7 judge, records warmed inference latency overhead (explicitly measuring
LIMAO's runtime modular attention cost vs static +0.00ms weight merge), runs full 240/240
3-column ABBA wall-clock timing on ``PRICE @ TPC-DS`` and ``QueryFormer @ TPC-DS`` (and 30s
ABBA on ``PRICE @ IMDB``), and aggregates alongside locked ``AlphaEdit`` & ``WSP-Card`` receipts.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_baselines as base_lib
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_matrix_closure as mc
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools.wsp_pg_eval_common import (
    CKPT_PRICE,
    RUNTIME,
    WEIGHT_SHA,
    eval_imdb_resilient,
    open_imdb_client_retry,
    start_imdb_pg,
    stop_imdb_pg,
)
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.runs.gate3_judge import _ReplayCache

FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"
IMDB_DIR = RUNTIME / "imdb-longtail-r1"
S4_REPORT = RUNTIME / "universal-stage4-final-matrix-r1/stage4_final_matrix_report.json"
QF_REPORT = RUNTIME / "queryformer-tpcds-r1/queryformer_tpcds_report.json"
P1_REPORT = RUNTIME / "matrix-closure-r1/part1_auto_cal_report.json"
P2_REPORT = RUNTIME / "matrix-closure-r1/part2_baselines_abba_report.json"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _warmed_predict_callable(pred_fn, ex_map: dict, batch_size: int = 128) -> tuple[dict[str, float], float]:
    keys = sorted(ex_map)
    if not keys:
        return {}, 0.0
    _ = pred_fn([ex_map[k] for k in keys[: min(32, len(keys))]])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = perf_counter()
    out = {}
    with torch.no_grad():
        for s in range(0, len(keys), batch_size):
            b = keys[s : s + batch_size]
            vals = pred_fn([ex_map[k] for k in b])
            out.update(zip(b, map(float, vals), strict=True))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (perf_counter() - t0) * 1000.0


def _summarize(vr: dict, vs: dict, pbytes: int, gd_same: int | None, gd_tot: int | None, gd_r50: float | None, gd_cross=None, meta=None) -> dict:
    pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {}
    return {
        "patch_bytes": int(pbytes),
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
        "golden_same_domain": None if gd_same is None else {"regressions": int(gd_same), "total": int(gd_tot or 0)},
        "golden_cross_domain": gd_cross,
        "golden_q50_ratio": None if gd_r50 is None else round(float(gd_r50), 5),
        "meta": meta or {},
    }


def _print_row(tag: str, name: str, s: dict) -> None:
    gs = s["golden_same_domain"]
    gs_s = "N/A" if gs is None else f"{gs['regressions']}/{gs['total']}"
    gc = s.get("golden_cross_domain")
    gc_s = "" if gc is None else f" gdCross={gc['regressions']}/{gc['total']}"
    r50 = "" if s["golden_q50_ratio"] is None else f"(r50={s['golden_q50_ratio']:.4f})"
    inf_d = (s.get("meta") or {}).get("added_inference_ms", 0.0)
    print(
        f"[{tag:15s}] {name:16s} ({s['patch_bytes']/1024:7.1f}KB, +{inf_d:5.1f}ms) | "
        f"sqQ99={s['sq_q99']:7.1f} rtQ99={s['rt_q99']:7.1f} | "
        f"PE90={s['pe90']:.3f} PE95={s['pe95']:.3f} PE99={s['pe99']:.3f} | "
        f"Imp={s['plan_improvements_5pct']:3d} Reg={s['plan_regressions_5pct']:2d} "
        f"Cost={s['total_cost_change_pct']:+6.2f}% | gd={gs_s}{r50}{gc_s}",
        flush=True,
    )


def run_tpcds_four_methods(out_dir: Path, device: torch.device) -> dict:
    """Run DDUp & LIMAO across PRICE, MSCN, ALECE, QueryFormer on TPC-DS fresh (240) + 500 Golden."""
    print("\n================ [Four-Way / TPC-DS] DDUp & LIMAO vs AlphaEdit & WSP-Card ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, sup_price_map = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, ho_price_map = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_price_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    # Fit DDUp & LIMAO offline for all 4 architectures before opening PG
    fitted: dict[str, dict] = {}

    # 1. PRICE
    ad_p = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    sup_p_rows = hh.build_support_rows(sup_stmts, sup_price_map, stats)
    gd_tpcds_multi = [gd_price_map[k] for k in sorted(gd_price_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2")
    gd_p_all = gd_tpcds_multi + list(imdb_multi)
    gd_p_w = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]

    _, p_base_ms = _warmed_predict_callable(ad_p.predict_cardinalities, ho_price_map)
    p_ddup_sd, p_ddup_b, p_ddup_m = base_lib.fit_ddup_baseline(ad_p, sup_p_rows, gd_p_all, gd_p_w)
    p_limao_w, p_limao_b, p_limao_m = base_lib.fit_limao_modular_baseline(ad_p, sup_p_rows, gd_p_all, gd_p_w)
    print(f"[Fit PRICE] DDUp: ood={p_ddup_m['ood_detected']} ks={p_ddup_m['ks_stat']} bytes={p_ddup_b/1024:.1f}KB fit={p_ddup_m['fit_s']}s | LIMAO: layer={p_limao_m['feature_layer']} bytes={p_limao_b/1024:.1f}KB fit={p_limao_m['fit_s']}s", flush=True)

    # Measure warmed inference latencies for PRICE DDUp & LIMAO
    snap = base_lib.apply_full_state_delta(ad_p.model, p_ddup_sd)
    try:
        _, p_ddup_inf_ms = _warmed_predict_callable(ad_p.predict_cardinalities, ho_price_map)
    finally:
        base_lib._restore_state(ad_p.model, snap)
    _, p_limao_inf_ms = _warmed_predict_callable(p_limao_w.predict_cardinalities, ho_price_map)
    p_ddup_m["base_inference_ms"] = round(p_base_ms, 3)
    p_ddup_m["cand_inference_ms"] = round(p_ddup_inf_ms, 3)
    p_ddup_m["added_inference_ms"] = 0.0
    p_limao_m["base_inference_ms"] = round(p_base_ms, 3)
    p_limao_m["cand_inference_ms"] = round(p_limao_inf_ms, 3)
    p_limao_m["added_inference_ms"] = round(max(0.0, p_limao_inf_ms - p_base_ms), 3)

    # 2. MSCN
    enc_m, ad_m = mc._load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_m_bp, _ = _warmed_predict_callable(ad_m.predict_cardinalities, sup_m)
    ho_m_bp, m_base_ms = _warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
    gd_m_bp, _ = _warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    sup_m_rows = mc._build_sup_rows("mscn", sup_stmts, sup_roots, sup_m, sup_m_bp, stats)
    gd_m_list = [gd_m[k] for k in sorted(gd_m)]
    m_ddup_sd, m_ddup_b, m_ddup_m = base_lib.fit_ddup_baseline(ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list))
    m_limao_w, m_limao_b, m_limao_m = base_lib.fit_limao_modular_baseline(ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list))
    print(f"[Fit MSCN] DDUp: ood={m_ddup_m['ood_detected']} ks={m_ddup_m['ks_stat']} bytes={m_ddup_b/1024:.1f}KB fit={m_ddup_m['fit_s']}s | LIMAO: layer={m_limao_m['feature_layer']} bytes={m_limao_b/1024:.1f}KB fit={m_limao_m['fit_s']}s", flush=True)
    snap = base_lib.apply_full_state_delta(ad_m.model, m_ddup_sd)
    try:
        ho_m_ddup, m_ddup_ms = _warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
        gd_m_ddup, _ = _warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    finally:
        base_lib._restore_state(ad_m.model, snap)
    ho_m_limao, m_limao_ms = _warmed_predict_callable(m_limao_w.predict_cardinalities, ho_m)
    gd_m_limao, _ = _warmed_predict_callable(m_limao_w.predict_cardinalities, gd_m)
    m_ddup_m["added_inference_ms"] = 0.0
    m_limao_m["added_inference_ms"] = round(max(0.0, m_limao_ms - m_base_ms), 3)
    fitted["mscn_tpcds_fresh"] = {
        "ho_bp": ho_m_bp, "gd_bp": gd_m_bp, "base_ms": m_base_ms, "run_abba": False,
        "arms": [
            ("ddup", ho_m_ddup, gd_m_ddup, m_ddup_b, m_ddup_ms, m_ddup_m),
            ("limao", ho_m_limao, gd_m_limao, m_limao_b, m_limao_ms, m_limao_m),
        ],
    }

    # 3. ALECE-PyTorch
    feat_a, ad_a = mc._load_alece_context(stats, sup_stmts, gd_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_a_bp, _ = _warmed_predict_callable(ad_a.predict_cardinalities, sup_a)
    ho_a_bp, a_base_ms = _warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
    gd_a_bp, _ = _warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    sup_a_rows = mc._build_sup_rows("alece", sup_stmts, sup_roots, sup_a, sup_a_bp, stats)
    gd_a_list = [gd_a[k] for k in sorted(gd_a)]
    a_ddup_sd, a_ddup_b, a_ddup_m = base_lib.fit_ddup_baseline(ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list))
    a_limao_w, a_limao_b, a_limao_m = base_lib.fit_limao_modular_baseline(ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list))
    print(f"[Fit ALECE] DDUp: ood={a_ddup_m['ood_detected']} ks={a_ddup_m['ks_stat']} bytes={a_ddup_b/1024:.1f}KB fit={a_ddup_m['fit_s']}s | LIMAO: layer={a_limao_m['feature_layer']} bytes={a_limao_b/1024:.1f}KB fit={a_limao_m['fit_s']}s", flush=True)
    snap = base_lib.apply_full_state_delta(ad_a.model, a_ddup_sd)
    try:
        ho_a_ddup, a_ddup_ms = _warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
        gd_a_ddup, _ = _warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    finally:
        base_lib._restore_state(ad_a.model, snap)
    ho_a_limao, a_limao_ms = _warmed_predict_callable(a_limao_w.predict_cardinalities, ho_a)
    gd_a_limao, _ = _warmed_predict_callable(a_limao_w.predict_cardinalities, gd_a)
    a_ddup_m["added_inference_ms"] = 0.0
    a_limao_m["added_inference_ms"] = round(max(0.0, a_limao_ms - a_base_ms), 3)
    fitted["alece_tpcds_fresh"] = {
        "ho_bp": ho_a_bp, "gd_bp": gd_a_bp, "base_ms": a_base_ms, "run_abba": False,
        "arms": [
            ("ddup", ho_a_ddup, gd_a_ddup, a_ddup_b, a_ddup_ms, a_ddup_m),
            ("limao", ho_a_limao, gd_a_limao, a_limao_b, a_limao_ms, a_limao_m),
        ],
    }

    # 4. QueryFormer
    ad_q, sup_q, ho_q, gd_q = mc._load_queryformer_tpcds_context(stats, sup_stmts, ho_stmts, gd_stmts, device)
    sup_q_bp, _ = _warmed_predict_callable(ad_q.predict_cardinalities, sup_q)
    ho_q_bp, q_base_ms = _warmed_predict_callable(ad_q.predict_cardinalities, ho_q)
    gd_q_bp, _ = _warmed_predict_callable(ad_q.predict_cardinalities, gd_q)
    sup_q_rows = mc._build_sup_rows("queryformer", sup_stmts, sup_roots, sup_q, sup_q_bp, stats)
    gd_q_list = [gd_q[k] for k in sorted(gd_q)]
    q_ddup_sd, q_ddup_b, q_ddup_m = base_lib.fit_ddup_baseline(ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list))
    q_limao_w, q_limao_b, q_limao_m = base_lib.fit_limao_modular_baseline(ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list))
    print(f"[Fit QueryFormer] DDUp: ood={q_ddup_m['ood_detected']} ks={q_ddup_m['ks_stat']} bytes={q_ddup_b/1024:.1f}KB fit={q_ddup_m['fit_s']}s | LIMAO: layer={q_limao_m['feature_layer']} bytes={q_limao_b/1024:.1f}KB fit={q_limao_m['fit_s']}s", flush=True)
    snap = base_lib.apply_full_state_delta(ad_q.model, q_ddup_sd)
    try:
        ho_q_ddup, q_ddup_ms = _warmed_predict_callable(ad_q.predict_cardinalities, ho_q)
        gd_q_ddup, _ = _warmed_predict_callable(ad_q.predict_cardinalities, gd_q)
    finally:
        base_lib._restore_state(ad_q.model, snap)
    ho_q_limao, q_limao_ms = _warmed_predict_callable(q_limao_w.predict_cardinalities, ho_q)
    gd_q_limao, _ = _warmed_predict_callable(q_limao_w.predict_cardinalities, gd_q)
    q_ddup_m["added_inference_ms"] = 0.0
    q_limao_m["added_inference_ms"] = round(max(0.0, q_limao_ms - q_base_ms), 3)
    fitted["queryformer_tpcds_fresh"] = {
        "ho_bp": ho_q_bp, "gd_bp": gd_q_bp, "base_ms": q_base_ms, "run_abba": True,
        "arms": [
            ("ddup", ho_q_ddup, gd_q_ddup, q_ddup_b, q_ddup_ms, q_ddup_m),
            ("limao", ho_q_limao, gd_q_limao, q_limao_b, q_limao_ms, q_limao_m),
        ],
    }

    # Live PG 13.1 V7 Evaluation for all 4 architectures
    results: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_4m.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(out_dir / "pg_imdb_4m.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            # 1. PRICE @ TPC-DS fresh (with 500 TPC-DS + 200 IMDB Golden + 240/240 ABBA)
            c_p = _ReplayCache(pg_digest(tpcds_client.deployment))
            f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", None, len(ho_roots), c_p, record_cache=True)
            f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", None, len(gd_roots), c_p, record_cache=True)

            results["price_tpcds_fresh"] = {}
            timing["price_tpcds_fresh"] = {}
            for aname, is_ddup in [("ddup", True), ("limao", False)]:
                if is_ddup:
                    snap = base_lib.apply_full_state_delta(ad_p.model, p_ddup_sd)
                    pred_fn, pbytes, inf_c, ameta = ad_p.predict_cardinalities, p_ddup_b, p_ddup_inf_ms, p_ddup_m
                else:
                    snap = None
                    pred_fn, pbytes, inf_c, ameta = p_limao_w.predict_cardinalities, p_limao_b, p_limao_inf_ms, p_limao_m
                try:
                    hm, _, h_rows, h_items = f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", pred_fn, len(ho_roots), c_p, record_cache=False)
                    gm, gq, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", pred_fn, len(gd_roots), c_p, record_cache=False)
                    im_g = imdb_evaluate(pred_fn, pool_root_q_errors=gq)
                finally:
                    if snap is not None:
                        base_lib._restore_state(ad_p.model, snap)
                results["price_tpcds_fresh"][aname] = _summarize(
                    hm["root"], hm["subquery"], pbytes,
                    gm["root"]["plan_regressions"], 500, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(im_g["plan_regressions"]), "total": 200},
                    meta=ameta,
                )
                _print_row("PRICE/TPCDS-F", aname, results["price_tpcds_fresh"][aname])
                print(f"[ABBA 4M] Running full 240/240 3-col ABBA for PRICE/{aname}...", flush=True)
                timing["price_tpcds_fresh"][aname] = f5.run_paired_wallclock_timing(
                    tpcds_client, h_items["root"], h_rows["root"],
                    audit_jsonl_path=out_dir / f"abba_price_tpcds_{aname}.jsonl",
                    include_unchanged=True,
                    base_inference_ms=p_base_ms,
                    cand_inference_ms=inf_c,
                )
                print(f"[ABBA 4M] PRICE/{aname} 3-col={json.dumps(timing['price_tpcds_fresh'][aname]['three_column_breakdown'])}", flush=True)

            # 2-4. MSCN, ALECE, QueryFormer
            for bkey, spec in fitted.items():
                results[bkey] = {}
                timing[bkey] = {}
                ho_bf = {s: spec["ho_bp"].get(s, float(st.pg)) for s, st in ho_stmts.items()}
                gd_bf = {s: spec["gd_bp"].get(s, float(st.pg)) for s, st in gd_stmts.items()}
                c_loc = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, None, len(ho_roots), c_loc, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, None, len(gd_roots), c_loc, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])

                for aname, ho_cp, gd_cp, pbytes, inf_c, ameta in spec["arms"]:
                    ho_cf = {s: ho_cp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                    gd_cf = {s: gd_cp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                    hm, h_rows, h_items = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, ho_cf, len(ho_roots), c_loc, record_cache=False)
                    gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, gd_cf, len(gd_roots), c_loc, record_cache=False)
                    r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                    results[bkey][aname] = _summarize(
                        hm["root"], hm["subquery"], pbytes,
                        gm["root"]["plan_regressions"], 500, r50,
                        meta=ameta,
                    )
                    _print_row(bkey[:15], aname, results[bkey][aname])
                    if spec["run_abba"] and h_rows.get("root"):
                        print(f"[ABBA 4M] Running full 240/240 3-col ABBA for {bkey}/{aname}...", flush=True)
                        timing[bkey][aname] = f5.run_paired_wallclock_timing(
                            tpcds_client, h_items["root"], h_rows["root"],
                            audit_jsonl_path=out_dir / f"abba_{bkey}_{aname}.jsonl",
                            include_unchanged=True,
                            base_inference_ms=spec["base_ms"],
                            cand_inference_ms=inf_c,
                        )
                        print(f"[ABBA 4M] {bkey}/{aname} 3-col={json.dumps(timing[bkey][aname]['three_column_breakdown'])}", flush=True)
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"split": "tpcds_4arch", "results": results, "timing": timing, "elapsed_s": round(perf_counter() - t0, 2)}
    dest = out_dir / "four_methods_tpcds_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[4M TPC-DS DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def run_imdb_four_methods(out_dir: Path, device: torch.device) -> dict:
    """Run DDUp & LIMAO on PRICE @ IMDB fresh (150) + 200 IMDB + 500 TPC-DS Golden + 30s ABBA."""
    print("\n================ [Four-Way / IMDB] DDUp & LIMAO vs AlphaEdit & WSP-Card on PRICE @ IMDB ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    tpcds_stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")

    sup_stmts, _, sup_map = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, imdb_stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", tpcds_stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2")
    gd_all = gd_tpcds_multi + list(imdb_multi)
    gd_w = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]

    ho_base_pred, base_inf_ms = _warmed_predict_callable(adapter.predict_cardinalities, ho_map)
    ho_base_full = {s: ho_base_pred.get(s, float(st.baseline)) for s, st in ho_stmts.items()}

    ddup_sd, ddup_b, ddup_m = base_lib.fit_ddup_baseline(adapter, sup_rows, gd_all, gd_w)
    limao_w, limao_b, limao_m = base_lib.fit_limao_modular_baseline(adapter, sup_rows, gd_all, gd_w)
    print(f"[Fit PRICE/IMDB] DDUp: ood={ddup_m['ood_detected']} ks={ddup_m['ks_stat']} bytes={ddup_b/1024:.1f}KB fit={ddup_m['fit_s']}s | LIMAO: layer={limao_m['feature_layer']} bytes={limao_b/1024:.1f}KB fit={limao_m['fit_s']}s", flush=True)

    snap = base_lib.apply_full_state_delta(adapter.model, ddup_sd)
    try:
        ho_ddup_pred, ddup_inf_ms = _warmed_predict_callable(adapter.predict_cardinalities, ho_map)
    finally:
        base_lib._restore_state(adapter.model, snap)
    ho_limao_pred, limao_inf_ms = _warmed_predict_callable(limao_w.predict_cardinalities, ho_map)
    ddup_m["added_inference_ms"] = 0.0
    limao_m["added_inference_ms"] = round(max(0.0, limao_inf_ms - base_inf_ms), 3)

    results = {}
    timing = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_4m_im.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(out_dir / "pg_imdb_4m_im.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            with closing(open_imdb_client_retry()) as _p:
                cache_im = _ReplayCache(pg_digest(_p.deployment))
            cache_tp = _ReplayCache(pg_digest(tpcds_client.deployment))
            crashes: set[str] = set()
            eval_imdb_resilient(ho_stmts, ho_roots, ho_base_full, None, len(ho_roots), cache_im, record_cache=True, known_baseline_crash_uids=crashes)
            f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", None, len(gd_roots), cache_tp, record_cache=True)

            for aname, is_ddup, ho_pm, pbytes, inf_c, ameta in [
                ("ddup", True, ho_ddup_pred, ddup_b, ddup_inf_ms, ddup_m),
                ("limao", False, ho_limao_pred, limao_b, limao_inf_ms, limao_m),
            ]:
                snap = base_lib.apply_full_state_delta(adapter.model, ddup_sd) if is_ddup else None
                pred_fn = adapter.predict_cardinalities if is_ddup else limao_w.predict_cardinalities
                try:
                    hm, h_rows, h_items = eval_imdb_resilient(ho_stmts, ho_roots, ho_base_full, ho_pm, len(ho_roots), cache_im, record_cache=False, known_baseline_crash_uids=crashes)
                    gm, gq, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_map, "golden", pred_fn, len(gd_roots), cache_tp, record_cache=False)
                    im_g = imdb_evaluate(pred_fn, pool_root_q_errors=gq)
                finally:
                    if snap is not None:
                        base_lib._restore_state(adapter.model, snap)
                results[aname] = _summarize(
                    hm["root"], hm["subquery"], pbytes,
                    im_g["plan_regressions"], 200, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(gm["root"]["plan_regressions"]), "total": 500},
                    meta=ameta,
                )
                _print_row("PRICE/IMDB-F", aname, results[aname])
                if h_rows.get("root"):
                    print(f"[ABBA 4M/IMDB] Running 30s-timeout ABBA for PRICE/IMDB/{aname}...", flush=True)
                    with closing(open_imdb_client_retry()) as abba_client:
                        timing[aname] = f5.run_paired_wallclock_timing(
                            abba_client, h_items["root"], h_rows["root"],
                            timeout_ms=30000,
                            audit_jsonl_path=out_dir / f"abba_price_imdb_{aname}.jsonl",
                            include_unchanged=False,
                            base_inference_ms=base_inf_ms,
                            cand_inference_ms=inf_c,
                        )
                    print(f"[ABBA 4M/IMDB] {aname} 3-col={json.dumps(timing[aname]['three_column_breakdown'])}", flush=True)
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"split": "imdb_price", "results": results, "timing": timing, "elapsed_s": round(perf_counter() - t0, 2)}
    dest = out_dir / "four_methods_imdb_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[4M IMDB DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("tpcds", "imdb", "all"), default="all")
    p.add_argument("--out", type=Path, default=RUNTIME / "four-methods-comparison-r1")
    args = p.parse_args()

    sha_before = _file_sha256(CKPT_PRICE)
    assert sha_before == WEIGHT_SHA
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.split in ("tpcds", "all"):
        run_tpcds_four_methods(args.out, device)
    if args.split in ("imdb", "all"):
        run_imdb_four_methods(args.out, device)

    sha_after = _file_sha256(CKPT_PRICE)
    assert sha_after == WEIGHT_SHA
    bbe._assert_all_pg_stopped()


if __name__ == "__main__":
    main()
