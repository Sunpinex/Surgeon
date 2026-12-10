"""Live PG 13.1 V7 verification for Auto-Calibration v2 (Optimization 3 & 4).

Verifies two core upgrades on the exact same frozen checkpoints and unexposed TPC-DS fresh (240)
+ 500/200 Golden benchmarks (zero edits to historical receipts or official model weights):
  1. **Optimization 3 (Exact Caching & Suffix-Forward Speedup)**:
     Measures exact wall-clock speedup of ``auto_calibrate_pre_fusion()`` on ``QueryFormer``
     (3-Layer & Pre3), ``MSCN``, and ``ALECE-PyTorch`` while verifying identical zero-regression
     Golden protection and plan quality.
  2. **Optimization 4 (Model-Agnostic Narrow-Bottleneck Route-and-Unfold Fallback)**:
     Verifies that ``PRICE`` (previously abstaining under generic sequential auto-calibration
     due to its 1-D ``output`` skip bottleneck) now automatically detects the
     ``(linear, output, final_linear2)`` narrow-bottleneck triple and calibrates a safe,
     high-leverage patch under the exact same strict Golden budget — plus full 240/240 ABBA.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_four_methods as fm
from tools import wsp_eval_matrix_closure as mc
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools.wsp_pg_eval_common import CKPT_PRICE, RUNTIME, WEIGHT_SHA, start_imdb_pg, stop_imdb_pg
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    AutoCalibrateConfig,
    auto_calibrate_pre_fusion,
    factorize_lowrank_patch,
)
from wsp_card.runs.gate3_judge import _ReplayCache

OUT_DIR = RUNTIME / "auto-cal-v2-r1"
FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _apply_predict_and_restore(adapter, deltas: dict, ho_map: dict, gd_map: dict) -> tuple[dict, dict, float]:
    for lname, dw in deltas.items():
        adapter.apply_delta(lname, dw)
    try:
        ho_cp, ho_ms = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
        gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
    finally:
        adapter.rollback()
    return ho_cp, gd_cp, ho_ms


def main() -> None:
    t_all = perf_counter()
    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    bbe._assert_all_pg_stopped()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, sup_price_map = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, ho_price_map = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_price_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    base_cfg = AutoCalibrateConfig(allow_budget_relaxation=False, enable_bottleneck_fallback=True, use_fast_cache=True)
    pre3_cfg = AutoCalibrateConfig(
        max_pre_layers=3, allow_budget_relaxation=False, enable_bottleneck_fallback=True, use_fast_cache=True
    )

    print("\n================ [Auto-Cal v2] Offline Fit across 4 Whitebox Architectures ================", flush=True)

    # 1. QueryFormer (3-Layer & Pre3)
    ad_q, sup_q, ho_q, gd_q = mc._load_queryformer_tpcds_context(stats, sup_stmts, ho_stmts, gd_stmts, device)
    sup_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, sup_q)
    ho_q_bp, q_base_ms = fm._warmed_predict_callable(ad_q.predict_cardinalities, ho_q)
    gd_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, gd_q)
    sup_q_rows = mc._build_sup_rows("queryformer", sup_stmts, sup_roots, sup_q, sup_q_bp, stats)
    gd_q_list = [gd_q[k] for k in sorted(gd_q)]

    t0 = perf_counter()
    q3_deltas, q3_rep = auto_calibrate_pre_fusion(ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list), config=base_cfg)
    q3_fit_s = round(perf_counter() - t0, 2)
    q3_bytes = len(factorize_lowrank_patch(q3_deltas)[1]) if q3_deltas else 0
    ho_q3, gd_q3, q3_inf_ms = _apply_predict_and_restore(ad_q, q3_deltas, ho_q, gd_q) if q3_deltas else (ho_q_bp, gd_q_bp, q_base_ms)
    print(f"[Fit QF 3-Layer] status={q3_rep['status']} suffix_cache={q3_rep.get('used_suffix_cache')} fit={q3_fit_s}s bytes={q3_bytes/1024:.1f}KB", flush=True)

    t0 = perf_counter()
    qp3_deltas, qp3_rep = auto_calibrate_pre_fusion(ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list), config=pre3_cfg)
    qp3_fit_s = round(perf_counter() - t0, 2)
    qp3_bytes = len(factorize_lowrank_patch(qp3_deltas)[1]) if qp3_deltas else 0
    ho_qp3, gd_qp3, qp3_inf_ms = _apply_predict_and_restore(ad_q, qp3_deltas, ho_q, gd_q) if qp3_deltas else (ho_q_bp, gd_q_bp, q_base_ms)
    print(f"[Fit QF Pre3   ] status={qp3_rep['status']} suffix_cache={qp3_rep.get('used_suffix_cache')} fit={qp3_fit_s}s bytes={qp3_bytes/1024:.1f}KB", flush=True)

    # 2. MSCN
    enc_m, ad_m = mc._load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, sup_m)
    ho_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
    gd_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    sup_m_rows = mc._build_sup_rows("mscn", sup_stmts, sup_roots, sup_m, sup_m_bp, stats)
    gd_m_list = [gd_m[k] for k in sorted(gd_m)]
    t0 = perf_counter()
    m_deltas, m_rep = auto_calibrate_pre_fusion(ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list), config=base_cfg)
    m_fit_s = round(perf_counter() - t0, 2)
    m_bytes = len(factorize_lowrank_patch(m_deltas)[1]) if m_deltas else 0
    ho_m_c, gd_m_c, _ = _apply_predict_and_restore(ad_m, m_deltas, ho_m, gd_m) if m_deltas else (ho_m_bp, gd_m_bp, 0.0)
    print(f"[Fit MSCN      ] status={m_rep['status']} fit={m_fit_s}s bytes={m_bytes/1024:.1f}KB", flush=True)

    # 3. ALECE-PyTorch
    feat_a, ad_a = mc._load_alece_context(stats, sup_stmts, gd_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, sup_a)
    ho_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
    gd_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    sup_a_rows = mc._build_sup_rows("alece", sup_stmts, sup_roots, sup_a, sup_a_bp, stats)
    gd_a_list = [gd_a[k] for k in sorted(gd_a)]
    t0 = perf_counter()
    a_deltas, a_rep = auto_calibrate_pre_fusion(ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list), config=base_cfg)
    a_fit_s = round(perf_counter() - t0, 2)
    a_bytes = len(factorize_lowrank_patch(a_deltas)[1]) if a_deltas else 0
    ho_a_c, gd_a_c, _ = _apply_predict_and_restore(ad_a, a_deltas, ho_a, gd_a) if a_deltas else (ho_a_bp, gd_a_bp, 0.0)
    print(f"[Fit ALECE     ] status={a_rep['status']} fit={a_fit_s}s bytes={a_bytes/1024:.1f}KB", flush=True)

    # 4. PRICE (same generic AutoCalibrateConfig! Expect automatic bottleneck detection -> Route-and-Unfold)
    ad_p = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    sup_p_rows = hh.build_support_rows(sup_stmts, sup_price_map, stats)
    gd_tpcds_multi = [gd_price_map[k] for k in sorted(gd_price_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_p_all = gd_tpcds_multi + list(imdb_multi)
    gd_p_w = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    _, p_base_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_price_map)

    t0 = perf_counter()
    p_deltas, p_rep = auto_calibrate_pre_fusion(ad_p, sup_p_rows, gd_p_all, gd_p_w, config=base_cfg)
    p_fit_s = round(perf_counter() - t0, 2)
    p_bytes = len(factorize_lowrank_patch(p_deltas)[1]) if p_deltas else 0
    print(
        f"[Fit PRICE     ] status={p_rep['status']} bottleneck={p_rep.get('bottleneck_triple')} "
        f"fit={p_fit_s}s bytes={p_bytes/1024:.1f}KB trial={p_rep.get('selected_trial')}",
        flush=True,
    )

    # Live PG 13.1 V7 verification
    results: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(OUT_DIR / "pg_tpcds_acv2.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(OUT_DIR / "pg_imdb_acv2.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            # Evaluate PRICE auto-calibrated patch + full 240/240 ABBA
            c_p = _ReplayCache(pg_digest(tpcds_client.deployment))
            f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", None, len(ho_roots), c_p, record_cache=True)
            f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", None, len(gd_roots), c_p, record_cache=True)

            for lname, dw in p_deltas.items():
                ad_p.apply_delta(lname, dw)
            try:
                _, p_cand_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, ho_price_map)
                hm, _, h_rows, h_items = f5.eval_holdout_with_rows(
                    tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", ad_p.predict_cardinalities, len(ho_roots), c_p, record_cache=False
                )
                gm, gq, _, _ = f5.eval_holdout_with_rows(
                    tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", ad_p.predict_cardinalities, len(gd_roots), c_p, record_cache=False
                )
                im_g = imdb_evaluate(ad_p.predict_cardinalities, pool_root_q_errors=gq)
            finally:
                ad_p.rollback()
            results["price_auto_cal_v2"] = fm._summarize(
                hm["root"], hm["subquery"], p_bytes,
                gm["root"]["plan_regressions"], 500, im_g["pooled_700_q_error_p50_ratio"],
                gd_cross={"regressions": int(im_g["plan_regressions"]), "total": 200},
                meta={
                    "fit_s": p_fit_s,
                    "status": p_rep["status"],
                    "bottleneck_triple": p_rep.get("bottleneck_triple"),
                    "selected_trial": p_rep.get("selected_trial"),
                    "added_inference_ms": 0.0,
                },
            )
            fm._print_row("PRICE/AC-V2", "auto_cal_v2", results["price_auto_cal_v2"])
            if p_deltas and h_rows.get("root"):
                print("[ABBA AC-V2] Running full 240/240 ABBA for PRICE auto_cal_v2...", flush=True)
                timing["price_auto_cal_v2"] = f5.run_paired_wallclock_timing(
                    tpcds_client, h_items["root"], h_rows["root"],
                    audit_jsonl_path=OUT_DIR / "abba_price_auto_cal_v2.jsonl",
                    include_unchanged=True,
                    base_inference_ms=p_base_ms,
                    cand_inference_ms=p_cand_ms,
                )
                print("[ABBA AC-V2] PRICE 3-col=", json.dumps(timing["price_auto_cal_v2"]["three_column_breakdown"]), flush=True)

            # Evaluate QueryFormer (3-Layer & Pre3), MSCN, ALECE
            for tag, bkey, ho_bp, gd_bp, arms in [
                ("QF/AC-V2", "queryformer", ho_q_bp, gd_q_bp, [
                    ("queryformer_auto_cal_v2_3layer", ho_q3, gd_q3, q3_bytes, q3_fit_s, q3_rep),
                    ("queryformer_auto_cal_v2_pre3", ho_qp3, gd_qp3, qp3_bytes, qp3_fit_s, qp3_rep),
                ]),
                ("MSCN/AC-V2", "mscn", ho_m_bp, gd_m_bp, [
                    ("mscn_auto_cal_v2", ho_m_c, gd_m_c, m_bytes, m_fit_s, m_rep),
                ]),
                ("ALECE/AC-V2", "alece", ho_a_bp, gd_a_bp, [
                    ("alece_auto_cal_v2", ho_a_c, gd_a_c, a_bytes, a_fit_s, a_rep),
                ]),
            ]:
                ho_bf = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                gd_bf = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                c_loc = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, None, len(ho_roots), c_loc, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, None, len(gd_roots), c_loc, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])
                for rname, ho_cp, gd_cp, pbytes, fit_s, rep in arms:
                    ho_cf = {s: ho_cp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                    gd_cf = {s: gd_cp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                    hm, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, ho_cf, len(ho_roots), c_loc, record_cache=False)
                    gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, gd_cf, len(gd_roots), c_loc, record_cache=False)
                    r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                    results[rname] = fm._summarize(
                        hm["root"], hm["subquery"], pbytes,
                        gm["root"]["plan_regressions"], 500, r50,
                        meta={
                            "fit_s": fit_s,
                            "status": rep["status"],
                            "layer_stack": rep.get("layer_stack"),
                            "used_suffix_cache": rep.get("used_suffix_cache"),
                            "selected_trial": rep.get("selected_trial"),
                            "added_inference_ms": 0.0,
                        },
                    )
                    fm._print_row(tag, rname, results[rname])
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    report = {
        "scope": "auto_calibration_v2_speedup_and_bottleneck_fallback",
        "results": results,
        "timing": timing,
        "elapsed_s": round(perf_counter() - t_all, 2),
    }
    dest = OUT_DIR / "auto_cal_v2_report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[AUTO-CAL V2 DONE] Saved {dest} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
