"""Matched-Safety Pareto Evaluation: DDUp, LIMAO, and AlphaEdit swept down to 0 Golden regressions.

Directly answers the key reviewer question: when DDUp (higher alpha_kd, lower lr), AlphaEdit
(tighter SVD threshold, stronger ridge mu_rel), and LIMAO (stronger replay_weight & base_gate_reg)
are tuned conservatively until they satisfy the exact same strict Golden release gate
(0 same-domain & cross-domain regressions AND r50 <= 1.01), how much long-tail gain remains
compared to WSP-Card Track A?

Evaluates 51 live PostgreSQL 13.1 V7 configurations across 3 benchmarks where default baselines
previously traded Golden safety for nominal cost reduction:
  - MSCN @ TPC-DS fresh (240 roots + 500 Golden)
  - ALECE-PyTorch @ TPC-DS fresh (240 roots + 500 Golden)
  - PRICE @ IMDB fresh (150 roots + 200 IMDB Golden + 500 TPC-DS Golden)
"""
from __future__ import annotations

from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_baselines as base_lib
from tools import wsp_eval_baselines as bbe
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
    eval_imdb_resilient,
    open_imdb_client_retry,
    start_imdb_pg,
    stop_imdb_pg,
)
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import factorize_lowrank_patch
from wsp_card.runs.gate3_judge import _ReplayCache

OUT_DIR = RUNTIME / "matched-safety-pareto-r1"
FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"
IMDB_DIR = RUNTIME / "imdb-longtail-r1"
S4_REPORT = RUNTIME / "universal-stage4-final-matrix-r1/stage4_final_matrix_report.json"

DDUP_SWEEP = [
    ("ddup_default", dict(alpha_kd=0.70, lr=2.0e-4, steps=120)),
    ("ddup_c1",      dict(alpha_kd=0.85, lr=1.0e-4, steps=100)),
    ("ddup_c2",      dict(alpha_kd=0.92, lr=5.0e-5, steps=80)),
    ("ddup_c3",      dict(alpha_kd=0.96, lr=2.5e-5, steps=60)),
    ("ddup_c4",      dict(alpha_kd=0.985, lr=1.2e-5, steps=50)),
    ("ddup_c5",      dict(alpha_kd=0.995, lr=5.0e-6, steps=40)),
]

ALPHAEDIT_SWEEP = [
    ("ae_default", dict(svd_threshold=1.0e-2, mu_rel=0.10)),
    ("ae_c1",      dict(svd_threshold=3.0e-3, mu_rel=0.50)),
    ("ae_c2",      dict(svd_threshold=1.0e-3, mu_rel=1.50)),
    ("ae_c3",      dict(svd_threshold=3.0e-4, mu_rel=5.00)),
    ("ae_c4",      dict(svd_threshold=1.0e-4, mu_rel=15.0)),
    ("ae_c5",      dict(svd_threshold=1.0e-5, mu_rel=50.0)),
]

LIMAO_SWEEP = [
    ("limao_default", dict(replay_weight=3.0,   base_gate_reg=0.15, lr=2.0e-3)),
    ("limao_c1",      dict(replay_weight=10.0,  base_gate_reg=0.50, lr=1.5e-3)),
    ("limao_c2",      dict(replay_weight=30.0,  base_gate_reg=1.00, lr=1.0e-3)),
    ("limao_c3",      dict(replay_weight=100.0, base_gate_reg=2.00, lr=5.0e-4)),
    ("limao_c4",      dict(replay_weight=300.0, base_gate_reg=4.00, lr=2.5e-4)),
]


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _is_strict_safe(row: dict) -> bool:
    gs = (row.get("golden_same_domain") or {}).get("regressions", 0)
    gc = (row.get("golden_cross_domain") or {}).get("regressions", 0)
    r50 = row.get("golden_q50_ratio")
    return (int(gs) + int(gc) == 0) and (r50 is not None and float(r50) <= 1.01)


def _fit_sweep_offline(adapter, sup_rows, gd_list, gd_w, ho_map, gd_map):
    """Fit all 17 sweep points offline and return predicted maps + metadata."""
    fitted: list[tuple[str, str, dict, dict, dict, int, dict]] = []
    # 1. DDUp
    for tag, kw in DDUP_SWEEP:
        sd, pbytes, meta = base_lib.fit_ddup_baseline(adapter, sup_rows, gd_list, gd_w, **kw)
        snap = base_lib.apply_full_state_delta(adapter.model, sd)
        try:
            ho_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
            gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map) if gd_map else ({}, 0.0)
        finally:
            base_lib._restore_state(adapter.model, snap)
        meta["added_inference_ms"] = 0.0
        fitted.append(("ddup", tag, kw, ho_cp, gd_cp, pbytes, meta))

    # 2. AlphaEdit
    for tag, kw in ALPHAEDIT_SWEEP:
        deltas, meta = base_lib.fit_alphaedit_style_baseline(adapter, sup_rows, gd_list, gd_w, **kw)
        pbytes = len(factorize_lowrank_patch(deltas)[1]) if deltas else 0
        for lname, dw in deltas.items():
            adapter.apply_delta(lname, dw)
        try:
            ho_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
            gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map) if gd_map else ({}, 0.0)
        finally:
            adapter.rollback()
        meta["added_inference_ms"] = 0.0
        fitted.append(("alphaedit", tag, kw, ho_cp, gd_cp, pbytes, meta))

    # 3. LIMAO
    _, base_inf_ms = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
    for tag, kw in LIMAO_SWEEP:
        wrapper, pbytes, meta = base_lib.fit_limao_modular_baseline(adapter, sup_rows, gd_list, gd_w, **kw)
        ho_cp, cand_inf_ms = fm._warmed_predict_callable(wrapper.predict_cardinalities, ho_map)
        gd_cp, _ = fm._warmed_predict_callable(wrapper.predict_cardinalities, gd_map) if gd_map else ({}, 0.0)
        meta["added_inference_ms"] = round(max(0.0, cand_inf_ms - base_inf_ms), 3)
        fitted.append(("limao", tag, kw, ho_cp, gd_cp, pbytes, meta))

    return fitted


def _best_strict_safe(entries: list[dict]) -> dict | None:
    safe = [e for e in entries if _is_strict_safe(e)]
    if not safe:
        return None
    # Best by most negative total_cost_change_pct, tie-break by net improvements
    return min(safe, key=lambda e: (e["total_cost_change_pct"], -(e["plan_improvements_5pct"] - e["plan_regressions_5pct"])))


def main() -> None:
    t_all = perf_counter()
    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    bbe._assert_all_pg_stopped()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")
    sup_stmts, sup_roots, _ = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_price_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    # ---- Offline fitting for MSCN & ALECE on TPC-DS ----
    print("\n================ [Matched-Safety Pareto] Fitting MSCN & ALECE Sweeps ================", flush=True)
    enc_m, ad_m = mc._load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, sup_m)
    ho_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
    gd_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    sup_m_rows = mc._build_sup_rows("mscn", sup_stmts, sup_roots, sup_m, sup_m_bp, stats)
    gd_m_list = [gd_m[k] for k in sorted(gd_m)]
    mscn_fitted = _fit_sweep_offline(ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list), ho_m, gd_m)
    print(f"[MSCN Sweep Fitted] {len(mscn_fitted)} configs ready", flush=True)

    feat_a, ad_a = mc._load_alece_context(stats, sup_stmts, gd_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, sup_a)
    ho_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
    gd_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    sup_a_rows = mc._build_sup_rows("alece", sup_stmts, sup_roots, sup_a, sup_a_bp, stats)
    gd_a_list = [gd_a[k] for k in sorted(gd_a)]
    alece_fitted = _fit_sweep_offline(ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list), ho_a, gd_a)
    print(f"[ALECE Sweep Fitted] {len(alece_fitted)} configs ready", flush=True)

    # ---- Prepare PRICE @ IMDB offline sweep objects (store patches/wrappers for exact IMDB+TPCDS Golden eval) ----
    print("\n================ [Matched-Safety Pareto] Fitting PRICE @ IMDB Sweeps ================", flush=True)
    ad_p = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    im_sup_stmts, _, im_sup_map = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    im_sup_rows = hh.build_support_rows(im_sup_stmts, im_sup_map, imdb_stats)
    im_ho_stmts, im_ho_roots, im_ho_map = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)
    gd_tpcds_multi = [gd_price_map[k] for k in sorted(gd_price_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2"
    )
    im_gd_all = gd_tpcds_multi + list(imdb_multi)
    im_gd_w = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]
    im_ho_bp, im_base_inf_ms = fm._warmed_predict_callable(ad_p.predict_cardinalities, im_ho_map)
    im_ho_base_full = {s: im_ho_bp.get(s, float(st.baseline)) for s, st in im_ho_stmts.items()}

    imdb_fitted: list[tuple[str, str, dict, object, dict, int, dict]] = []
    for tag, kw in DDUP_SWEEP:
        sd, pbytes, meta = base_lib.fit_ddup_baseline(ad_p, im_sup_rows, im_gd_all, im_gd_w, **kw)
        snap = base_lib.apply_full_state_delta(ad_p.model, sd)
        try:
            ho_cp, _ = fm._warmed_predict_callable(ad_p.predict_cardinalities, im_ho_map)
        finally:
            base_lib._restore_state(ad_p.model, snap)
        meta["added_inference_ms"] = 0.0
        imdb_fitted.append(("ddup", tag, kw, sd, ho_cp, pbytes, meta))
        print(f"  [PRICE/IMDB Fit] {tag}: fit={meta['fit_s']}s", flush=True)

    for tag, kw in ALPHAEDIT_SWEEP:
        deltas, meta = base_lib.fit_alphaedit_style_baseline(ad_p, im_sup_rows, im_gd_all, im_gd_w, **kw)
        pbytes = len(factorize_lowrank_patch(deltas)[1]) if deltas else 0
        for lname, dw in deltas.items():
            ad_p.apply_delta(lname, dw)
        try:
            ho_cp, _ = fm._warmed_predict_callable(ad_p.predict_cardinalities, im_ho_map)
        finally:
            ad_p.rollback()
        meta["added_inference_ms"] = 0.0
        imdb_fitted.append(("alphaedit", tag, kw, deltas, ho_cp, pbytes, meta))
        print(f"  [PRICE/IMDB Fit] {tag}: fit={meta['fit_s']}s", flush=True)

    for tag, kw in LIMAO_SWEEP:
        wrapper, pbytes, meta = base_lib.fit_limao_modular_baseline(ad_p, im_sup_rows, im_gd_all, im_gd_w, **kw)
        ho_cp, cand_inf_ms = fm._warmed_predict_callable(wrapper.predict_cardinalities, im_ho_map)
        meta["added_inference_ms"] = round(max(0.0, cand_inf_ms - im_base_inf_ms), 3)
        imdb_fitted.append(("limao", tag, kw, wrapper, ho_cp, pbytes, meta))
        print(f"  [PRICE/IMDB Fit] {tag}: fit={meta['fit_s']}s +inf={meta['added_inference_ms']}ms", flush=True)

    # ---- Live PostgreSQL 13.1 V7 Evaluation ----
    all_sweeps: dict[str, dict[str, list[dict]]] = {
        "mscn_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "alece_tpcds_fresh": {"ddup": [], "alphaedit": [], "limao": []},
        "price_imdb_fresh": {"ddup": [], "alphaedit": [], "limao": []},
    }
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(OUT_DIR / "pg_tpcds_ms.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(OUT_DIR / "pg_imdb_ms.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            # 1 & 2. MSCN & ALECE on TPC-DS
            for bkey, label, ho_bp, gd_bp, fitted_list in [
                ("mscn_tpcds_fresh", "MSCN/MS", ho_m_bp, gd_m_bp, mscn_fitted),
                ("alece_tpcds_fresh", "ALECE/MS", ho_a_bp, gd_a_bp, alece_fitted),
            ]:
                ho_bf = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                gd_bf = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                c_loc = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, None, len(ho_roots), c_loc, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, None, len(gd_roots), c_loc, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])
                for family, tag, kw, ho_cp, gd_cp, pbytes, meta in fitted_list:
                    ho_cf = {s: ho_cp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                    gd_cf = {s: gd_cp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                    hm, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, ho_cf, len(ho_roots), c_loc, record_cache=False)
                    gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, gd_cf, len(gd_roots), c_loc, record_cache=False)
                    r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                    row = fm._summarize(hm["root"], hm["subquery"], pbytes, gm["root"]["plan_regressions"], 500, r50, meta={**meta, "sweep_tag": tag, "sweep_params": kw})
                    row["strict_safe"] = _is_strict_safe(row)
                    all_sweeps[bkey][family].append(row)
                    fm._print_row(label, tag, row)

            # 3. PRICE @ IMDB (200 IMDB Golden + 500 TPC-DS Golden)
            with closing(open_imdb_client_retry()) as _p:
                cache_im = _ReplayCache(pg_digest(_p.deployment))
            cache_tp = _ReplayCache(pg_digest(tpcds_client.deployment))
            crashes: set[str] = set()
            eval_imdb_resilient(im_ho_stmts, im_ho_roots, im_ho_base_full, None, len(im_ho_roots), cache_im, record_cache=True, known_baseline_crash_uids=crashes)
            f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", None, len(gd_roots), cache_tp, record_cache=True)

            for family, tag, kw, obj, ho_cp, pbytes, meta in imdb_fitted:
                snap = None
                try:
                    if family == "ddup":
                        snap = base_lib.apply_full_state_delta(ad_p.model, obj)
                        pred_fn = ad_p.predict_cardinalities
                    elif family == "alphaedit":
                        for lname, dw in obj.items():
                            ad_p.apply_delta(lname, dw)
                        pred_fn = ad_p.predict_cardinalities
                    else:
                        pred_fn = obj.predict_cardinalities
                    hm, _, _ = eval_imdb_resilient(im_ho_stmts, im_ho_roots, im_ho_base_full, ho_cp, len(im_ho_roots), cache_im, record_cache=False, known_baseline_crash_uids=crashes)
                    gm, gq, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", pred_fn, len(gd_roots), cache_tp, record_cache=False)
                    im_g = imdb_evaluate(pred_fn, pool_root_q_errors=gq)
                finally:
                    if family == "ddup" and snap is not None:
                        base_lib._restore_state(ad_p.model, snap)
                    elif family == "alphaedit":
                        ad_p.rollback()
                row = fm._summarize(
                    hm["root"], hm["subquery"], pbytes,
                    im_g["plan_regressions"], 200, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(gm["root"]["plan_regressions"]), "total": 500},
                    meta={**meta, "sweep_tag": tag, "sweep_params": kw},
                )
                row["strict_safe"] = _is_strict_safe(row)
                all_sweeps["price_imdb_fresh"][family].append(row)
                fm._print_row("PRICE/IM-MS", tag, row)
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    # Load locked WSP-Card anchors for side-by-side matched-safety comparison
    s4 = json.loads(S4_REPORT.read_text())
    wsp_anchors = {
        "mscn_tpcds_fresh": s4["benchmarks"]["mscn_tpcds_fresh"]["arms"]["wsp_track_a"],
        "alece_tpcds_fresh": s4["benchmarks"]["alece_tpcds_fresh"]["arms"]["wsp_track_a"],
        "price_imdb_fresh": s4["benchmarks"]["price_imdb_fresh"]["arms"]["wsp_track_a"],
    }
    summary = {}
    csv_rows = []
    for bkey in ("mscn_tpcds_fresh", "alece_tpcds_fresh", "price_imdb_fresh"):
        summary[bkey] = {"wsp_card_track_a": wsp_anchors[bkey]}
        for family in ("ddup", "alphaedit", "limao"):
            entries = all_sweeps[bkey][family]
            best_safe = _best_strict_safe(entries)
            summary[bkey][f"{family}_best_strict_safe"] = best_safe
            for e in entries:
                gs = e["golden_same_domain"]
                gc = e.get("golden_cross_domain")
                csv_rows.append({
                    "benchmark": bkey,
                    "family": family,
                    "sweep_tag": e["meta"]["sweep_tag"],
                    "sweep_params": json.dumps(e["meta"]["sweep_params"], sort_keys=True),
                    "patch_kb": round(e["patch_bytes"] / 1024.0, 1),
                    "fit_s": e["meta"].get("fit_s"),
                    "added_inference_ms": e["meta"].get("added_inference_ms", 0.0),
                    "sq_q99": round(e["sq_q99"], 2),
                    "rt_q99": round(e["rt_q99"], 2),
                    "pe99": round(e["pe99"], 3),
                    "imp_5pct": e["plan_improvements_5pct"],
                    "reg_5pct": e["plan_regressions_5pct"],
                    "net_imp": e["plan_improvements_5pct"] - e["plan_regressions_5pct"],
                    "cost_change_pct": round(e["total_cost_change_pct"], 2),
                    "golden_same_reg": gs["regressions"],
                    "golden_cross_reg": gc["regressions"] if gc else 0,
                    "golden_total_reg": gs["regressions"] + (gc["regressions"] if gc else 0),
                    "golden_r50": e["golden_q50_ratio"],
                    "strict_safe": "PASS" if e["strict_safe"] else "FAIL",
                })

    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    rep = {
        "scope": "matched_safety_pareto_sweep_pg13_v7",
        "sweeps": all_sweeps,
        "matched_safety_summary": summary,
        "elapsed_s": round(perf_counter() - t_all, 2),
    }
    dest = OUT_DIR / "matched_safety_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    csv_path = OUT_DIR / "matched_safety_pareto.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\n[MATCHED-SAFETY DONE] Saved {dest} & {csv_path} in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
