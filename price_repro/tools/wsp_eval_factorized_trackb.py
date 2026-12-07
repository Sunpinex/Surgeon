"""Universal Model-Agnostic Factorized Soft-Nullspace Track-B Evaluation on Live IMDB PG 13.1 V7.

Demonstrates true architecture-agnostic universality under ONE locked zero-gradient config
across three distinct cardinality estimation paradigms on sparse multi-table IMDB joins:
  1. ``DistJoin v3`` (Tier-3 neural data-driven ANPM + HyperNetwork blackbox)
  2. ``PostgreSQL 13.1 Native`` (Tier-3 classical histogram estimator — zero neural weights)
  3. ``PRICE`` (Tier-1 query-driven Transformer — direct Track-A vs Factorized-Track-B contrast)

Strict anti-leakage protocol:
  - ``--dev-select`` evaluates candidates strictly on ``support -> val_judge`` + 200 IMDB Golden
    (NEVER touches ``holdout_test`` or ``imdb_fresh``).
  - ``--final-eval`` runs ONE locked configuration on ``imdb-longtail-r1/holdout_test`` and
    brand-new ``imdb_fresh`` with live PG 13.1 V7 + 30s 3-column ABBA JSONL timing.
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

from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_distjoin_imdb as dj_mod
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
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
from wsp_card.core.blindspot_sketch import (
    BlindspotSketchPatch,
    apply_blindspot_sketch_cards,
)
from wsp_card.core.factorized_sketch import (
    FactorizedSketchConfig,
    apply_factorized_sketch_cards,
    fit_factorized_soft_nullspace_sketch,
    save_factorized_sketch,
)
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.runs.gate3_judge import _ReplayCache

IMDB_DIR = RUNTIME / "imdb-longtail-r1"
FRESH_IMDB_DB = RUNTIME / "universal-stage4-fresh-holdout-r1/imdb_fresh/evidence.sqlite"


def _apply_factorized_to_map(
    stmts,
    base_map: dict[str, float],
    sketch,
    stats: DatabaseStats,
) -> tuple[dict[str, float], int, int, float]:
    sqls = sorted(s for s in base_map if stmts[s].width >= 2)
    qs = [parse_sql(s, stats.schema) for s in sqls]
    b_arr = np.array([base_map[s] for s in sqls], dtype=np.float64)
    ub_arr = np.array([float(stmts[s].upper) for s in sqls], dtype=np.float64)
    t0 = perf_counter()
    adj, hits = apply_factorized_sketch_cards(b_arr, qs, sketch, upper_bounds=ub_arr)
    ov_ms = (perf_counter() - t0) * 1000.0
    out = dict(base_map)
    for s, v in zip(sqls, adj.tolist(), strict=True):
        out[s] = float(v)
    return out, int(hits), len(sqls), float(ov_ms)


def _apply_factorized_to_golden_sids(
    gd_ev,
    gd_sids: list[str],
    gd_base_by_sid: dict[str, float],
    sketch,
    d1_imdb: DatabaseStats,
) -> tuple[dict[str, float], int]:
    w2_sids = [sid for sid in gd_sids if gd_ev[sid].width >= 2 and sid in gd_base_by_sid]
    qs = [parse_sql(gd_ev[sid].sql, d1_imdb.schema) for sid in w2_sids]
    b_arr = np.array([gd_base_by_sid[sid] for sid in w2_sids], dtype=np.float64)
    adj, hits = apply_factorized_sketch_cards(b_arr, qs, sketch)
    out = dict(gd_base_by_sid)
    for sid, v in zip(w2_sids, adj.tolist(), strict=True):
        out[sid] = float(v)
    return out, int(hits)


def _summarize(vr: dict, vs: dict, pbytes: int, gd200: dict | None, meta: dict) -> dict:
    pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {}
    return {
        "patch_bytes": int(pbytes),
        "coverage": vr.get("native_coverage"),
        "sq_q50": float(vs["q_error"]["candidate"]["p50"]),
        "sq_q95": float(vs["q_error"]["candidate"]["p95"]),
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
        "golden_200": gd200,
        "meta": meta,
    }


def _print_line(tag: str, name: str, s: dict) -> None:
    cov = s.get("coverage") or {}
    gd = s.get("golden_200")
    gd_s = "N/A" if gd is None else f"{gd['plan_regressions']}/{gd['verified']}(r50={gd['q_error_p50_ratio']:.4f})"
    print(
        f"[{tag:16s}] {name:24s} ({s['patch_bytes']/1024:5.1f}KB) | cov={cov.get('verified',0):3d}/{cov.get('expected',0):3d} | "
        f"sqQ99={s['sq_q99']:7.1f} rtQ50={s['rt_q50']:4.2f} rtQ99={s['rt_q99']:7.1f} | "
        f"PE90={s['pe90']:.3f} PE95={s['pe95']:.3f} PE99={s['pe99']:.3f} | "
        f"Imp={s['plan_improvements_5pct']:2d} Reg={s['plan_regressions_5pct']:2d} Cost={s['total_cost_change_pct']:+6.2f}% | gd={gd_s}",
        flush=True,
    )


def run_dev_select(out_dir: Path, device: torch.device) -> dict:
    """Strictly select ONE universal FactorizedSketchConfig on DistJoin support -> val_judge + 200 IMDB Golden."""
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)
    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")
    adapter = DistJoinAdapter.from_checkpoint(RUNTIME / "distjoin-imdb-r1/distjoin_imdb_v3.pt", device=device)
    specs = adapter.model.table_specs

    sup_stmts, sup_roots, _ = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    val_stmts, val_roots, _ = hh.load_role_db(IMDB_DIR / "val_judge/evidence.sqlite", imdb_stats)
    sup_dj = dj_mod._build_distjoin_map(sup_stmts, imdb_stats, specs)
    val_dj = dj_mod._build_distjoin_map(val_stmts, imdb_stats, specs)
    sup_base = dj_mod._predict_distjoin_map(adapter, sup_dj)
    val_base = dj_mod._predict_distjoin_map(adapter, val_dj)
    sup_pmap = dj_mod._build_parent_map(sup_roots)

    d1_imdb, gd_ev, gd_sids, gd_sources = load_imdb_golden_context()
    gd_dj_by_sid = {}
    for sid in gd_sids:
        if gd_ev[sid].width >= 2:
            q = parse_sql(gd_ev[sid].sql, d1_imdb.schema)
            if all(t in specs for t in q.tables):
                gd_dj_by_sid[sid] = dj_mod.encode_distjoin_query(q, specs, sql=gd_ev[sid].sql)
    gd_base_by_sid = dj_mod._predict_distjoin_map(adapter, gd_dj_by_sid)

    sup_sqls = sorted(s for s in sup_dj if sup_stmts[s].width >= 2)
    sup_qs = [parse_sql(s, imdb_stats.schema) for s in sup_sqls]
    sup_bl = [float(np.log(max(1.0, sup_base[s]))) for s in sup_sqls]
    sup_tl = [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sup_sqls]
    sup_srcs = [sup_pmap.get(s, s) for s in sup_sqls]

    gd_fit_sids = sorted(gd_base_by_sid)
    gd_fit_qs = [parse_sql(gd_ev[sid].sql, d1_imdb.schema) for sid in gd_fit_sids]
    gd_fit_bl = [float(np.log(max(1.0, gd_base_by_sid[sid]))) for sid in gd_fit_sids]

    candidates = [
        ("fac_nop_ablation", FactorizedSketchConfig(lam_rel=1e-3, mu_rel=1.0, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_pair_col_cooccur=15, min_same_table_col_cooccur=15, min_cross_table_col_cooccur=15, use_soft_nullspace=False)),
        ("fac_co25_mu05_odz90", FactorizedSketchConfig(lam_rel=1e-3, mu_rel=0.5, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_pair_col_cooccur=25, min_same_table_col_cooccur=25, min_cross_table_col_cooccur=25, use_soft_nullspace=True)),
        ("fac_co15_mu10_odz90", FactorizedSketchConfig(lam_rel=1e-3, mu_rel=1.0, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_pair_col_cooccur=15, min_same_table_col_cooccur=15, min_cross_table_col_cooccur=15, use_soft_nullspace=True)),
        ("fac_co25_mu10_odz90", FactorizedSketchConfig(lam_rel=1e-3, mu_rel=1.0, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_pair_col_cooccur=25, min_same_table_col_cooccur=25, min_cross_table_col_cooccur=25, use_soft_nullspace=True)),
        ("fac_co15_mu20_odz90", FactorizedSketchConfig(lam_rel=1e-3, mu_rel=2.0, deadzone_threshold=1.0, anchor_weight=3.0, output_deadzone=0.90, min_pair_col_cooccur=15, min_same_table_col_cooccur=15, min_cross_table_col_cooccur=15, use_soft_nullspace=True)),
    ]

    val_stmts_dj = rebase_stmts(val_stmts, val_base)
    val_base_full = {s: (val_base[s] if (st.width >= 2 and s in val_base) else float(st.pg)) for s, st in val_stmts_dj.items()}

    out_rows = {}
    start_imdb_pg(out_dir / "pg_dev_select.log")
    try:
        with closing(open_imdb_client_retry()) as _p:
            cache_im = _ReplayCache(pg_digest(_p.deployment))
        crash_uids: set[str] = set()
        m0, _, _ = eval_imdb_resilient(val_stmts_dj, val_roots, val_base_full, None, len(val_roots), cache_im, record_cache=True, known_baseline_crash_uids=crash_uids)
        gd0 = eval_imdb_golden_200(gd_sources, gd_ev, gd_base_by_sid, None)
        out_rows["distjoin_base"] = _summarize(m0["root"], m0["subquery"], 0, gd0, {})
        _print_line("DEV/DistJoin", "distjoin_base", out_rows["distjoin_base"])

        for cname, cfg in candidates:
            t_f = perf_counter()
            sk = fit_factorized_soft_nullspace_sketch(
                sup_qs, sup_bl, sup_tl, gd_fit_qs, gd_fit_bl,
                support_source_ids=sup_srcs, database="imdb", config=cfg,
            )
            fit_s = round(perf_counter() - t_f, 3)
            sk_bytes = len(sk.to_bytes())
            val_cand, hits, total_w2, ov_ms = _apply_factorized_to_map(val_stmts_dj, val_base, sk, imdb_stats)
            val_cand_full = {s: (val_cand[s] if (st.width >= 2 and s in val_cand) else float(st.pg)) for s, st in val_stmts_dj.items()}
            gd_cand_sid, gd_hits = _apply_factorized_to_golden_sids(gd_ev, gd_sids, gd_base_by_sid, sk, d1_imdb)
            mc, _, _ = eval_imdb_resilient(val_stmts_dj, val_roots, val_base_full, val_cand_full, len(val_roots), cache_im, record_cache=False, known_baseline_crash_uids=crash_uids)
            gdc = eval_imdb_golden_200(gd_sources, gd_ev, gd_base_by_sid, gd_cand_sid)
            out_rows[cname] = _summarize(
                mc["root"], mc["subquery"], sk_bytes, gdc,
                {
                    "fit_s": fit_s,
                    "val_hits": hits,
                    "val_total_w2": total_w2,
                    "ms_per_subq": round(ov_ms / max(1, total_w2), 5),
                    "golden_touched_stmts": gd_hits,
                    "fit_summary": sk.fit_summary,
                },
            )
            _print_line("DEV/DistJoin", cname, out_rows[cname])
    finally:
        stop_imdb_pg()
        bbe._assert_all_pg_stopped()

    rep = {"scope": "dev_select_distjoin_val_judge_and_golden200", "candidates": out_rows}
    (out_dir / "dev_select_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[DEV SELECT DONE] Saved {out_dir / 'dev_select_report.json'}", flush=True)
    return rep


def run_locked_universal_eval(
    out_dir: Path,
    device: torch.device,
    *,
    lam_rel: float,
    mu_rel: float,
    deadzone_threshold: float,
    anchor_weight: float,
    output_deadzone: float,
    min_cooccur: int,
) -> dict:
    """One-shot locked evaluation of FactorizedSoftNullspaceSketch across 3 models on BOTH IMDB holdouts."""
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    sha_before = sha256(CKPT_PRICE.read_bytes()).hexdigest()
    assert sha_before == WEIGHT_SHA
    out_dir.mkdir(parents=True, exist_ok=True)

    locked_cfg = FactorizedSketchConfig(
        lam_rel=lam_rel,
        mu_rel=mu_rel,
        deadzone_threshold=deadzone_threshold,
        anchor_weight=anchor_weight,
        output_deadzone=output_deadzone,
        min_pair_col_cooccur=min_cooccur,
        min_same_table_col_cooccur=min_cooccur,
        min_cross_table_col_cooccur=min_cooccur,
        use_soft_nullspace=True,
    )
    nop_cfg = FactorizedSketchConfig(
        lam_rel=lam_rel,
        mu_rel=mu_rel,
        deadzone_threshold=deadzone_threshold,
        anchor_weight=anchor_weight,
        output_deadzone=output_deadzone,
        min_pair_col_cooccur=min_cooccur,
        min_same_table_col_cooccur=min_cooccur,
        min_cross_table_col_cooccur=min_cooccur,
        use_soft_nullspace=False,
    )

    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")
    sup_stmts, sup_roots, sup_price_map = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    ho1_stmts, ho1_roots, ho1_price_map = hh.load_role_db(IMDB_DIR / "holdout_test/evidence.sqlite", imdb_stats)
    ho2_stmts, ho2_roots, ho2_price_map = hh.load_role_db(FRESH_IMDB_DB, imdb_stats)
    sup_pmap = dj_mod._build_parent_map(sup_roots)

    d1_imdb, gd_ev, gd_sids, gd_sources = load_imdb_golden_context()

    # Prepare base maps for all 3 diverse models (DistJoin Tier-3, PG Native Tier-3, PRICE Tier-1)
    dj_adapter = DistJoinAdapter.from_checkpoint(RUNTIME / "distjoin-imdb-r1/distjoin_imdb_v3.pt", device=device)
    specs = dj_adapter.model.table_specs
    dj_sup_ex = dj_mod._build_distjoin_map(sup_stmts, imdb_stats, specs)
    dj_ho1_ex = dj_mod._build_distjoin_map(ho1_stmts, imdb_stats, specs)
    dj_ho2_ex = dj_mod._build_distjoin_map(ho2_stmts, imdb_stats, specs)
    dj_gd_ex = {
        sid: dj_mod.encode_distjoin_query(parse_sql(gd_ev[sid].sql, d1_imdb.schema), specs, sql=gd_ev[sid].sql)
        for sid in gd_sids
        if gd_ev[sid].width >= 2 and all(t in specs for t in parse_sql(gd_ev[sid].sql, d1_imdb.schema).tables)
    }

    # Warmed steady-state DistJoin inference
    _ = dj_adapter.predict_cardinalities([dj_ho2_ex[k] for k in sorted(dj_ho2_ex)[:32]])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dj_sup_b = dj_mod._predict_distjoin_map(dj_adapter, dj_sup_ex)
    t_i1 = perf_counter()
    dj_ho1_b = dj_mod._predict_distjoin_map(dj_adapter, dj_ho1_ex)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dj_ho1_inf_ms = (perf_counter() - t_i1) * 1000.0
    t_i2 = perf_counter()
    dj_ho2_b = dj_mod._predict_distjoin_map(dj_adapter, dj_ho2_ex)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dj_ho2_inf_ms = (perf_counter() - t_i2) * 1000.0
    dj_gd_b = dj_mod._predict_distjoin_map(dj_adapter, dj_gd_ex)

    # PG 13.1 Native (zero neural weights — pure classical histogram blackbox!)
    pg_sup_b = {s: float(st.pg) for s, st in sup_stmts.items() if st.width >= 2}
    pg_ho1_b = {s: float(st.pg) for s, st in ho1_stmts.items() if st.width >= 2}
    pg_ho2_b = {s: float(st.pg) for s, st in ho2_stmts.items() if st.width >= 2}
    pg_gd_b = {sid: float(gd_ev[sid].pg_rows) for sid in gd_sids if gd_ev[sid].width >= 2}

    # PRICE (Tier-1 whitebox baseline for direct Track-B comparison)
    price_sup_b = {s: float(st.baseline) for s, st in sup_stmts.items() if st.width >= 2}
    price_ho1_b = {s: float(st.baseline) for s, st in ho1_stmts.items() if st.width >= 2}
    price_ho2_b = {s: float(st.baseline) for s, st in ho2_stmts.items() if st.width >= 2}
    price_gd_b = {sid: float(gd_ev[sid].baseline) for sid in gd_sids if gd_ev[sid].width >= 2}

    # Old exact-signature DistJoin sketch for head-to-head comparison
    old_exact_sk_path = RUNTIME / "universal-stage3-distjoin-imdb-r1/distjoin_trackb_sketch.json"
    old_exact_sk = BlindspotSketchPatch.from_bytes(old_exact_sk_path.read_bytes()) if old_exact_sk_path.exists() else None
    old_exact_bytes = old_exact_sk_path.stat().st_size if old_exact_sk_path.exists() else 0

    models_spec = [
        ("distjoin_v3", "TIER3_BLACKBOX (DistJoin ANPM)", dj_sup_b, dj_ho1_b, dj_ho2_b, dj_gd_b, dj_ho1_inf_ms, dj_ho2_inf_ms, True),
        ("pg_native", "TIER3_BLACKBOX (PG 13.1 Native)", pg_sup_b, pg_ho1_b, pg_ho2_b, pg_gd_b, 0.0, 0.0, False),
        ("price_base", "TIER1_E2E_WHITEBOX (PRICE Track-B only)", price_sup_b, price_ho1_b, price_ho2_b, price_gd_b, 0.0, 0.0, False),
    ]

    report = {
        "schema": 1,
        "scope": "universal_factorized_soft_nullspace_trackb_locked_final_eval",
        "locked_config": locked_cfg.__dict__,
        "checkpoint_sha256_before": sha_before,
        "models": {},
    }

    start_imdb_pg(out_dir / "pg_final_eval.log")
    try:
        for mname, mdesc, sup_b, ho1_b, ho2_b, gd_b, inf1_ms, inf2_ms, include_old_and_nop in models_spec:
            print(f"\n================ [Universal Factorized Track B] {mname} ({mdesc}) ================", flush=True)
            sup_sqls = sorted(sup_b)
            sup_qs = [parse_sql(s, imdb_stats.schema) for s in sup_sqls]
            sup_bl = [float(np.log(max(1.0, sup_b[s]))) for s in sup_sqls]
            sup_tl = [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sup_sqls]
            sup_srcs = [sup_pmap.get(s, s) for s in sup_sqls]

            gd_fit_sids = sorted(gd_b)
            gd_fit_qs = [parse_sql(gd_ev[sid].sql, d1_imdb.schema) for sid in gd_fit_sids]
            gd_fit_bl = [float(np.log(max(1.0, gd_b[sid]))) for sid in gd_fit_sids]

            t_f = perf_counter()
            sk_fac = fit_factorized_soft_nullspace_sketch(
                sup_qs, sup_bl, sup_tl, gd_fit_qs, gd_fit_bl,
                support_source_ids=sup_srcs, database="imdb", config=locked_cfg,
            )
            fit_s = round(perf_counter() - t_f, 3)
            sk_meta = save_factorized_sketch(out_dir / f"{mname}_factorized_trackb.json", sk_fac)

            sk_nop = None
            sk_nop_bytes = 0
            if include_old_and_nop:
                sk_nop = fit_factorized_soft_nullspace_sketch(
                    sup_qs, sup_bl, sup_tl, gd_fit_qs, gd_fit_bl,
                    support_source_ids=sup_srcs, database="imdb", config=nop_cfg,
                )
                sk_nop_bytes = len(sk_nop.to_bytes())

            # Evaluate 200 IMDB Golden
            gd0 = eval_imdb_golden_200(gd_sources, gd_ev, gd_b, None)
            gd_fac_sid, gd_fac_hits = _apply_factorized_to_golden_sids(gd_ev, gd_sids, gd_b, sk_fac, d1_imdb)
            gd_fac = eval_imdb_golden_200(gd_sources, gd_ev, gd_b, gd_fac_sid)
            gd_nop = None
            if sk_nop is not None:
                gd_nop_sid, _ = _apply_factorized_to_golden_sids(gd_ev, gd_sids, gd_b, sk_nop, d1_imdb)
                gd_nop = eval_imdb_golden_200(gd_sources, gd_ev, gd_b, gd_nop_sid)

            model_rec = {
                "description": mdesc,
                "sketch_file": str(out_dir / f"{mname}_factorized_trackb.json"),
                "sketch_bytes": sk_meta["bytes"],
                "sketch_sha256": sk_meta["sha256"],
                "fit_s": fit_s,
                "fit_summary": sk_fac.fit_summary,
                "golden_touched_stmts": gd_fac_hits,
                "golden_200": {"baseline": gd0, "factorized_track_b": gd_fac, **({"nop_ablation": gd_nop} if gd_nop else {})},
                "splits": {},
                "paired_wallclock_timing": {},
            }

            for split_name, stmts_raw, roots_s, base_pm, inf_ms in [
                ("imdb_longtail_holdout", ho1_stmts, ho1_roots, ho1_b, inf1_ms),
                ("imdb_fresh_150", ho2_stmts, ho2_roots, ho2_b, inf2_ms),
            ]:
                stmts_re = rebase_stmts(stmts_raw, base_pm)
                base_full = {s: (base_pm[s] if (st.width >= 2 and s in base_pm) else float(st.pg)) for s, st in stmts_re.items()}
                with closing(open_imdb_client_retry()) as _p:
                    cache_im = _ReplayCache(pg_digest(_p.deployment))
                crash_uids: set[str] = set()
                split_res = {}

                m0, _, _ = eval_imdb_resilient(stmts_re, roots_s, base_full, None, len(roots_s), cache_im, record_cache=True, known_baseline_crash_uids=crash_uids)
                split_res["baseline"] = _summarize(m0["root"], m0["subquery"], 0, gd0, {})
                _print_line(f"{mname}/{split_name[:6]}", "baseline", split_res["baseline"])

                if include_old_and_nop and old_exact_sk is not None:
                    ex_sqls = sorted(s for s in base_pm if stmts_re[s].width >= 2)
                    ex_qs = [parse_sql(s, imdb_stats.schema) for s in ex_sqls]
                    ex_b = np.array([base_pm[s] for s in ex_sqls], dtype=np.float64)
                    ex_ub = np.array([float(stmts_re[s].upper) for s in ex_sqls], dtype=np.float64)
                    t_ex = perf_counter()
                    ex_adj, ex_hits = apply_blindspot_sketch_cards(ex_b, ex_qs, old_exact_sk, database="imdb", upper_bounds=ex_ub)
                    ex_ms = (perf_counter() - t_ex) * 1000.0
                    ex_pm = dict(base_full)
                    for s, v in zip(ex_sqls, ex_adj.tolist(), strict=True):
                        ex_pm[s] = float(v)
                    m_ex, _, _ = eval_imdb_resilient(stmts_re, roots_s, base_full, ex_pm, len(roots_s), cache_im, record_cache=False, known_baseline_crash_uids=crash_uids)
                    split_res["old_exact_sig_track_b"] = _summarize(
                        m_ex["root"], m_ex["subquery"], old_exact_bytes, gd0,
                        {"hits": int(ex_hits), "ms_per_subq": round(ex_ms / max(1, len(ex_sqls)), 5)},
                    )
                    _print_line(f"{mname}/{split_name[:6]}", "old_exact_sig_track_b", split_res["old_exact_sig_track_b"])

                if sk_nop is not None:
                    nop_pm, nop_hits, nop_n, nop_ms = _apply_factorized_to_map(stmts_re, base_pm, sk_nop, imdb_stats)
                    nop_full = {s: (nop_pm[s] if (st.width >= 2 and s in nop_pm) else float(st.pg)) for s, st in stmts_re.items()}
                    m_nop, _, _ = eval_imdb_resilient(stmts_re, roots_s, base_full, nop_full, len(roots_s), cache_im, record_cache=False, known_baseline_crash_uids=crash_uids)
                    split_res["factorized_nop_ablation"] = _summarize(
                        m_nop["root"], m_nop["subquery"], sk_nop_bytes, gd_nop,
                        {"hits": nop_hits, "total_w2": nop_n, "ms_per_subq": round(nop_ms / max(1, nop_n), 5)},
                    )
                    _print_line(f"{mname}/{split_name[:6]}", "factorized_nop_ablation", split_res["factorized_nop_ablation"])

                fac_pm, fac_hits, fac_n, fac_ms = _apply_factorized_to_map(stmts_re, base_pm, sk_fac, imdb_stats)
                fac_full = {s: (fac_pm[s] if (st.width >= 2 and s in fac_pm) else float(st.pg)) for s, st in stmts_re.items()}
                m_fac, fac_rows, fac_items = eval_imdb_resilient(stmts_re, roots_s, base_full, fac_full, len(roots_s), cache_im, record_cache=False, known_baseline_crash_uids=crash_uids)
                split_res["factorized_soft_null_b"] = _summarize(
                    m_fac["root"], m_fac["subquery"], sk_meta["bytes"], gd_fac,
                    {"hits": fac_hits, "total_w2": fac_n, "ms_per_subq": round(fac_ms / max(1, fac_n), 5), "sketch_overhead_ms": round(fac_ms, 4)},
                )
                _print_line(f"{mname}/{split_name[:6]}", "factorized_soft_null_b", split_res["factorized_soft_null_b"])
                model_rec["splits"][split_name] = split_res

                # Run warmed 30s ABBA on imdb_fresh_150 for DistJoin & PG Native (and holdout for DistJoin)
                if fac_rows.get("root") and (mname in ("distjoin_v3", "pg_native") or split_name == "imdb_fresh_150"):
                    print(f"[ABBA {mname}/{split_name}] Running 30s-timeout 3-col ABBA...", flush=True)
                    with closing(open_imdb_client_retry()) as abba_client:
                        model_rec["paired_wallclock_timing"][split_name] = f5.run_paired_wallclock_timing(
                            abba_client, fac_items["root"], fac_rows["root"],
                            timeout_ms=30000,
                            audit_jsonl_path=out_dir / f"abba_{mname}_{split_name}.jsonl",
                            include_unchanged=False,
                            base_inference_ms=inf_ms,
                            cand_inference_ms=inf_ms,
                            sketch_overhead_ms=fac_ms,
                        )
                    print(f"[ABBA {mname}/{split_name}] 3-col={json.dumps(model_rec['paired_wallclock_timing'][split_name]['three_column_breakdown'])}", flush=True)

            report["models"][mname] = model_rec
            (out_dir / f"partial_{mname}.json").write_text(json.dumps(model_rec, indent=2, ensure_ascii=False))
    finally:
        stop_imdb_pg()
        bbe._assert_all_pg_stopped()

    sha_after = sha256(CKPT_PRICE.read_bytes()).hexdigest()
    assert sha_after == WEIGHT_SHA
    report["checkpoint_sha256_after"] = sha_after
    report["elapsed_s"] = round(perf_counter() - t0, 2)
    dest = out_dir / "factorized_trackb_universal_report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[UNIVERSAL FACTORIZED TRACK B DONE] Saved {dest} in {report['elapsed_s']}s | SHA256={sha_after == WEIGHT_SHA}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("dev-select", "final-eval"), required=True)
    p.add_argument("--out", type=Path, default=RUNTIME / "universal-factorized-trackb-r1")
    p.add_argument("--lam-rel", type=float, default=1e-3)
    p.add_argument("--mu-rel", type=float, default=1.0)
    p.add_argument("--deadzone-threshold", type=float, default=1.0)
    p.add_argument("--anchor-weight", type=float, default=3.0)
    p.add_argument("--output-deadzone", type=float, default=0.90)
    p.add_argument("--min-cooccur", type=int, default=15)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "dev-select":
        run_dev_select(args.out, device)
    else:
        run_locked_universal_eval(
            args.out, device,
            lam_rel=args.lam_rel,
            mu_rel=args.mu_rel,
            deadzone_threshold=args.deadzone_threshold,
            anchor_weight=args.anchor_weight,
            output_deadzone=args.output_deadzone,
            min_cooccur=args.min_cooccur,
        )


if __name__ == "__main__":
    main()
