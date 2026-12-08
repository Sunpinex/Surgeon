"""Matrix Closure & Universality Strengthening Suite for WSP-Card Universal.

Closes the three remaining high-value evaluation gaps without touching historical receipts:
  Part 1 (``--part auto_cal``):
    Run the EXACT SAME zero-model-hardcoding ``auto_calibrate_pre_fusion()`` across ALL FOUR
    whitebox architectures on brand-new ``tpcds_fresh`` (240 roots) + 500 TPC-DS Golden
    (plus 200 IMDB cross-domain Golden for PRICE):
      - ``MSCN`` (vs manual ``default_mscn_stages``)
      - ``ALECE-PyTorch`` (vs manual ``default_alece_stages``)
      - ``QueryFormer`` with ``max_pre_layers=3`` (including ``enc_last_ffn`` vs 3-layer head)
      - ``PRICE`` (objective contrast vs ``Route-and-Unfold``)

  Part 2 (``--part baselines_abba``):
    - Complete missing ``adamw_matched`` & ``lora_matched`` rows on ``PRICE @ IMDB fresh (150)``
      with 200 IMDB same-domain + 500 TPC-DS cross-domain Golden;
    - Measure full 240/240 3-column ABBA wall-clock execution time for rival baselines
      (``adam_nscl_ogd``, ``full_ft_lwf``, ``alphaedit_style``) on ``PRICE @ TPC-DS fresh (240)``
      using the exact frozen Stage-4 patches.

  Part 3 (``--part ssd_and_pg_tb``):
    - Session-level SSD cost calibration sensitivity (``SET random_page_cost = 1.1`` on read-only
      session, zero config file mutation) for ``MSCN``, ``ALECE-PyTorch``, and ``truth_oracle``
      on ``tpcds_fresh`` (240 roots) with full 240/240 ABBA;
    - Cross-database blackbox symmetry: locked ``FactorizedSoftNullspaceSketch`` on classical
      ``PG 13.1 Native`` (zero neural weights) on ``tpcds_fresh`` (240 roots) + 500 Golden + ABBA.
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

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_baselines as base_lib
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_distjoin_imdb as dj_mod
from tools import wsp_eval_queryformer as qf_eval
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from tools.wsp_high_headroom_step2_eval import SupportRow
from tools.wsp_pg_eval_common import (
    CKPT_PRICE,
    RUNTIME,
    WEIGHT_SHA,
    eval_imdb_resilient,
    open_imdb_client_retry,
    start_imdb_pg,
    stop_imdb_pg,
)
from wsp_card.adapters.alece_adapter import ALECEAdapter
from wsp_card.adapters.alece_features import ALECEFeatures
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.adapters.queryformer_adapter import QueryFormerAdapter
from wsp_card.adapters.queryformer_features import (
    QueryFormerFeatures,
    extract_or_load_pg_plans,
    extract_or_load_table_samples,
)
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
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate3_judge import _ReplayCache

FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
S4_DIR = RUNTIME / "universal-stage4-final-matrix-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"
IMDB_DIR = RUNTIME / "imdb-longtail-r1"

UNIVERSAL_AUTOCAL_CFG = AutoCalibrateConfig(
    max_pre_layers=2,
    lam_grid=(1e-5, 1e-4),
    mu_grid=(0.015, 0.06, 0.20),
    deadzone_grid=(0.5, 0.8),
    pure_golden_options=(True, False),
    max_golden_rms=0.025,
    max_golden_p99_diff=0.08,
    min_calibration_score=0.02,
    allow_budget_relaxation=False,
    seed=42,
)

LOCKED_FACTORIZED_CFG = FactorizedSketchConfig(
    lam_rel=1e-3,
    mu_rel=1.0,
    deadzone_threshold=1.0,
    anchor_weight=3.0,
    output_deadzone=0.90,
    min_pair_col_cooccur=15,
    min_same_table_col_cooccur=15,
    min_cross_table_col_cooccur=15,
    use_soft_nullspace=True,
)


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _warmed_predict(adapter, ex_map: dict, batch_size: int = 128) -> tuple[dict[str, float], float]:
    keys = sorted(ex_map)
    if not keys:
        return {}, 0.0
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


def _load_alece_context(stats: DatabaseStats, sup_stmts, gd_stmts, device: torch.device):
    old_ho_stmts, _, _ = hh.load_role_db(XT_DIR / "holdout_test/evidence.sqlite", stats)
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
    for sql, _pg, truth, width in (*hist_pool, *sr_vocab):
        q = parse_sql(sql)
        if not (set(q.tables) <= known_tables) or (width >= 2 and "catalog_sales" in q.tables):
            continue
        sem = _semantic_key(q)
        if sem not in protected_sem and sem not in combined:
            combined[sem] = (sql, int(truth))
    for sql, _pg, truth, _width in cs_vocab_rows:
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
    adapter = ALECEAdapter.from_checkpoint(
        RUNTIME / "stage3-alece-longtail-r1/alece_baseline.pt",
        encoding_id=feat.encoding_id,
        source_sha256=feat.source_sha256,
        device=device,
    )
    return feat, adapter


def _load_mscn_context(device: torch.device):
    tr_dir = RUNTIME / "stage3-mscn-longtail-r4/trained-baseline"
    enc = JointMSCNFeatures.from_state(json.loads((tr_dir / "encoder-state.json").read_text()))
    adapter = MSCNAdapter.from_checkpoint(
        tr_dir / "baseline.pt", encoding_id=enc.encoding_id, source_sha256=enc.source_sha256, device=device
    )
    return enc, adapter


def _load_queryformer_tpcds_context(stats: DatabaseStats, sup_stmts, fresh_stmts, gd_stmts, device: torch.device):
    qf_dir = RUNTIME / "queryformer-tpcds-r1"
    feat = QueryFormerFeatures.from_state(json.loads((qf_dir / "checkpoint/featurizer_state.json").read_text()), stats)
    adapter = QueryFormerAdapter.from_checkpoint(
        qf_dir / "checkpoint/queryformer_baseline.pt",
        encoding_id=feat.encoding_id,
        source_sha256=feat.source_sha256,
        device=device,
    )
    sup_w2 = sorted(s for s, st in sup_stmts.items() if st.width >= 2)
    ho_w2 = sorted(s for s, st in fresh_stmts.items() if st.width >= 2)
    gd_w2 = sorted(s for s, st in gd_stmts.items() if st.width >= 2)
    tables_and_cols = {t: sorted(cols.keys()) for t, cols in stats.columns.items()}
    samples = extract_or_load_table_samples(tables_and_cols, qf_dir / "table_samples", None, sample_size=1000, seed=42)
    plans, _ = extract_or_load_pg_plans([*sup_w2, *ho_w2, *gd_w2], qf_dir / "plan_cache.json", None)
    sup_ex = {s: feat.encode(s, plans[s], sample_tables=samples, plan_source="pg_explain") for s in sup_w2}
    ho_ex = {s: feat.encode(s, plans[s], sample_tables=samples, plan_source="pg_explain") for s in ho_w2}
    gd_ex = {s: feat.encode(s, plans[s], sample_tables=samples, plan_source="pg_explain") for s in gd_w2}
    return adapter, sup_ex, ho_ex, gd_ex


def _build_sup_rows(arch: str, sup_stmts, sup_roots, sup_ex, sup_bp, stats: DatabaseStats) -> list[SupportRow]:
    pmap = dj_mod._build_parent_map(sup_roots)
    rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, stats.schema)
        sid = sha256(s.encode()).hexdigest()
        ex = sup_ex[s]
        avec = getattr(ex, "aligned_feat_vec", None)
        if avec is None:
            avec = np.array([0.5], dtype=np.float64)
        rec = make_subquery_record(
            pmap.get(s, sid),
            sid[:12],
            q,
            true_cardinality=int(round(st.truth)),
            aligned_feat_vec=avec,
            model_input=ex,
            database="tpcds",
        )
        rows.append(SupportRow(sid, "tpcds", rec, ex, arch, st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))
    return rows


def _summarize_pg(vr: dict, vs: dict, pbytes: int, gd_same: int | None, gd_tot: int | None, gd_r50: float | None, gd_cross=None, meta=None) -> dict:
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


def _print_sum(tag: str, name: str, s: dict) -> None:
    gs = s["golden_same_domain"]
    gs_s = "N/A" if gs is None else f"{gs['regressions']}/{gs['total']}"
    gc = s.get("golden_cross_domain")
    gc_s = "" if gc is None else f" gdCross={gc['regressions']}/{gc['total']}"
    r50 = "" if s["golden_q50_ratio"] is None else f"(r50={s['golden_q50_ratio']:.4f})"
    print(
        f"[{tag:15s}] {name:24s} ({s['patch_bytes']/1024:6.1f}KB) | "
        f"sqQ99={s['sq_q99']:7.1f} rtQ99={s['rt_q99']:7.1f} | "
        f"PE90={s['pe90']:.3f} PE95={s['pe95']:.3f} PE99={s['pe99']:.3f} | "
        f"Imp={s['plan_improvements_5pct']:3d} Reg={s['plan_regressions_5pct']:2d} "
        f"Cost={s['total_cost_change_pct']:+6.2f}% | gd={gs_s}{r50}{gc_s}",
        flush=True,
    )


def run_part1_universal_auto_calibrate(out_dir: Path, device: torch.device) -> dict:
    """Part 1: Run identical zero-hardcoding auto_calibrate_pre_fusion across MSCN, ALECE, QueryFormer, PRICE."""
    print("\n================ [Part 1] Universal Zero-Hardcoding Auto-Calibrate Across 4 Whitebox Architectures ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, sup_price_map = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, ho_price_map = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_price_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    # Fit all 4 architectures offline first (zero PG running during fitting)
    fitted_specs = {}

    # 1. MSCN
    enc_m, ad_m = _load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_m_bp, _ = _warmed_predict(ad_m, sup_m)
    ho_m_bp, _ = _warmed_predict(ad_m, ho_m)
    gd_m_bp, _ = _warmed_predict(ad_m, gd_m)
    sup_m_rows = _build_sup_rows("mscn", sup_stmts, sup_roots, sup_m, sup_m_bp, stats)
    gd_m_list = [gd_m[k] for k in sorted(gd_m)]
    t_f = perf_counter()
    d_m, rep_m = auto_calibrate_pre_fusion(ad_m, sup_m_rows, gd_m_list, [1.0] * len(gd_m_list), config=UNIVERSAL_AUTOCAL_CFG, batch_size=128, golden_extra_weights=3.0)
    m_fit_s = round(perf_counter() - t_f, 2)
    print(f"[AutoCal/MSCN] status={rep_m['status']} layers={rep_m['layer_stack']} sel={rep_m.get('selected_trial')} in {m_fit_s}s", flush=True)
    m_bytes = save_lowrank_patch(out_dir / "mscn_auto_cal.pt", d_m)["bytes"] if d_m else 0
    _apply_deltas(ad_m, d_m)
    ho_m_cp = bbe._predict_all(ad_m, ho_m)
    gd_m_cp = bbe._predict_all(ad_m, gd_m)
    ad_m.rollback()
    fitted_specs["mscn_auto_cal"] = (ho_m_bp, ho_m_cp, gd_m_bp, gd_m_cp, m_bytes, m_fit_s, rep_m, None, None)

    # 2. ALECE-PyTorch
    feat_a, ad_a = _load_alece_context(stats, sup_stmts, gd_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_a_bp, _ = _warmed_predict(ad_a, sup_a)
    ho_a_bp, _ = _warmed_predict(ad_a, ho_a)
    gd_a_bp, _ = _warmed_predict(ad_a, gd_a)
    sup_a_rows = _build_sup_rows("alece", sup_stmts, sup_roots, sup_a, sup_a_bp, stats)
    gd_a_list = [gd_a[k] for k in sorted(gd_a)]
    t_f = perf_counter()
    d_a, rep_a = auto_calibrate_pre_fusion(ad_a, sup_a_rows, gd_a_list, [1.0] * len(gd_a_list), config=UNIVERSAL_AUTOCAL_CFG, batch_size=128, golden_extra_weights=3.0)
    a_fit_s = round(perf_counter() - t_f, 2)
    print(f"[AutoCal/ALECE] status={rep_a['status']} layers={rep_a['layer_stack']} sel={rep_a.get('selected_trial')} in {a_fit_s}s", flush=True)
    a_bytes = save_lowrank_patch(out_dir / "alece_auto_cal.pt", d_a)["bytes"] if d_a else 0
    _apply_deltas(ad_a, d_a)
    ho_a_cp = bbe._predict_all(ad_a, ho_a)
    gd_a_cp = bbe._predict_all(ad_a, gd_a)
    ad_a.rollback()
    fitted_specs["alece_auto_cal"] = (ho_a_bp, ho_a_cp, gd_a_bp, gd_a_cp, a_bytes, a_fit_s, rep_a, None, None)

    # 3. QueryFormer (max_pre_layers=3 including enc_last_ffn!)
    ad_q, sup_q, ho_q, gd_q = _load_queryformer_tpcds_context(stats, sup_stmts, ho_stmts, gd_stmts, device)
    sup_q_bp, _ = _warmed_predict(ad_q, sup_q)
    ho_q_bp, ho_q_base_ms = _warmed_predict(ad_q, ho_q)
    gd_q_bp, _ = _warmed_predict(ad_q, gd_q)
    sup_q_rows = _build_sup_rows("queryformer", sup_stmts, sup_roots, sup_q, sup_q_bp, stats)
    gd_q_list = [gd_q[k] for k in sorted(gd_q)]
    qf_cfg_3 = AutoCalibrateConfig(**{**UNIVERSAL_AUTOCAL_CFG.__dict__, "max_pre_layers": 3})
    t_f = perf_counter()
    d_q3, rep_q3 = auto_calibrate_pre_fusion(ad_q, sup_q_rows, gd_q_list, [1.0] * len(gd_q_list), config=qf_cfg_3, batch_size=128, golden_extra_weights=3.0)
    q3_fit_s = round(perf_counter() - t_f, 2)
    print(f"[AutoCal/QueryFormer-L3] status={rep_q3['status']} layers={rep_q3['layer_stack']} sel={rep_q3.get('selected_trial')} in {q3_fit_s}s", flush=True)
    q3_bytes = save_lowrank_patch(out_dir / "qf_auto_cal_pre3.pt", d_q3)["bytes"] if d_q3 else 0
    _apply_deltas(ad_q, d_q3)
    ho_q_cp, ho_q_cand_ms = _warmed_predict(ad_q, ho_q)
    gd_q_cp = bbe._predict_all(ad_q, gd_q)
    ad_q.rollback()
    fitted_specs["queryformer_auto_cal_pre3"] = (ho_q_bp, ho_q_cp, gd_q_bp, gd_q_cp, q3_bytes, q3_fit_s, rep_q3, ho_q_base_ms, ho_q_cand_ms)

    # 4. PRICE (universal auto_calibrate_pre_fusion with BOTH 500 TPC-DS + 200 IMDB Golden!)
    ad_p = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    sup_p_rows = hh.build_support_rows(sup_stmts, sup_price_map, stats)
    gd_tpcds_multi = [gd_price_map[k] for k in sorted(gd_price_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2")
    gd_p_all = gd_tpcds_multi + list(imdb_multi)
    gd_p_w = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    t_f = perf_counter()
    d_p, rep_p = auto_calibrate_pre_fusion(ad_p, sup_p_rows, gd_p_all, gd_p_w, config=UNIVERSAL_AUTOCAL_CFG, batch_size=128, golden_extra_weights=3.0)
    p_fit_s = round(perf_counter() - t_f, 2)
    print(f"[AutoCal/PRICE] status={rep_p['status']} layers={rep_p['layer_stack']} sel={rep_p.get('selected_trial')} in {p_fit_s}s", flush=True)
    p_bytes = save_lowrank_patch(out_dir / "price_auto_cal.pt", d_p)["bytes"] if d_p else 0

    # Live PG 13.1 V7 evaluation for all 4 architectures
    results = {}
    timing = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_p1.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(out_dir / "pg_imdb_p1.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            cache_tp = _ReplayCache(pg_digest(tpcds_client.deployment))

            for key, (ho_bp, ho_cp, gd_bp, gd_cp, pbytes, fit_s, cal_rep, inf_b, inf_c) in fitted_specs.items():
                ho_bf = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                ho_cf = {s: ho_cp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                gd_bf = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                gd_cf = {s: gd_cp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                # Record cache cleanly per estimator baseline
                c_local = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, None, len(ho_roots), c_local, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, None, len(gd_roots), c_local, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])
                hm, h_rows, h_items = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, ho_cf, len(ho_roots), c_local, record_cache=False)
                gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, gd_cf, len(gd_roots), c_local, record_cache=False)
                r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                results[key] = _summarize_pg(
                    hm["root"], hm["subquery"], pbytes,
                    gm["root"]["plan_regressions"], 500, r50,
                    meta={"fit_s": fit_s, "layer_stack": cal_rep.get("layer_stack"), "selected_trial": cal_rep.get("selected_trial"), "status": cal_rep.get("status")},
                )
                _print_sum("Part1/AutoCal", key, results[key])

                if key == "queryformer_auto_cal_pre3" and h_rows.get("root"):
                    print("[ABBA Part1] Running full 240/240 3-col ABBA for queryformer_auto_cal_pre3...", flush=True)
                    timing[key] = f5.run_paired_wallclock_timing(
                        tpcds_client, h_items["root"], h_rows["root"],
                        audit_jsonl_path=out_dir / "abba_qf_auto_cal_pre3.jsonl",
                        include_unchanged=True,
                        base_inference_ms=float(inf_b or 0.0),
                        cand_inference_ms=float(inf_c or 0.0),
                    )
                    print(f"[ABBA Part1] qf_pre3 3-col={json.dumps(timing[key]['three_column_breakdown'])}", flush=True)

            # Evaluate PRICE universal auto_calibrate_pre_fusion (with 500 TPC-DS + 200 IMDB Golden)
            f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", None, len(ho_roots), cache_tp, record_cache=True)
            f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", None, len(gd_roots), cache_tp, record_cache=True)
            _apply_deltas(ad_p, d_p)
            try:
                pm, _, _, _ = f5.eval_holdout_with_rows(tpcds_client, ho_stmts, ho_roots, ho_price_map, "holdout_test", ad_p.predict_cardinalities, len(ho_roots), cache_tp, record_cache=False)
                pgm, pgq, _, _ = f5.eval_holdout_with_rows(tpcds_client, gd_stmts, gd_roots, gd_price_map, "golden", ad_p.predict_cardinalities, len(gd_roots), cache_tp, record_cache=False)
                pim = imdb_evaluate(ad_p.predict_cardinalities, pool_root_q_errors=pgq)
            finally:
                ad_p.rollback()
            results["price_auto_cal"] = _summarize_pg(
                pm["root"], pm["subquery"], p_bytes,
                pgm["root"]["plan_regressions"], 500, pim["pooled_700_q_error_p50_ratio"],
                gd_cross={"regressions": int(pim["plan_regressions"]), "total": 200},
                meta={"fit_s": p_fit_s, "layer_stack": rep_p.get("layer_stack"), "selected_trial": rep_p.get("selected_trial"), "status": rep_p.get("status")},
            )
            _print_sum("Part1/AutoCal", "price_auto_cal", results["price_auto_cal"])
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"part": "part1_universal_auto_calibrate", "results": results, "timing": timing, "elapsed_s": round(perf_counter() - t0, 2)}
    dest = out_dir / "part1_auto_cal_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[PART 1 DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def run_part2_baselines_and_rival_abba(out_dir: Path, device: torch.device) -> dict:
    """Part 2: Complete AdamW/LoRA on PRICE @ IMDB fresh + 240/240 ABBA for rivals on PRICE @ TPC-DS fresh."""
    print("\n================ [Part 2] Missing IMDB AdamW/LoRA Rows + PRICE TPC-DS Rival ABBA Wall-Clock ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = PRICEAdapter.from_checkpoint(CKPT_PRICE, device=device, include_pre_fusion_targets=True)
    tpcds_stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")

    # ---- 2A: Fit AdamW & LoRA on PRICE @ IMDB support (exact Stage-4 protocol) ----
    im_sup_stmts, _, im_sup_map = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    im_sup_rows = hh.build_support_rows(im_sup_stmts, im_sup_map, imdb_stats)
    im_ho_stmts, im_ho_roots, im_ho_map = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)
    tp_gd_stmts, tp_gd_roots, tp_gd_map = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", tpcds_stats)

    gd_tpcds_multi = [tp_gd_map[k] for k in sorted(tp_gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(RUNTIME / "day1", CKPT_PRICE, RUNTIME / "day2/imdb-replay-r2")
    gd_im_all = gd_tpcds_multi + list(imdb_multi)
    gd_im_w = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]

    im_adamw_d, im_adamw_meta = base_lib.fit_adamw_matched_baseline(adapter, im_sup_rows, gd_im_all, gd_im_w)
    im_adamw_rec = save_lowrank_patch(out_dir / "price_imdb_fresh_adamw_matched.pt", im_adamw_d, max_rank=64)
    im_lora_d, im_lora_meta = base_lib.fit_lora_matched_baseline(adapter, im_sup_rows, gd_im_all, gd_im_w)
    im_lora_rec = save_lowrank_patch(out_dir / "price_imdb_fresh_lora_matched.pt", im_lora_d, max_rank=16)
    print(f"[Fit PRICE/IMDB] adamw={im_adamw_rec['bytes']/1024:.1f}KB lora={im_lora_rec['bytes']/1024:.1f}KB", flush=True)

    # Pre-predict IMDB baseline & AdamW/LoRA
    im_base_pred, _ = _warmed_predict(adapter, im_ho_map)
    im_base_full = {s: im_base_pred.get(s, float(st.baseline)) for s, st in im_ho_stmts.items()}

    # ---- 2B: Prepare TPC-DS rivals (reuse exact frozen Stage-4 patches + refit full_ft_lwf) ----
    tp_sup_stmts, _, tp_sup_map = hh.load_role_db(XT_DIR / "support/evidence.sqlite", tpcds_stats)
    tp_sup_rows = hh.build_support_rows(tp_sup_stmts, tp_sup_map, tpcds_stats)
    tp_ho_stmts, tp_ho_roots, tp_ho_map = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", tpcds_stats)
    gd_tp_w = [2] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]

    _, tp_base_inf_ms = _warmed_predict(adapter, tp_ho_map)
    d_nscl = load_lowrank_patch(S4_DIR / "price_tpcds_fresh_adam_nscl_ogd.pt")
    d_alpha = load_lowrank_patch(S4_DIR / "price_tpcds_fresh_alphaedit_style.pt")
    full_ft_state, _full_bytes, full_ft_meta = base_lib.fit_full_ft_lwf_baseline(adapter, tp_sup_rows, gd_im_all, gd_tp_w)

    imdb_rows_out = {}
    tpcds_rival_abba = {}
    started_t = started_i = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_p2.log"), "-w", "start").returncode == 0
        started_t = True
        start_imdb_pg(out_dir / "pg_imdb_p2.log")
        started_i = True

        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            # 2A: Evaluate AdamW & LoRA on PRICE @ IMDB fresh + 200 IMDB + 500 TPC-DS Golden
            with closing(open_imdb_client_retry()) as _p:
                cache_im = _ReplayCache(pg_digest(_p.deployment))
            cache_tp = _ReplayCache(pg_digest(tpcds_client.deployment))
            crashes: set[str] = set()
            eval_imdb_resilient(im_ho_stmts, im_ho_roots, im_base_full, None, len(im_ho_roots), cache_im, record_cache=True, known_baseline_crash_uids=crashes)
            f5.eval_holdout_with_rows(tpcds_client, tp_gd_stmts, tp_gd_roots, tp_gd_map, "golden", None, len(tp_gd_roots), cache_tp, record_cache=True)

            for name, deltas, pbytes, meta in [
                ("adamw_matched", im_adamw_d, im_adamw_rec["bytes"], im_adamw_meta),
                ("lora_matched", im_lora_d, im_lora_rec["bytes"], im_lora_meta),
            ]:
                _apply_deltas(adapter, deltas)
                try:
                    pm = bbe._predict_all(adapter, im_ho_map)
                    hm, _, _ = eval_imdb_resilient(im_ho_stmts, im_ho_roots, im_base_full, pm, len(im_ho_roots), cache_im, record_cache=False, known_baseline_crash_uids=crashes)
                    gm, gq, _, _ = f5.eval_holdout_with_rows(tpcds_client, tp_gd_stmts, tp_gd_roots, tp_gd_map, "golden", adapter.predict_cardinalities, len(tp_gd_roots), cache_tp, record_cache=False)
                    im_g = imdb_evaluate(adapter.predict_cardinalities, pool_root_q_errors=gq)
                finally:
                    adapter.rollback()
                imdb_rows_out[name] = _summarize_pg(
                    hm["root"], hm["subquery"], pbytes,
                    im_g["plan_regressions"], 200, im_g["pooled_700_q_error_p50_ratio"],
                    gd_cross={"regressions": int(gm["root"]["plan_regressions"]), "total": 500},
                    meta=meta,
                )
                _print_sum("Part2/IMDB-Add", name, imdb_rows_out[name])

            # 2B: Full 240/240 3-col ABBA on PRICE @ TPC-DS fresh for rival baselines
            cache_ho = _ReplayCache(pg_digest(tpcds_client.deployment))
            f5.eval_holdout_with_rows(tpcds_client, tp_ho_stmts, tp_ho_roots, tp_ho_map, "holdout_test", None, len(tp_ho_roots), cache_ho, record_cache=True)

            for rname, deltas, full_st in [
                ("adam_nscl_ogd", d_nscl, None),
                ("alphaedit_style", d_alpha, None),
                ("full_ft_lwf", None, full_ft_state),
            ]:
                snap = None
                if full_st is not None:
                    snap = base_lib.apply_full_state_delta(adapter.model, full_st)
                else:
                    _apply_deltas(adapter, deltas)
                try:
                    _, cand_inf_ms = _warmed_predict(adapter, tp_ho_map)
                    hm, _, h_rows, h_items = f5.eval_holdout_with_rows(tpcds_client, tp_ho_stmts, tp_ho_roots, tp_ho_map, "holdout_test", adapter.predict_cardinalities, len(tp_ho_roots), cache_ho, record_cache=False)
                finally:
                    if snap is not None:
                        base_lib._restore_state(adapter.model, snap)
                    else:
                        adapter.rollback()
                print(f"[ABBA Part2] Running full 240/240 3-col ABBA for PRICE rival {rname}...", flush=True)
                ab = f5.run_paired_wallclock_timing(
                    tpcds_client, h_items["root"], h_rows["root"],
                    audit_jsonl_path=out_dir / f"abba_price_tpcds_rival_{rname}.jsonl",
                    include_unchanged=True,
                    base_inference_ms=tp_base_inf_ms,
                    cand_inference_ms=cand_inf_ms,
                )
                tpcds_rival_abba[rname] = {
                    "cost_change_pct": float(hm["root"].get("total_cost_change_pct") or 0.0),
                    "imp_5pct": int(hm["root"].get("plan_improvements_5pct") or 0),
                    "reg_5pct": int(hm["root"].get("plan_regressions_5pct") or 0),
                    "timing": ab,
                }
                print(f"[ABBA Part2] {rname} 3-col={json.dumps(ab['three_column_breakdown'])}", flush=True)
    finally:
        if started_i:
            stop_imdb_pg()
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {
        "part": "part2_baselines_and_rival_abba",
        "price_imdb_fresh_added_baselines": imdb_rows_out,
        "price_tpcds_fresh_rival_abba_240": tpcds_rival_abba,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "part2_baselines_abba_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[PART 2 DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def run_part3_ssd_sensitivity_and_pg_tpcds_trackb(out_dir: Path, device: torch.device) -> dict:
    """Part 3: SSD cost-parameter sensitivity (random_page_cost=1.1) + PG 13.1 Native Factorized Track B on TPC-DS."""
    print("\n================ [Part 3] SSD Cost Sensitivity (MSCN/ALECE/Oracle) + PG Native Factorized Track B @ TPC-DS ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, _ = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    # 3A: Precompute MSCN & ALECE baseline + locked Track A predictions (reuse exact Stage-4 patches!)
    enc_m, ad_m = _load_mscn_context(device)
    ho_m_ex = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    ho_m_bp, m_base_ms = _warmed_predict(ad_m, ho_m_ex)
    _apply_deltas(ad_m, load_lowrank_patch(S4_DIR / "mscn_tpcds_track_a.pt"))
    ho_m_cp, m_cand_ms = _warmed_predict(ad_m, ho_m_ex)
    ad_m.rollback()

    feat_a, ad_a = _load_alece_context(stats, sup_stmts, gd_stmts, device)
    ho_a_ex = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    ho_a_bp, a_base_ms = _warmed_predict(ad_a, ho_a_ex)
    _apply_deltas(ad_a, load_lowrank_patch(S4_DIR / "alece_tpcds_track_a.pt"))
    ho_a_cp, a_cand_ms = _warmed_predict(ad_a, ho_a_ex)
    ad_a.rollback()

    # 3B: Fit FactorizedSoftNullspaceSketch on PG 13.1 Native @ TPC-DS (ZERO neural weights!)
    sup_w2 = sorted(s for s, st in sup_stmts.items() if st.width >= 2)
    ho_w2 = sorted(s for s, st in ho_stmts.items() if st.width >= 2)
    gd_w2 = sorted(s for s, st in gd_stmts.items() if st.width >= 2)
    sup_pmap = dj_mod._build_parent_map(sup_roots)
    t_sk = perf_counter()
    sk_pg = fit_factorized_soft_nullspace_sketch(
        [parse_sql(s, stats.schema) for s in sup_w2],
        [float(np.log(max(1.0, sup_stmts[s].pg))) for s in sup_w2],
        [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sup_w2],
        [parse_sql(s, stats.schema) for s in gd_w2],
        [float(np.log(max(1.0, gd_stmts[s].pg))) for s in gd_w2],
        support_source_ids=[sup_pmap.get(s, s) for s in sup_w2],
        database="tpcds",
        config=LOCKED_FACTORIZED_CFG,
    )
    sk_fit_s = round(perf_counter() - t_sk, 3)
    sk_meta = save_factorized_sketch(out_dir / "pg_native_tpcds_factorized_trackb.json", sk_pg)

    def _apply_pg_sketch(stmts_d, w2_sqls):
        qs = [parse_sql(s, stats.schema) for s in w2_sqls]
        b_arr = np.array([float(stmts_d[s].pg) for s in w2_sqls], dtype=np.float64)
        ub_arr = np.array([float(stmts_d[s].upper) for s in w2_sqls], dtype=np.float64)
        ts = perf_counter()
        adj, hits = apply_factorized_sketch_cards(b_arr, qs, sk_pg, upper_bounds=ub_arr)
        ov_ms = (perf_counter() - ts) * 1000.0
        out_m = {s: float(st.pg) for s, st in stmts_d.items()}
        for s, v in zip(w2_sqls, adj.tolist(), strict=True):
            out_m[s] = float(v)
        return out_m, int(hits), float(ov_ms)

    pg_ho_base = {s: float(st.pg) for s, st in ho_stmts.items()}
    pg_gd_base = {s: float(st.pg) for s, st in gd_stmts.items()}
    pg_ho_cand, pg_ho_hits, pg_ho_ov_ms = _apply_pg_sketch(ho_stmts, ho_w2)
    pg_gd_cand, pg_gd_hits, _ = _apply_pg_sketch(gd_stmts, gd_w2)
    print(f"[PG Native/TPCDS Sketch] bytes={sk_meta['bytes']} ({sk_meta['bytes']/1024:.1f}KB) fit_s={sk_fit_s}s ho_hits={pg_ho_hits}/{len(ho_w2)} gd_hits={pg_gd_hits}", flush=True)

    pg_tb_out = {}
    ssd_out = {}
    started_t = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_p3.log"), "-w", "start").returncode == 0
        started_t = True

        # ---- First: Default PG 13.1 V7 evaluation of PG 13.1 Native + Factorized Track B @ TPC-DS ----
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            cache_pg = _ReplayCache(pg_digest(tpcds_client.deployment))
            m0, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", pg_ho_base, None, len(ho_roots), cache_pg, record_cache=True)
            gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", pg_gd_base, None, len(gd_roots), cache_pg, record_cache=True)
            base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])
            pg_tb_out["pg_native_baseline"] = _summarize_pg(m0["root"], m0["subquery"], 0, gd0["root"]["plan_regressions"], 500, 1.0)
            _print_sum("PG-Nat/TPCDS", "pg_native_baseline", pg_tb_out["pg_native_baseline"])

            mc, c_rows, c_items = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", pg_ho_base, pg_ho_cand, len(ho_roots), cache_pg, record_cache=False)
            gdc, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", pg_gd_base, pg_gd_cand, len(gd_roots), cache_pg, record_cache=False)
            r50 = float(gdc["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
            pg_tb_out["pg_native_factorized_b"] = _summarize_pg(
                mc["root"], mc["subquery"], sk_meta["bytes"], gdc["root"]["plan_regressions"], 500, r50,
                meta={"fit_s": sk_fit_s, "ho_hits": pg_ho_hits, "gd_touched": pg_gd_hits, "sketch_overhead_ms": round(pg_ho_ov_ms, 4)},
            )
            _print_sum("PG-Nat/TPCDS", "pg_native_factorized_b", pg_tb_out["pg_native_factorized_b"])
            if c_rows.get("root"):
                print("[ABBA PG-Native/TPCDS] Running full 240/240 3-col ABBA...", flush=True)
                pg_tb_out["paired_wallclock_timing"] = f5.run_paired_wallclock_timing(
                    tpcds_client, c_items["root"], c_rows["root"],
                    audit_jsonl_path=out_dir / "abba_pg_native_tpcds_factorized_b.jsonl",
                    include_unchanged=True,
                    base_inference_ms=0.0,
                    cand_inference_ms=0.0,
                    sketch_overhead_ms=pg_ho_ov_ms,
                )
                print(f"[ABBA PG-Native/TPCDS] 3-col={json.dumps(pg_tb_out['paired_wallclock_timing']['three_column_breakdown'])}", flush=True)

        # ---- Second: Separate read-only session with SSD random_page_cost=1.1 sensitivity ----
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as ssd_client:
            ssd_client.cursor.execute("SET random_page_cost = 1.1")
            ssd_client.cursor.execute("SHOW random_page_cost")
            rpc_val = str(ssd_client.cursor.fetchone()[0])
            assert rpc_val == "1.1", f"Failed to set session random_page_cost=1.1 (got {rpc_val})"
            print(f"[SSD Sensitivity] Session-level random_page_cost={rpc_val} verified (read-only, zero config change)", flush=True)

            ho_truth_full = {s: float(st.truth) for s, st in ho_stmts.items()}
            for mname, bp, cp, b_ms, c_ms in [
                ("mscn_track_a_ssd", ho_m_bp, ho_m_cp, m_base_ms, m_cand_ms),
                ("alece_track_a_ssd", ho_a_bp, ho_a_cp, a_base_ms, a_cand_ms),
                ("alece_truth_oracle_ssd", ho_a_bp, ho_truth_full, a_base_ms, 0.0),
            ]:
                bf = {s: bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                cf = {s: cp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                c_ssd = _ReplayCache(f"ssd-rpc1.1-{mname}")
                bbe._eval_pred_map_pg(ssd_client, ho_stmts, ho_roots, "holdout_test", bf, None, len(ho_roots), c_ssd, record_cache=True)
                ms, s_rows, s_items = bbe._eval_pred_map_pg(ssd_client, ho_stmts, ho_roots, "holdout_test", bf, cf, len(ho_roots), c_ssd, record_cache=False)
                print(f"[ABBA SSD] Running full 240/240 3-col ABBA for {mname} (random_page_cost=1.1)...", flush=True)
                ab_ssd = f5.run_paired_wallclock_timing(
                    ssd_client, s_items["root"], s_rows["root"],
                    audit_jsonl_path=out_dir / f"abba_ssd_{mname}.jsonl",
                    include_unchanged=True,
                    base_inference_ms=b_ms,
                    cand_inference_ms=c_ms,
                )
                ssd_out[mname] = {
                    "random_page_cost": rpc_val,
                    "summary": _summarize_pg(ms["root"], ms["subquery"], 0, None, None, None),
                    "timing": ab_ssd,
                }
                _print_sum("SSD/rpc=1.1", mname, ssd_out[mname]["summary"])
                print(f"[ABBA SSD] {mname} 3-col={json.dumps(ab_ssd['three_column_breakdown'])}", flush=True)
    finally:
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {
        "part": "part3_ssd_sensitivity_and_pg_tpcds_trackb",
        "pg_native_tpcds_factorized_trackb": pg_tb_out,
        "ssd_cost_calibration_sensitivity": ssd_out,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "part3_ssd_and_pg_tb_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[PART 3 DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("auto_cal", "baselines_abba", "ssd_and_pg_tb", "all"), default="all")
    p.add_argument("--out", type=Path, default=RUNTIME / "matrix-closure-r1")
    args = p.parse_args()

    sha_before = _file_sha256(CKPT_PRICE)
    assert sha_before == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch before eval"
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.part in ("auto_cal", "all"):
        run_part1_universal_auto_calibrate(args.out, device)
    if args.part in ("baselines_abba", "all"):
        run_part2_baselines_and_rival_abba(args.out, device)
    if args.part in ("ssd_and_pg_tb", "all"):
        run_part3_ssd_sensitivity_and_pg_tpcds_trackb(args.out, device)

    sha_after = _file_sha256(CKPT_PRICE)
    assert sha_after == WEIGHT_SHA, "official PRICE checkpoint SHA changed!"
    bbe._assert_all_pg_stopped()


if __name__ == "__main__":
    main()
