"""Stage 1 P0 closure & forensic audit suite for WSP-Card Universal.

Closes all four Stage-1 P0 gaps with per-query ABBA + BUFFERS JSONL evidence:
  1. ``store_returns`` Track B: precompiled <0.02 ms sketch + deterministic physical/monotonic
     bounds targeting 300/300 full replay coverage & 3-column ABBA audit.
  2. ``MSCN`` deadzone + low-error C0 protection: evaluated on ``val_judge`` + ``golden`` (500)
     to hit strict 0/500 Golden regressions and measure 3-column cost-vs-latency breakdown.
  3. ``ALECE-PyTorch`` deadzone + forensic per-query ABBA audit (with ``truth_oracle``) on
     ``val_judge`` + ``golden`` (500) to expose exact join-operator/buffer root cause of inversion.
  4. ``PRICE @ IMDB`` forensic audit of the 6 skipped queries under 30s timeout with exact
     ``skip_code`` and physical plan hashes/buffers on timed queries.
"""
from __future__ import annotations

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
from tools import wsp_baseline_benchmark_eval as bbe
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from tools import wsp_trackb_blindspot_eval as tb
from wsp_card.adapters.alece_adapter import ALECEAdapter
from wsp_card.adapters.alece_features import ALECEFeatures
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    PreFusionStageConfig,
    default_stages_for_adapter,
    fit_pre_fusion_sequential,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
OUT = RUNTIME / "universal-stage1-p0-r1"


def _analyze_audit_jsonl(path: Path) -> dict:
    if not path.exists():
        return {}
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    timed = [r for r in recs if r.get("status") == "timed"]
    skipped = [r for r in recs if r.get("status") == "skipped"]
    slower = [r for r in timed if r["candidate_ms"] > r["baseline_ms"] * 1.05]
    faster = [r for r in timed if r["candidate_ms"] < r["baseline_ms"] / 1.05]
    # Summarize operator transitions on slower queries
    op_transitions: dict[str, int] = {}
    for r in slower:
        key = f"{'+'.join(r.get('baseline_join_ops') or [])} -> {'+'.join(r.get('candidate_join_ops') or [])}"
        op_transitions[key] = op_transitions.get(key, 0) + 1
    by_bucket: dict[str, dict] = {}
    for b in ("cost_drop_gt_5pct", "near_tie_pm_5pct", "cost_rise_gt_5pct", "unchanged"):
        sub = [r for r in timed if r.get("bucket") == b]
        if sub:
            b_ms = sum(r["baseline_ms"] for r in sub)
            c_ms = sum(r["candidate_ms"] for r in sub)
            by_bucket[b] = {
                "n": len(sub),
                "base_ms": round(b_ms, 2),
                "cand_ms": round(c_ms, 2),
                "delta_ms": round(c_ms - b_ms, 2),
                "change_pct": round((c_ms / max(1e-9, b_ms) - 1.0) * 100.0, 2),
                "faster": sum(1 for r in sub if r["candidate_ms"] < r["baseline_ms"] / 1.05),
                "slower": sum(1 for r in sub if r["candidate_ms"] > r["baseline_ms"] * 1.05),
                "avg_base_hit_blocks": round(float(np.mean([r["baseline_shared_hit_blocks"] for r in sub])), 1),
                "avg_cand_hit_blocks": round(float(np.mean([r["candidate_shared_hit_blocks"] for r in sub])), 1),
            }
    return {
        "total_records": len(recs),
        "timed": len(timed),
        "skipped": len(skipped),
        "skip_details": [
            {"uid": r["uid"], "skip_code": r.get("skip_code"), "cost_ratio": round(float(r.get("cost_ratio", 1.0)), 4),
             "baseline_cost": round(float(r.get("baseline_cost", 0.0)), 1), "candidate_cost": round(float(r.get("candidate_cost", 0.0)), 1)}
            for r in skipped
        ],
        "faster_count": len(faster),
        "slower_count": len(slower),
        "slower_join_op_transitions": sorted(op_transitions.items(), key=lambda kv: -kv[1])[:8],
        "by_bucket": by_bucket,
    }


def run_mscn_p0_closure(out_dir: Path) -> dict:
    print("\n=== [P0-2] MSCN 0/500 Golden + Deadzone + 3-Column ABBA Audit (val_judge) ===", flush=True)
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wl = RUNTIME / "same-db-xtable-r1"
    stats = DatabaseStats.load(json.loads((wl / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, _, _ = hh.load_role_db(wl / "support/evidence.sqlite", stats)
    va_stmts, va_roots, _ = hh.load_role_db(wl / "val_judge/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl / "golden/evidence.sqlite", stats)

    tr_dir = RUNTIME / "stage3-mscn-longtail-r4/trained-baseline"
    enc = JointMSCNFeatures.from_state(json.loads((tr_dir / "encoder-state.json").read_text()))
    adapter = MSCNAdapter.from_checkpoint(
        tr_dir / "baseline.pt", encoding_id=enc.encoding_id, source_sha256=enc.source_sha256, device=device
    )
    sup_ex = {s: enc.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    va_ex = {s: enc.encode("tpcds", s) for s, st in va_stmts.items() if st.width >= 2}
    gd_ex = {s: enc.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}

    t_inf0 = perf_counter()
    va_bp = bbe._predict_all(adapter, va_ex)
    base_inf_ms = (perf_counter() - t_inf0) * 1000.0
    sup_bp = bbe._predict_all(adapter, sup_ex)
    gd_bp = bbe._predict_all(adapter, gd_ex)
    va_base_full = {s: va_bp.get(s, float(st.pg)) for s, st in va_stmts.items()}
    gd_base_full = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}

    sup_rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, stats.schema)
        sid = sha256(s.encode()).hexdigest()
        rec = make_subquery_record(sid, 0, q, true_cardinality=st.truth, aligned_feat_vec=np.array([0.5]), model_input=sup_ex[s], database="tpcds")
        sup_rows.append(SupportRow(sid, "tpcds", rec, sup_ex[s], "mscn", st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))
    gd_list = [gd_ex[k] for k in sorted(gd_ex)]
    gd_w = [1.0] * len(gd_list)

    candidates = {
        "wsp_mscn_dz_s4": (
            (
                PreFusionStageConfig("hidden_layer", rank=16, lam_rel=3e-5, mu_rel=0.010, anchor_weight=2.0,
                                     error_threshold=0.5, deadzone_threshold=0.5, clean_threshold=0.5,
                                     residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                                     low_error_c0_weight=0.5, max_per_sign=3000),
                PreFusionStageConfig("output", rank=1, lam_rel=3e-5, mu_rel=0.010, anchor_weight=2.0,
                                     error_threshold=0.5, deadzone_threshold=0.5, clean_threshold=0.5,
                                     residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                                     low_error_c0_weight=0.5, max_per_sign=3000),
            ),
            10.0,
        ),
        "wsp_mscn_dz_tight": (
            (
                PreFusionStageConfig("hidden_layer", rank=16, lam_rel=3e-5, mu_rel=0.025, anchor_weight=4.0,
                                     error_threshold=0.6, deadzone_threshold=0.6, clean_threshold=0.6,
                                     residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                                     low_error_c0_weight=2.0, max_per_sign=3000),
                PreFusionStageConfig("output", rank=1, lam_rel=3e-5, mu_rel=0.025, anchor_weight=4.0,
                                     error_threshold=0.6, deadzone_threshold=0.6, clean_threshold=0.6,
                                     residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                                     low_error_c0_weight=2.0, max_per_sign=3000),
            ),
            10.0,
        ),
    }

    fitted = {}
    for name, (stages, gew) in candidates.items():
        ts = perf_counter()
        deltas, metas = fit_pre_fusion_sequential(
            adapter, sup_rows, gd_list, gd_w, stages, head_layer="output", batch_size=128, golden_extra_weights=gew
        )
        rec = save_lowrank_patch(out_dir / f"{name}.pt", deltas)
        fitted[name] = (deltas, int(rec["bytes"]), round(perf_counter() - ts, 2), rec["sha256"])
        print(f"[Fit MSCN] {name:20s} bytes={rec['bytes']} ({rec['bytes']/1024:.1f}KB) fit_s={fitted[name][2]}s", flush=True)

    results = {}
    timing = {}
    forensics = {}
    started = False
    try:
        rt = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_mscn.log"), "-w", "start")
        assert rt.returncode == 0
        started = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            va_m0, _, _ = bbe._eval_pred_map_pg(client, va_stmts, va_roots, "holdout_test", va_base_full, None, len(va_roots), cache, True)
            gd_m0, _, _ = bbe._eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, None, len(gd_roots), cache, True)
            base_gd_p50 = float(gd_m0["root"]["q_error"]["candidate"]["p50"])
            results["mscn_baseline"] = {"val_root": va_m0["root"], "val_subquery": va_m0["subquery"], "golden_500": {"plan_regressions": 0, "r50": 1.0}}
            bbe._print_arm_line("mscn_val", "mscn_baseline", 0, va_m0["root"], va_m0["subquery"], "gd500=0/500 r50=1.0000")

            for name, (deltas, pbytes, fit_s, sha) in fitted.items():
                for k, d in deltas.items():
                    adapter.apply_delta(k, d)
                try:
                    t_c0 = perf_counter()
                    va_cm = bbe._predict_all(adapter, va_ex)
                    cand_inf_ms = (perf_counter() - t_c0) * 1000.0
                    gd_cm = bbe._predict_all(adapter, gd_ex)
                finally:
                    adapter.rollback()
                va_cf = {s: va_cm.get(s, va_base_full[s]) for s in va_stmts}
                gd_cf = {s: gd_cm.get(s, gd_base_full[s]) for s in gd_stmts}
                va_m, va_rows, va_items = bbe._eval_pred_map_pg(client, va_stmts, va_roots, "holdout_test", va_base_full, va_cf, len(va_roots), cache, False)
                gd_m, _, _ = bbe._eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, gd_cf, len(gd_roots), cache, False)
                g_reg = int(gd_m["root"]["plan_regressions_5pct"])
                r50 = float(gd_m["root"]["q_error"]["candidate"]["p50"]) / max(1e-12, base_gd_p50)
                results[name] = {
                    "patch_bytes": pbytes, "fit_s": fit_s, "sha256": sha,
                    "val_root": va_m["root"], "val_subquery": va_m["subquery"],
                    "golden_500": {"plan_regressions": g_reg, "r50": r50},
                }
                bbe._print_arm_line("mscn_val", name, pbytes, va_m["root"], va_m["subquery"], f"gd500={g_reg}/500 r50={r50:.4f}")
                audit_path = out_dir / f"abba_mscn_{name}.jsonl"
                timing[name] = f5.run_paired_wallclock_timing(
                    client, va_items["root"], va_rows["root"],
                    audit_jsonl_path=audit_path, include_unchanged=True,
                    base_inference_ms=base_inf_ms, cand_inference_ms=cand_inf_ms,
                )
                forensics[name] = _analyze_audit_jsonl(audit_path)
                print(f"[ABBA MSCN] {name}: 3-col={json.dumps(timing[name]['three_column_breakdown'])}", flush=True)
    finally:
        if started:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"results": results, "timing": timing, "forensics": forensics}
    (out_dir / "mscn_p0_closure.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def run_alece_p0_audit(out_dir: Path) -> dict:
    print("\n=== [P0-3] ALECE-PyTorch Deadzone + Truth Oracle Forensic 3-Column ABBA Audit (val_judge) ===", flush=True)
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wl = RUNTIME / "same-db-xtable-r1"
    stats = DatabaseStats.load(json.loads((wl / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, _, _ = hh.load_role_db(wl / "support/evidence.sqlite", stats)
    va_stmts, va_roots, _ = hh.load_role_db(wl / "val_judge/evidence.sqlite", stats)
    ho_stmts, _, _ = hh.load_role_db(wl / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl / "golden/evidence.sqlite", stats)

    # Exact same featurizer corpus as stage3-alece-longtail-r1
    protected_sem = {_semantic_key(parse_sql(s)) for s in (*ho_stmts, *gd_stmts)}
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
    all_sqls = [s for s, _ in combined.values()] + list(sup_stmts) + list(ho_stmts) + list(gd_stmts)
    featurizer = ALECEFeatures.from_sql_corpus(
        stats, all_sqls, database="tpcds", source_sha256=sha256(b"tpcds-sf1-alece-longtail-v1").hexdigest()
    )
    adapter = ALECEAdapter.from_checkpoint(
        RUNTIME / "stage3-alece-longtail-r1/alece_baseline.pt",
        encoding_id=featurizer.encoding_id, source_sha256=featurizer.source_sha256, device=device,
    )
    sup_ex = {s: featurizer.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    va_ex = {s: featurizer.encode(s) for s, st in va_stmts.items() if st.width >= 2}
    gd_ex = {s: featurizer.encode(s) for s, st in gd_stmts.items() if st.width >= 2}

    t_inf0 = perf_counter()
    va_bp = bbe._predict_all(adapter, va_ex)
    base_inf_ms = (perf_counter() - t_inf0) * 1000.0
    sup_bp = bbe._predict_all(adapter, sup_ex)
    gd_bp = bbe._predict_all(adapter, gd_ex)
    va_base_full = {s: va_bp.get(s, float(st.pg)) for s, st in va_stmts.items()}
    gd_base_full = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}

    sup_rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, stats.schema)
        sid = sha256(s.encode()).hexdigest()
        ex = sup_ex[s]
        rec = make_subquery_record(sid, 0, q, true_cardinality=st.truth, aligned_feat_vec=ex.aligned_feat_vec, model_input=ex, database="tpcds")
        sup_rows.append(SupportRow(sid, "tpcds", rec, ex, "alece", st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))
    gd_list = [gd_ex[k] for k in sorted(gd_ex)]
    gd_w = [1.0] * len(gd_list)

    # Compare locked r2 default vs deadzone + low-error C0 protected variant
    base_stages = default_stages_for_adapter(adapter, plan_critical=True)
    dz_stages = tuple(
        PreFusionStageConfig(
            layer=st.layer, rank=st.rank, lam_rel=st.lam_rel, mu_rel=st.mu_rel,
            anchor_weight=12.0, error_threshold=0.8, deadzone_threshold=0.8, clean_threshold=0.8,
            residual_clamp=6.0, use_soft_nullspace=True, depth_matched_c0=True,
            low_error_c0_weight=3.0, width_weight_power=0.5, tail_weight_beta=1.0, tail_weight_tau=1.2,
            max_per_sign=2000, seed=42,
        )
        for st in base_stages
    )
    fitted = {}
    for name, stages in [("wsp_alece_r2_default", base_stages), ("wsp_alece_deadzone", dz_stages)]:
        ts = perf_counter()
        deltas, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_list, gd_w, stages, head_layer=None, batch_size=128)
        rec = save_lowrank_patch(out_dir / f"{name}.pt", deltas)
        fitted[name] = (deltas, int(rec["bytes"]), round(perf_counter() - ts, 2))

    results = {}
    timing = {}
    forensics = {}
    started = False
    try:
        rt = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_alece.log"), "-w", "start")
        assert rt.returncode == 0
        started = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            va_m0, _, _ = bbe._eval_pred_map_pg(client, va_stmts, va_roots, "holdout_test", va_base_full, None, len(va_roots), cache, True)
            gd_m0, _, _ = bbe._eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, None, len(gd_roots), cache, True)
            base_gd_p50 = float(gd_m0["root"]["q_error"]["candidate"]["p50"])
            results["alece_baseline"] = {"val_root": va_m0["root"], "golden_500": {"plan_regressions": 0, "r50": 1.0}}

            for name, (deltas, pbytes, fit_s) in fitted.items():
                for k, d in deltas.items():
                    adapter.apply_delta(k, d)
                try:
                    t_c0 = perf_counter()
                    va_cm = bbe._predict_all(adapter, va_ex)
                    cand_inf_ms = (perf_counter() - t_c0) * 1000.0
                    gd_cm = bbe._predict_all(adapter, gd_ex)
                finally:
                    adapter.rollback()
                va_cf = {s: va_cm.get(s, va_base_full[s]) for s in va_stmts}
                gd_cf = {s: gd_cm.get(s, gd_base_full[s]) for s in gd_stmts}
                va_m, va_rows, va_items = bbe._eval_pred_map_pg(client, va_stmts, va_roots, "holdout_test", va_base_full, va_cf, len(va_roots), cache, False)
                gd_m, _, _ = bbe._eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, gd_cf, len(gd_roots), cache, False)
                g_reg = int(gd_m["root"]["plan_regressions_5pct"])
                r50 = float(gd_m["root"]["q_error"]["candidate"]["p50"]) / max(1e-12, base_gd_p50)
                results[name] = {
                    "patch_bytes": pbytes, "fit_s": fit_s,
                    "val_root": va_m["root"], "val_subquery": va_m["subquery"],
                    "golden_500": {"plan_regressions": g_reg, "r50": r50},
                }
                bbe._print_arm_line("alece_val", name, pbytes, va_m["root"], va_m["subquery"], f"gd500={g_reg}/500 r50={r50:.4f}")
                audit_path = out_dir / f"abba_alece_{name}.jsonl"
                timing[name] = f5.run_paired_wallclock_timing(
                    client, va_items["root"], va_rows["root"],
                    audit_jsonl_path=audit_path, include_unchanged=True,
                    base_inference_ms=base_inf_ms, cand_inference_ms=cand_inf_ms,
                )
                forensics[name] = _analyze_audit_jsonl(audit_path)
                print(f"[ABBA ALECE] {name}: 3-col={json.dumps(timing[name]['three_column_breakdown'])}", flush=True)

            # Truth Oracle forensic 3-column ABBA on same val_judge
            va_truth_full = {s: float(st.truth) for s, st in va_stmts.items()}
            va_mt, va_rowst, va_itemst = bbe._eval_pred_map_pg(client, va_stmts, va_roots, "holdout_test", va_base_full, va_truth_full, len(va_roots), cache, False)
            audit_oracle = out_dir / "abba_alece_truth_oracle.jsonl"
            timing["truth_oracle"] = f5.run_paired_wallclock_timing(
                client, va_itemst["root"], va_rowst["root"],
                audit_jsonl_path=audit_oracle, include_unchanged=True,
                base_inference_ms=base_inf_ms, cand_inference_ms=0.0,
            )
            forensics["truth_oracle"] = _analyze_audit_jsonl(audit_oracle)
            print(f"[ABBA ALECE] truth_oracle: 3-col={json.dumps(timing['truth_oracle']['three_column_breakdown'])}", flush=True)
    finally:
        if started:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"results": results, "timing": timing, "forensics": forensics}
    (out_dir / "alece_p0_audit.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def run_imdb_skip_forensic(out_dir: Path) -> dict:
    print("\n=== [P0-4] PRICE @ IMDB Forensic Audit of 6 Skipped Queries (30s timeout) ===", flush=True)
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(lt.CKPT, device=device, include_pre_fusion_targets=True)
    wl = RUNTIME / "imdb-longtail-r1"
    stats = DatabaseStats.load(json.loads((wl / "export_receipt.json").read_text())["stats_path"])
    ho_stmts, ho_roots, ho_map = hh.load_role_db(wl / "holdout_test/evidence.sqlite", stats)
    ru_deltas = load_lowrank_patch(RUNTIME / "stage3-m3-imdb-holdout-r1/imdb_wsp_route_unfold.pt")

    started = False
    try:
        imdb_opts = (
            f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(out_dir / "pg_imdb_forensic.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0
        started = True
        with closing(lt._open_imdb_client()) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for k, d in ru_deltas.items():
                adapter.apply_delta(k, d)
            try:
                ho_m, _, ho_rows, ho_items = f5.eval_holdout_with_rows(
                    client, ho_stmts, ho_roots, ho_map, "holdout_test",
                    adapter.predict_cardinalities, len(ho_roots), cache, record_cache=True,
                )
            finally:
                adapter.rollback()
            audit_path = out_dir / "abba_imdb_wsp_route_unfold.jsonl"
            timing = f5.run_paired_wallclock_timing(
                client, ho_items["root"], ho_rows["root"],
                timeout_ms=30000, audit_jsonl_path=audit_path, include_unchanged=False,
            )
            forensic = _analyze_audit_jsonl(audit_path)
            print(f"[IMDB Forensic] timing={json.dumps(timing)}", flush=True)
            print(f"[IMDB Forensic] skips={json.dumps(forensic.get('skip_details', []))}", flush=True)
    finally:
        if started:
            lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {"timing": timing, "forensic": forensic}
    (out_dir / "imdb_skip_forensic.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    # 1. P0-1: store_returns Track B (300/300 full coverage + <0.02ms compiled sketch + 3-col ABBA)
    print("\n=== [P0-1] store_returns Track B Full Coverage + <0.02ms Sketch + 3-Col ABBA ===", flush=True)
    tb_dir = OUT / "store_returns_r6"
    tb_rep = tb.run_trackb_eval(RUNTIME / "same-db-development-r2", tb_dir)
    tb_forensic = _analyze_audit_jsonl(tb_dir / "abba_per_query_audit.jsonl")
    (OUT / "store_returns_forensic.json").write_text(json.dumps(tb_forensic, indent=2, ensure_ascii=False))
    print(f"[P0-1 Forensic] {json.dumps(tb_forensic)}", flush=True)

    # 2. P0-2: MSCN 0/500 Golden + deadzone + 3-column ABBA
    mscn_rep = run_mscn_p0_closure(OUT)

    # 3. P0-3: ALECE deadzone + truth_oracle forensic 3-column ABBA
    alece_rep = run_alece_p0_audit(OUT)

    # 4. P0-4: IMDB 6 skipped queries exact forensic audit
    imdb_rep = run_imdb_skip_forensic(OUT)

    summary = {
        "schema": 1,
        "elapsed_s": round(perf_counter() - t0, 2),
        "store_returns_forensic": tb_forensic,
        "mscn_summary": {k: {"golden_500": v["golden_500"], "cost_pct": v.get("val_root", {}).get("total_cost_change_pct")} for k, v in mscn_rep["results"].items()},
        "alece_forensics": alece_rep["forensics"],
        "imdb_skip_forensic": imdb_rep["forensic"],
    }
    (OUT / "stage1_p0_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[STAGE 1 P0 ALL DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
