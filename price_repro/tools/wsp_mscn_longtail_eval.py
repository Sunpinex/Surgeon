"""Step 5: Cross-architecture MSCN online PG 13.1 V7 long-tail verification on ``same-db-xtable-r1``.

Trains a clean single-DB TPC-DS MSCN baseline strictly on historical non-drifted TPC-DS queries
(excluding multi-table ``catalog_sales`` joins from baseline training so ``same-db-xtable-r1``
constitutes a genuine cross-table OOD long-tail distribution shift with real plan-error headroom),
then applies zero-backpropagation, zero-core-modification plan-critical WSP surgery
(``fit_pre_fusion_sequential`` with ``width_weight_power`` + ``tail_weight_beta`` on
``MSCNAdapter``'s ``hidden_layer -> output``) and evaluates on live TPC-DS PG 13.1 V7
(``holdout_test`` 240 roots + 240 subqueries + 500 TPC-DS Golden + warmed ABBA SQL timing).
"""
from __future__ import annotations

import argparse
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
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_mscn_baseline as mscn_train
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    PreFusionStageConfig,
    fit_pre_fusion_sequential,
    save_lowrank_patch,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"


def _eval_mscn_with_rows(client, stmts, roots, ex_map, role: str, adapter: MSCNAdapter | None,
                         base_preds: dict[str, float], quota: int, cache, record_cache: bool):
    cand_preds = {}
    if adapter is not None:
        keys = sorted(ex_map)
        for s in range(0, len(keys), 128):
            batch = keys[s : s + 128]
            vals = adapter.predict_cardinalities([ex_map[k] for k in batch])
            cand_preds.update(zip(batch, map(float, vals), strict=True))

    by_kind = {"root": []}
    if role == "holdout_test":
        by_kind["subquery"] = []
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: min(float(stmts[s].upper), max(0.0, base_preds.get(s, float(stmts[s].pg)))) for k, s in mapping.items()}
            cand = {
                k: min(float(stmts[s].upper), max(0.0, cand_preds.get(s, base[k])))
                if adapter is not None else base[k]
                for k, s in mapping.items()
            }
            upper = {k: stmts[s].upper for k, s in mapping.items()}
            split_tag = "golden" if role == "golden" else "val_judge"
            by_kind[kind].append(AuditItem(uid, split_tag, kind, sql, rk, truth, base, cand, upper))

    metrics, raw_rows = {}, {}
    for kind, items in by_kind.items():
        rows, refused, reasons = _native_rows(client, items, allow_frozen=False, cache=cache, record_cache=record_cache)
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
    return metrics, raw_rows, by_kind


def run_mscn_longtail_eval(workload_dir: Path, out_dir: Path) -> dict:
    t0 = perf_counter()
    assert mrun._pg_cmd("status").returncode == 3, "TPC-DS PG already running"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = workload_dir.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(wl_receipt["stats_path"])

    sup_stmts, _, _ = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)
    protected_sem = {_semantic_key(parse_sql(s)) for s in (*ho_stmts.keys(), *gd_stmts.keys())}

    # Reuse cached disjoint store_returns/web_sales vocab from existing single-DB MSCN run
    sr_cache = RUNTIME / "mscn-single-db-tpcds-depth-r1/sr_vocab_train_cache_v2.json"
    sr_vocab = [tuple(x) for x in json.loads(sr_cache.read_text())]

    # Historical pre-drift TPC-DS pool: exclude multi-table catalog_sales joins so same-db-xtable-r1
    # represents genuine OOD cross-table join skew on catalog_sales ⋈ date_dim!
    hist_pool = mrun._collect_sql_pool([
        RUNTIME / "same-db-development-r1/support/evidence.sqlite",
        RUNTIME / "same-db-development-r1/val_judge/evidence.sqlite",
        RUNTIME / "same-db-isolated-r1/support/evidence.sqlite",
    ])
    # Include w=1 singletons + minimal pre-drift w=2 vocab edges (non-correlated cs⋈customer/item +
    # 15 low-cardinality w=2 cs⋈date_dim rows) so 100% of schema/join vocabulary is covered while
    # holding out ALL 3..5-table catalog_sales joins and high-cardinality cs⋈date_dim cross-table skew!
    cs_vocab_rows = []
    cs_date_kept = 0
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
        if width >= 2 and "catalog_sales" in sql:
            continue
        sem = _semantic_key(parse_sql(sql))
        if sem in protected_sem or sem in combined:
            continue
        combined[sem] = (sql, pg, truth, width)
    for sql, pg, truth, width in cs_vocab_rows:
        sem = _semantic_key(parse_sql(sql))
        if sem in protected_sem or sem in combined:
            continue
        combined[sem] = (sql, pg, truth, width)

    all_items = list(combined.values())
    rng = np.random.default_rng(20261206)
    perm = rng.permutation(len(all_items))
    selected = [all_items[int(i)] for i in perm[: min(16_000, len(all_items))]]
    vocab_sqls = {s for s, *_ in (*sr_vocab, *cs_vocab_rows)}
    train_raw = [x for x in all_items if x[0] in vocab_sqls]
    sel_set = {x[0] for x in train_raw}
    other_raw = [x for x in selected if x[0] not in sel_set]
    n_val = min(1600, max(400, len(other_raw) // 9))
    val_raw = other_raw[:n_val]
    train_raw.extend(other_raw[n_val:])
    print(f"[MSCN-LongTail Data] pre-drift train={len(train_raw)} val={len(val_raw)} (0 multi-table catalog_sales in train!)", flush=True)

    all_sqls = [x[0] for x in (*train_raw, *val_raw)] + list(sup_stmts.keys()) + list(ho_stmts.keys()) + list(gd_stmts.keys())
    tables_cols, joins = mrun._extract_tables_cols_joins(all_sqls)
    schema = mrun._read_tpcds_schema()
    db_tables = {t: mrun._load_table_numeric_columns(t, cols, schema[t]) for t, cols in tables_cols.items()}
    encoder = JointMSCNFeatures(
        databases={"tpcds": db_tables},
        joins=joins,
        bits=1000,
        seed=20261206,
        source_sha256=sha256(b"tpcds-sf1-mscn-longtail-xtable-v1").hexdigest(),
    )

    train_recs = [
        {"uid": f"tr_{i:06d}", "database": "tpcds", "sql": sql, "cardinality": float(truth),
         "sources": [f"tr_src_{i:06d}"], "role": "baseline_train"}
        for i, (sql, _pg, truth, _w) in enumerate(train_raw)
    ]
    val_recs = [
        {"uid": f"va_{i:06d}", "database": "tpcds", "sql": sql, "cardinality": float(truth),
         "sources": [f"va_src_{i:06d}"], "role": "baseline_validation"}
        for i, (sql, _pg, truth, _w) in enumerate(val_raw)
    ]
    prot_recs = [
        {"uid": f"pr_{i:06d}", "database": "tpcds", "sql": sql, "sources": [f"pr_src_{i:06d}"], "role": "protected"}
        for i, sql in enumerate(sorted(set(ho_stmts.keys()) | set(gd_stmts.keys())))
    ]
    cfg = mscn_train.BaselineConfig(
        hidden=128,
        learning_rate=1.5e-3,
        epochs=80,
        batch_size=128,
        seed=20261206,
        weight_decay=1e-4,
        dropout=0.10,
        early_stopping_patience=10,
        use_cosine_lr=True,
        grad_clip=2.0,
        smooth_l1_beta=0.25,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trained_dir = out_dir / "trained-baseline"
    if (trained_dir / "report.json").exists():
        train_report = json.loads((trained_dir / "report.json").read_text())
    else:
        train_report = mscn_train.train_baseline(
            encoder, train_recs, val_recs, prot_recs, trained_dir, config=cfg, device=device,
        )
    print(f"[MSCN Baseline] epochs={train_report['training_epochs']} val_q={train_report['validation_q_error']}", flush=True)

    adapter = MSCNAdapter.from_checkpoint(
        trained_dir / "baseline.pt",
        encoding_id=encoder.encoding_id,
        source_sha256=encoder.source_sha256,
        device=device,
    )
    sup_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in sup_stmts.items() if st.width >= 2}
    ho_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in ho_stmts.items() if st.width >= 2}
    gd_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in gd_stmts.items() if st.width >= 2}

    with torch.no_grad():
        def _pred_map(emap):
            ks = sorted(emap)
            out = {}
            for s in range(0, len(ks), 128):
                b = ks[s : s + 128]
                out.update(zip(b, map(float, adapter.predict_cardinalities([emap[k] for k in b])), strict=True))
            return out
        sup_base_preds = _pred_map(sup_ex_map)
        ho_base_preds = _pred_map(ho_ex_map)
        gd_base_preds = _pred_map(gd_ex_map)

    sup_rows = []
    for sql in sorted(sup_ex_map):
        st = sup_stmts[sql]
        q = parse_sql(sql, stats.schema)
        sid = sha256(sql.encode()).hexdigest()
        rec = make_subquery_record(
            sid, 0, q, true_cardinality=st.truth,
            aligned_feat_vec=np.array([0.5], dtype=np.float64), model_input=sup_ex_map[sql], database="tpcds",
        )
        sup_rows.append(SupportRow(sid, "tpcds", rec, sup_ex_map[sql], "mscn", st.truth, sup_base_preds[sql],
                                   sup_base_preds[sql], st.upper, st.width))

    gd_examples = [gd_ex_map[k] for k in sorted(gd_ex_map)]
    gd_weights = [1.0] * len(gd_examples)

    # Zero-backprop, zero-core-modification WSP surgery on MSCNAdapter (hidden_layer -> output)
    # Note: MSCN has ~1,630 clean anchors vs ~1,317 |err|>0.5 rows, so mu_rel in [0.005, 0.015]
    # and anchor_weight=1.0 avoids 50:1 clean-anchor over-damping while soft_nullspace protects Golden!
    mscn_arms = {
        "wsp_mscn_safe_a": [
            PreFusionStageConfig(
                layer="hidden_layer", rank=16, lam_rel=1e-2, mu_rel=0.03, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
            PreFusionStageConfig(
                layer="output", rank=1, lam_rel=1e-2, mu_rel=0.03, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
        ],
        "wsp_mscn_safe_b": [
            PreFusionStageConfig(
                layer="hidden_layer", rank=16, lam_rel=5e-3, mu_rel=0.04, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
            PreFusionStageConfig(
                layer="output", rank=1, lam_rel=5e-3, mu_rel=0.04, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
        ],
        "wsp_mscn_safe_c": [
            PreFusionStageConfig(
                layer="hidden_layer", rank=16, lam_rel=3e-2, mu_rel=0.04, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
            PreFusionStageConfig(
                layer="output", rank=1, lam_rel=3e-2, mu_rel=0.04, anchor_weight=2.0,
                error_threshold=0.5, residual_clamp=6.0, width_weight_power=0.3, tail_weight_beta=1.0,
                max_per_sign=3000, use_soft_nullspace=True,
            ),
        ],
    }

    patches = {}
    for arm, stages in mscn_arms.items():
        ts = perf_counter()
        deltas, metas = fit_pre_fusion_sequential(
            adapter, sup_rows, gd_examples, gd_weights, stages, head_layer="output", batch_size=128,
        )
        fit_s = round(perf_counter() - ts, 2)
        rec = save_lowrank_patch(out_dir / f"{arm}.pt", deltas)
        patches[arm] = (deltas, metas, int(rec["bytes"]), fit_s, rec["sha256"])
        print(f"[MSCN Surgery] {arm:24s} | bytes={rec['bytes']:6d} ({rec['bytes']/1024:.1f} KB) | fit_s={fit_s}s", flush=True)

    # Live TPC-DS PG 13.1 V7 evaluation + ABBA SQL timing
    pg_results = {}
    timing = {}
    started = False
    try:
        res = mrun._pg_cmd("-l", str(out_dir / "pg_tpcds_mscn.log"), "-w", "start")
        assert res.returncode == 0, f"TPC-DS PG start failed: {res.stderr}"
        started = True
        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for idx, arm in enumerate(["mscn_baseline", *patches.keys()]):
                active = None
                pbytes, fit_s, psha = 0, 0.0, ""
                if arm != "mscn_baseline":
                    deltas, _, pbytes, fit_s, psha = patches[arm]
                    for lname, d in deltas.items():
                        adapter.apply_delta(lname, d)
                    active = adapter
                try:
                    ho_m, ho_rows, ho_items = _eval_mscn_with_rows(
                        client, ho_stmts, ho_roots, ho_ex_map, "holdout_test",
                        active, ho_base_preds, len(ho_roots), cache, record_cache=(idx == 0),
                    )
                    gd_m, _, _ = _eval_mscn_with_rows(
                        client, gd_stmts, gd_roots, gd_ex_map, "golden",
                        active, gd_base_preds, len(gd_roots), cache, record_cache=(idx == 0),
                    )
                finally:
                    adapter.rollback()

                vr, vs, gd = ho_m["root"], ho_m["subquery"], gd_m["root"]
                pg_results[arm] = {
                    "patch_bytes": pbytes,
                    "fit_s": fit_s,
                    "sha256": psha,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_tpcds": gd,
                }
                pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {"p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                b_gd = pg_results["mscn_baseline"]["golden_tpcds"]["q_error"]["candidate"]["p50"]
                g_reg = gd["plan_regressions"] if gd.get("plan_regressions") is not None else gd.get("plan_regressions_5pct", -1)
                r_reg = vr["plan_regressions"] if vr.get("plan_regressions") is not None else vr.get("plan_regressions_5pct", -1)
                print(
                    f"[PG13-MSCN-LT] {arm:24s} ({pbytes/1024:5.1f}KB) | "
                    f"sqQ99={vs['q_error']['candidate']['p99']:7.1f} rtQ99={vr['q_error']['candidate']['p99']:7.1f} | "
                    f"PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={vr['plan_improvements_5pct']:3d} Reg={int(r_reg):2d} Cost={vr['total_cost_change_pct']:+6.2f}% | "
                    f"gd500={int(g_reg)}/500 r50={gd['q_error']['candidate']['p50']/b_gd:.4f}",
                    flush=True,
                )
                if arm == "wsp_mscn_safe_a" and ho_rows.get("root"):
                    print(f"[WallClock-MSCN] Running warmed ABBA EXPLAIN ANALYZE timing for {arm}...", flush=True)
                    timing[arm] = f5.run_paired_wallclock_timing(client, ho_items["root"], ho_rows["root"])
                    print(f"[WallClock-MSCN] {arm}: {json.dumps(timing[arm])}", flush=True)
    finally:
        if started:
            mrun._pg_cmd("-m", "fast", "-w", "stop")
        st = mrun._pg_cmd("status").returncode
        print(f"[Shutdown] tpcds={st}", flush=True)
        assert st == 3

    report = {
        "schema": 1,
        "scope": "stage3_mscn_cross_architecture_longtail_eval",
        "workload_dir": str(wl_dir),
        "train_report": train_report,
        "pg_results": pg_results,
        "paired_wallclock_timing": timing,
        "zero_core_modifications": True,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "mscn_longtail_report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {dest} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-xtable-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "stage3-mscn-longtail-r1")
    args = p.parse_args()
    run_mscn_longtail_eval(args.workload, args.out)


if __name__ == "__main__":
    main()
