"""Stage 3 Track B live PG 13.1 V7 evaluation on real Q99=6,257 collision blindspot (store_returns).

Strictly separates:
  - ``price``: unmodified official PRICE baseline
  - ``track_a_wsp``: pure in-model static ΔW (honestly detects INPUT_FEATURE_BLINDSPOT III > 0.25 -> 0 edits)
  - ``track_ab_sketch``: Track A + zero-backprop isolated <20 KB 2nd-order SQL predicate Ridge sketch
    (wsp_card.core.blindspot_sketch), leaving all 700 Golden anchors with exact 0.0 perturbation.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.blindspot_sketch import (
    SketchFitConfig,
    apply_blindspot_sketch_cards,
    fit_blindspot_sketch,
)
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import summarize_subgraph_pathology
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def _eval_split_with_sql_predictor(client, stmts, roots, sql_predictor, quota: int, cache, record_cache: bool):
    by_kind = {"root": [], "subquery": []}
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: stmts[s].baseline for k, s in mapping.items()}
            if sql_predictor is None:
                cand = dict(base)
            else:
                cand = {
                    k: min(float(stmts[s].upper), max(0.0, float(sql_predictor(s, stmts[s].baseline))))
                    for k, s in mapping.items()
                }
            upper = {k: stmts[s].upper for k, s in mapping.items()}
            by_kind[kind].append(AuditItem(uid, "val_judge", kind, sql, rk, truth, base, cand, upper))

    metrics = {}
    raw_rows = {}
    for kind, items in by_kind.items():
        if not items:
            continue
        rows, refused, reasons = _native_rows(client, items, allow_frozen=False, cache=cache, record_cache=record_cache)
        out = _native_metrics(items, rows, len(items), refused, reasons)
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


@torch.no_grad()
def run_trackb_eval(
    source_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261206,
    support_n: int = 300,
) -> dict:
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    assert sha256(CKPT.read_bytes()).hexdigest() == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = json.loads((source_dir / "registration.json").read_text())
    stats = DatabaseStats.load(reg["statistics"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    # Load all 600 store_returns roots from same-db-development-r2/val_judge and split cleanly 50/50
    all_stmts, all_roots, all_map = hh.load_role_db(source_dir / "val_judge/evidence.sqlite", stats)
    idx_order = list(range(len(all_roots)))
    random.Random(seed).shuffle(idx_order)
    sup_roots = [all_roots[i] for i in sorted(idx_order[:support_n])]
    ho_roots = [all_roots[i] for i in sorted(idx_order[support_n:])]

    def _collect_stmts(roots_subset):
        sqls = set()
        for _ord, _uid, _rs, _cs, d1, d2 in roots_subset:
            for raw in (d1, d2):
                if raw is None:
                    continue
                _, mp = json.loads(raw)
                sqls.update(mp.values())
        return {s: all_stmts[s] for s in sqls if s in all_stmts}, {s: all_map[s] for s in sqls if s in all_map}

    sup_stmts, sup_map = _collect_stmts(sup_roots)
    ho_stmts, ho_map = _collect_stmts(ho_roots)
    print(f"[Split] support_roots={len(sup_roots)} ({len(sup_map)} multi stmts) | holdout_roots={len(ho_roots)} ({len(ho_map)} multi stmts)", flush=True)

    # Track A diagnosis on support split ONLY
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    pathology = summarize_subgraph_pathology(adapter, sup_rows, min_width=2, error_threshold=1.5, batch_size=128)
    high_groups = [g for g in pathology if g["high_error_count"] >= 5]
    colliding_sigs = [
        (g["join_subgraph_sig"], g["filter_cols_sig"])
        for g in high_groups
        if g["active_collision_iii"] > 0.25
    ]
    editable_groups = [g for g in high_groups if g["active_collision_iii"] <= 0.25]
    track_a_verdict = "REJECT" if (high_groups and not editable_groups) else "GO"
    print(f"[Track A Diagnosis] verdict={track_a_verdict} high_groups={len(high_groups)} colliding={len(colliding_sigs)} editable={len(editable_groups)}", flush=True)

    # Track B: Fit zero-backprop 2nd-order SQL predicate Ridge sketch strictly on support colliding signatures
    # Include w=1 singleton statements sharing the exact colliding multi-column filter_cols_sig so PG does not
    # see a spurious 6000->1 singleton-to-join cliff (Inner Unique inversion), while preserving exact 0.0 Golden isolation.
    t_fit = perf_counter()
    colliding_flt_sigs = {flt for _sub, flt in colliding_sigs}
    sup_target_sigs = set(colliding_sigs)
    sup_sqls = sorted(sup_stmts.keys())
    sup_queries, sup_base_logs, sup_true_logs = [], [], []
    for s in sup_sqls:
        q = parse_sql(s, stats.schema)
        if sup_stmts[s].width >= 2:
            sup_queries.append(q)
            sup_base_logs.append(float(np.log(max(1.0, sup_stmts[s].baseline))))
            sup_true_logs.append(float(np.log(max(1.0, sup_stmts[s].truth))))
        elif len(q.filters) >= 2:
            from wsp_card.core.subquery_data import filter_columns_signature, join_subgraph_signature
            fsig = filter_columns_signature(q)
            if fsig in colliding_flt_sigs:
                ssig = join_subgraph_signature(q, database="tpcds")
                sup_target_sigs.add((ssig, fsig))
                sup_queries.append(q)
                sup_base_logs.append(float(np.log(max(1.0, sup_stmts[s].baseline))))
                sup_true_logs.append(float(np.log(max(1.0, sup_stmts[s].truth))))
    sketch_patch = fit_blindspot_sketch(
        sup_queries,
        sup_base_logs,
        sup_true_logs,
        database="tpcds",
        target_signatures=sup_target_sigs if sup_target_sigs else None,
        config=SketchFitConfig(min_samples=12, min_oof_improvement_ratio=0.05),
    )
    fit_s = round(perf_counter() - t_fit, 3)
    sketch_bytes = sketch_patch.to_bytes()
    sketch_path = out_dir / "blindspot_sketch.json"
    sketch_path.write_bytes(sketch_bytes)
    print(f"[Track B Sketch] entries={len(sketch_patch.entries)} total_bytes={len(sketch_bytes)} ({len(sketch_bytes)/1024:.2f} KB) fit_s={fit_s}s", flush=True)

    # Measure Track B inference overhead on ALL holdout statements (w>=1)
    ho_sqls = sorted(ho_stmts.keys())
    ho_queries = [parse_sql(s, stats.schema) for s in ho_sqls]
    ho_base = np.array([ho_stmts[s].baseline for s in ho_sqls], dtype=np.float64)
    ho_upper = np.array([float(ho_stmts[s].upper) for s in ho_sqls], dtype=np.float64)
    t_inf = perf_counter()
    ho_adj, touched_ho = apply_blindspot_sketch_cards(
        ho_base, ho_queries, sketch_patch, database="tpcds", upper_bounds=ho_upper
    )
    inf_ms_per_q = (perf_counter() - t_inf) * 1000.0 / max(1, len(ho_sqls))
    ho_pred_map = dict(zip(ho_sqls, ho_adj.tolist(), strict=True))
    print(f"[Track B Inference] touched={touched_ho}/{len(ho_sqls)} | overhead={inf_ms_per_q:.4f} ms/subquery", flush=True)

    # Verify exact 0.0 perturbation on ALL Golden TPC-DS statements (w>=1) + IMDB (200)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(source_dir / "golden/evidence.sqlite", stats)
    gd_sqls = sorted(gd_stmts.keys())
    gd_queries = [parse_sql(s, stats.schema) for s in gd_sqls]
    gd_base = np.array([gd_stmts[s].baseline for s in gd_sqls], dtype=np.float64)
    gd_adj, gd_hits = apply_blindspot_sketch_cards(gd_base, gd_queries, sketch_patch, database="tpcds")
    gd_max_diff = float(np.max(np.abs(gd_adj - gd_base))) if len(gd_base) else 0.0
    assert gd_hits == 0 and gd_max_diff == 0.0, f"Track B perturbed Golden: hits={gd_hits}, max_diff={gd_max_diff}!"
    print(f"[Track B Golden Isolation] verified exact 0.0 max diff across ALL {len(gd_sqls)} TPC-DS Golden statements (w>=1)!", flush=True)

    _, _, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )

    results = {}
    timing = {}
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

            # Golden baseline verified once (identical 0.0 perturbation for Track A refusal & Track A+B isolated sketch)
            gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(
                client, gd_stmts, gd_roots, gd_map, "golden", None, len(gd_roots), cache, record_cache=True
            )
            imdb_m = imdb_evaluate(None, pool_root_q_errors=gd_q)
            gold_700 = {
                "plan_regressions": int(gd_m["root"]["plan_regressions"]) + int(imdb_m["plan_regressions"]),
                "tpcds_regressions": int(gd_m["root"]["plan_regressions"]),
                "imdb_regressions": int(imdb_m["plan_regressions"]),
                "q_error_p50_ratio": float(imdb_m["pooled_700_q_error_p50_ratio"]),
                "exact_zero_golden_perturbation": True,
            }

            arms_spec = [
                ("price", None, 0, {"track": "baseline"}),
                ("track_a_wsp", None, 0, {
                    "track": "Track A (pure in-model static dW)",
                    "verdict": track_a_verdict,
                    "reason_code": "INPUT_FEATURE_BLINDSPOT" if track_a_verdict == "REJECT" else "GO",
                    "colliding_signatures": len(colliding_sigs),
                    "edits_performed": 0,
                }),
                ("track_ab_sketch", lambda s, b: ho_pred_map.get(s, b), len(sketch_bytes), {
                    "track": "Track A+B (zero-backprop isolated predicate sketch)",
                    "sketch_entries": len(sketch_patch.entries),
                    "sketch_bytes": len(sketch_bytes),
                    "fit_s": fit_s,
                    "inference_overhead_ms_per_subquery": round(inf_ms_per_q, 5),
                    "touched_holdout_subqueries": touched_ho,
                }),
            ]
            for idx, (arm, pred_fn, pbytes, meta) in enumerate(arms_spec):
                ho_m, ho_rows, ho_items = _eval_split_with_sql_predictor(
                    client, ho_stmts, ho_roots, pred_fn, len(ho_roots), cache, record_cache=(idx == 0)
                )
                vr, vs = ho_m["root"], ho_m["subquery"]
                results[arm] = {
                    "patch_bytes": pbytes,
                    "meta": meta,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_700": gold_700,
                }
                pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {"p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                qe = vr["q_error"]["candidate"]
                sq = vs["q_error"]["candidate"]
                nc = vr.get("native_coverage", {})
                imp_v = vr.get("plan_improvements_5pct")
                reg_v = vr.get("plan_regressions_5pct") if vr.get("plan_regressions") is None else vr.get("plan_regressions")
                cost_v = vr.get("total_cost_change_pct")
                print(
                    f"[TrackB-Holdout] {arm:16s} ({pbytes:6d}B) | cov={nc.get('verified',0)}/{nc.get('expected',0)} | "
                    f"sqQ99={sq['p99']:7.1f} | rtQ50={qe['p50']:5.2f} rtQ95={qe['p95']:7.1f} rtQ99={qe['p99']:7.1f} | "
                    f"PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={0 if imp_v is None else int(imp_v):3d} Reg={-1 if reg_v is None else int(reg_v):2d} Cost={0.0 if cost_v is None else float(cost_v):+6.2f}% | "
                    f"gd700={gold_700['plan_regressions']}/700 r50={gold_700['q_error_p50_ratio']:.4f}",
                    flush=True,
                )
                if arm == "track_ab_sketch" and ho_rows.get("root"):
                    print("[WallClock] Running warmed alternating ABBA EXPLAIN ANALYZE timing for track_ab_sketch...", flush=True)
                    timing[arm] = f5.run_paired_wallclock_timing(client, ho_items["root"], ho_rows["root"])
                    print(f"[WallClock] track_ab_sketch: {json.dumps(timing[arm])}", flush=True)
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3

    report = {
        "schema": 1,
        "scope": "stage3_track_a_vs_track_ab_store_returns_collision_blindspot",
        "source_dir": str(source_dir),
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "seed": seed,
        "support_roots": len(sup_roots),
        "holdout_roots": len(ho_roots),
        "track_a_pathology_top": pathology[:6],
        "arms": results,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "trackb_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_dir / 'trackb_report.json'} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=RUNTIME / "same-db-development-r2")
    p.add_argument("--out", type=Path, default=RUNTIME / "stage3-trackb-store-returns-r1")
    args = p.parse_args()
    run_trackb_eval(args.source, args.out)


if __name__ == "__main__":
    main()
