"""Step 2 Live PG 13.1 V7 evaluation of pre-fusion high-dim surgery on same-db-high-headroom-r1."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.data import Example
from price.features import featurize
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter, aligned_price_features
from wsp_card.core.honest_boundary import diagnose_clusters_v2
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.dev_fdkv_surgery import (
    DEFAULT_FFN_LAYER,
    DEFAULT_HEAD_LAYER,
    FFNKVConfig,
    HeadKVConfig,
    PreFusionStageConfig,
    fit_pre_fusion_sequential,
    fit_sequential_ffn_then_head,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def load_role_db(db_path: Path, stats: DatabaseStats):
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        stmts = {}
        for sql, pg, truth, baseline, upper, width in db.execute(
            "SELECT sql, pg, truth, baseline, upper_decimal, width FROM statements"
        ):
            stmts[sql] = exp_mod.Statement(int(pg), int(truth), float(baseline), int(upper), int(width))
        roots = list(db.execute(
            "SELECT ordinal, uid, sql, child, descriptor, child_descriptor FROM roots ORDER BY ordinal"
        ))
    ex_map = {}
    for sql, st in stmts.items():
        if st.width >= 2:
            q = parse_sql(sql, stats.schema)
            ex_map[sql] = Example(
                tuple(np.asarray(g, dtype=np.float32) for g in featurize(stats, q, artifact_compat=True)),
                st.pg,
            )
    return stmts, roots, ex_map


def build_support_rows(stmts, ex_map, stats: DatabaseStats) -> list[SupportRow]:
    rows = []
    for sql in sorted(ex_map):
        st = stmts[sql]
        q = parse_sql(sql, stats.schema)
        ex = ex_map[sql]
        layout, vec = aligned_price_features(q, ex, bins=stats.bins, artifact_compat=True)
        sid = sha256(sql.encode()).hexdigest()
        rec = make_subquery_record(sid, 0, q, true_cardinality=st.truth, aligned_feat_vec=vec, model_input=ex, database="tpcds")
        rows.append(SupportRow(sid, "tpcds", rec, ex, layout, st.truth, st.baseline, st.baseline, st.upper, st.width))
    return rows


def eval_role_pg(client, stmts, roots, ex_map, role: str, predictor, quota: int, cache, record_cache: bool):
    preds = {}
    if predictor is not None:
        keys = sorted(ex_map)
        for s in range(0, len(keys), 128):
            batch = keys[s : s + 128]
            vals = predictor([ex_map[k] for k in batch])
            preds.update(zip(batch, map(float, vals), strict=True))

    by_kind = {"root": []}
    if role == "val_judge":
        by_kind["subquery"] = []
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: stmts[s].baseline for k, s in mapping.items()}
            cand = {k: min(float(stmts[s].upper), max(0.0, preds.get(s, stmts[s].baseline))) for k, s in mapping.items()}
            upper = {k: stmts[s].upper for k, s in mapping.items()}
            by_kind[kind].append(AuditItem(uid, role, kind, sql, rk, truth, base, cand, upper))

    metrics = {}
    golden_q = None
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
            out["net_plan_gain_5pct"] = imp - reg
            out["regression_rate_pct"] = float(reg / len(rows) * 100.0)
            out["total_cost_change_pct"] = float((np.sum(cc) / np.sum(bc) - 1.0) * 100.0)
            out["oracle_total_cost_reduction_pct"] = float((1.0 - np.sum(oc) / np.sum(bc)) * 100.0)
            out["baseline_pe_gt_1_20_pct"] = float(np.mean(bc / np.maximum(1e-12, oc) > 1.20) * 100.0)
            out["candidate_pe_gt_1_20_pct"] = float(np.mean(cc / np.maximum(1e-12, oc) > 1.20) * 100.0)
        metrics[kind] = out
        if role == "golden":
            golden_q = root_vectors
    return metrics, golden_q


@torch.no_grad()
def run_step2(workload_dir: Path, out_dir: Path):
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt = json.loads((workload_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(receipt["stats_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    sup_stmts, _, sup_map = load_role_db(workload_dir / "support/evidence.sqlite", stats)
    sup_rows = build_support_rows(sup_stmts, sup_map, stats)
    val_stmts, val_roots, val_map = load_role_db(workload_dir / "val_judge/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_map = load_role_db(workload_dir / "golden/evidence.sqlite", stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    # Give IMDB Golden 2x occurrence weight to balance TPC-DS depth-matched Golden + clean support anchors
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_all_w = [1] * len(gd_tpcds_multi) + [int(2 * w) for w in imdb_weights]
    print(f"[Data] sup_rows={len(sup_rows)}, val_roots={len(val_roots)}, gd_tpcds={len(gd_tpcds_multi)}, gd_imdb={len(imdb_multi)}", flush=True)

    # Fit candidate arms on support + Golden only (NEVER val_judge or holdout_test!)
    patches: dict[str, tuple[dict[str, torch.Tensor], dict, int]] = {}

    # Arm 1: Legacy blocks.5 + final_linear2 control (for direct apples-to-apples comparison)
    d_leg, m_leg = fit_sequential_ffn_then_head(
        adapter, sup_rows, set(), gd_all_ex, gd_all_w,
        FFNKVConfig(layer=DEFAULT_FFN_LAYER),
        HeadKVConfig(layer=DEFAULT_HEAD_LAYER, weight_mode="high_error_weighted"),
        batch_size=128,
    )
    rec_leg = save_lowrank_patch(out_dir / "legacy_b5_final2.pt", d_leg)
    patches["legacy_b5_final2"] = (d_leg, m_leg, int(rec_leg["bytes"]))

    # Pre-fusion arms (ZERO final_linear2 edits, ZERO hard RMS caps!)
    pre_specs = {
        "pre_output_safe": [PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.20, error_threshold=1.5, use_soft_nullspace=True)],
        "pre_output_mid": [PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.05, error_threshold=1.5, use_soft_nullspace=True)],
        "pre_output_no_P": [PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.05, error_threshold=1.5, use_soft_nullspace=False)],
        "pre_fe_output": [PreFusionStageConfig(layer="filter_encoder.output", rank=8, lam_rel=1e-4, mu_rel=0.20, error_threshold=1.5, use_soft_nullspace=True)],
        "pre_linear": [PreFusionStageConfig(layer="linear", rank=8, lam_rel=1e-4, mu_rel=0.25, error_threshold=1.5, use_soft_nullspace=True)],
        "pre_seq_fe_to_output_safe": [
            PreFusionStageConfig(layer="filter_encoder.output", rank=8, lam_rel=1e-4, mu_rel=0.40, error_threshold=1.5, use_soft_nullspace=True),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.35, error_threshold=1.5, use_soft_nullspace=True),
        ],
        "pre_seq_fe_to_output": [
            PreFusionStageConfig(layer="filter_encoder.output", rank=8, lam_rel=1e-4, mu_rel=0.25, error_threshold=1.5, use_soft_nullspace=True),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.20, error_threshold=1.5, use_soft_nullspace=True),
        ],
        "pre_seq_fe_to_output_strong": [
            PreFusionStageConfig(layer="filter_encoder.output", rank=8, lam_rel=1e-4, mu_rel=0.15, error_threshold=1.5, use_soft_nullspace=True),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=1.5, use_soft_nullspace=True),
        ],
        "pre_seq_fe_to_output_no_P": [
            PreFusionStageConfig(layer="filter_encoder.output", rank=8, lam_rel=1e-4, mu_rel=0.25, error_threshold=1.5, use_soft_nullspace=False),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.20, error_threshold=1.5, use_soft_nullspace=False),
        ],
    }
    for name, stages in pre_specs.items():
        d, metas = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_all_w, stages, batch_size=128)
        rec = save_lowrank_patch(out_dir / f"{name}.pt", d)
        patches[name] = (d, {"stages": metas}, int(rec["bytes"]))
        print(f"[Fit] {name:28s} | bytes={rec['bytes']:6d} | stages={len(metas)}", flush=True)

    # Start live PG 13.1 V7 instances and evaluate all arms
    results = {}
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
            for idx, arm in enumerate(["price", *patches.keys()]):
                ta = perf_counter()
                predict = None
                pbytes = 0
                if arm != "price":
                    deltas, _, pbytes = patches[arm]
                    for lname, delta in deltas.items():
                        adapter.apply_delta(lname, delta)
                    predict = adapter.predict_cardinalities
                try:
                    val_m, _ = eval_role_pg(client, val_stmts, val_roots, val_map, "val_judge",
                                            predict, len(val_roots), cache, record_cache=(idx == 0))
                    gd_m, gd_q = eval_role_pg(client, gd_stmts, gd_roots, gd_map, "golden",
                                              predict, len(gd_roots), cache, record_cache=(idx == 0))
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                finally:
                    adapter.rollback()

                gold = gd_m["root"]
                g700_reg = int(gold["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                rec = {
                    "arm": arm, "patch_bytes": pbytes,
                    "val_root": val_m["root"], "val_subquery": val_m["subquery"],
                    "golden_tpcds": gold, "golden_imdb": imdb_m,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gold["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                    "elapsed_s": round(perf_counter() - ta, 2),
                }
                results[arm] = rec

                vr, vs = val_m["root"], val_m["subquery"]
                b_vs = results["price"]["val_subquery"]["q_error"]["candidate"]
                b_vr = results["price"]["val_root"]["q_error"]["candidate"]
                b_vp = results["price"]["val_root"]["p_error"]["candidate"]
                ch50_d = (vs["q_error"]["candidate"]["p50"] / b_vs["p50"] - 1.0) * 100.0
                ch99_d = (vs["q_error"]["candidate"]["p99"] / b_vs["p99"] - 1.0) * 100.0
                rt99_d = (vr["q_error"]["candidate"]["p99"] / b_vr["p99"] - 1.0) * 100.0
                p99_d = (vr["p_error"]["candidate"]["p99"] / b_vp["p99"] - 1.0) * 100.0
                print(
                    f"[PG13-HH] {arm:27s} ({pbytes:6d}B) | "
                    f"chQ50={vs['q_error']['candidate']['p50']:.2f}({ch50_d:+5.1f}%) "
                    f"chQ99={vs['q_error']['candidate']['p99']:6.1f}({ch99_d:+5.1f}%) | "
                    f"rtQ99={vr['q_error']['candidate']['p99']:6.1f}({rt99_d:+5.1f}%) "
                    f"rtP99={vr['p_error']['candidate']['p99']:.3f}({p99_d:+5.1f}%) "
                    f"Imp={vr['plan_improvements_5pct']:2d} Reg={vr['plan_regressions']:2d}(net={vr['net_plan_gain_5pct']:+3d},r={vr['regression_rate_pct']:.1f}%) "
                    f"Cost={vr['total_cost_change_pct']:+.2f}% | "
                    f"gd700={g700_reg}/700 r50={g700_r50:.4f}",
                    flush=True,
                )
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3

    (out_dir / "step2_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_dir / 'step2_report.json'} (total {perf_counter() - t0:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-high-headroom-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "step2-high-headroom-eval-r1")
    args = p.parse_args()
    run_step2(args.workload, args.out)


if __name__ == "__main__":
    main()
