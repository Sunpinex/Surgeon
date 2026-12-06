"""Step 3b: Open-prompt (macro-free) two-round live DeepSeek surgery loop on live V7 PG 13.1."""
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
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter, aligned_price_features
from wsp_card.agent.deepseek import DeepSeekClient
from wsp_card.agent.deepseek_session import run_deepseek
from wsp_card.agent.sandbox import SurgerySandbox
from wsp_card.core.pg_judge import _q_error, digest as pg_digest
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import _evidence, _manifest, _role_db, _stats
from wsp_card.runs.gate2_balanced_mission import NEURO_SYMBOLIC_WSP_MISSION, OPEN_PROMPT_MISSION
from wsp_card.runs.gate3_judge import _ReplayCache

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def _load_imdb_golden_roots():
    formal, manifest, _, _ = _manifest(RUNTIME / "day1", CKPT, None)
    stats = _stats(RUNTIME / "day1", manifest, ("hockey", "imdb"))
    with _role_db(formal, manifest, "golden") as full:
        ev = _evidence(full, stats, "golden")
        imdb_roots = list(full.execute("SELECT uid, statement_id FROM roots WHERE database='imdb' ORDER BY ordinal"))
    return (
        [ev[sid].example(stats["imdb"]) for _, sid in imdb_roots],
        np.array([ev[sid].truth for _, sid in imdb_roots], dtype=np.float64),
    )


class HighHeadroomLiveJudge:
    """Trusted live V7 PG 13.1 judge on same-db-high-headroom-r1 val_judge + 700 depth-matched Golden."""

    def __init__(self, adapter: PRICEAdapter, client, cache: _ReplayCache,
                 val_stmts, val_roots, val_map,
                 gd_stmts, gd_roots, gd_map, imdb_evaluate,
                 baseline_val, baseline_gd_tpcds, baseline_imdb):
        self._adapter = adapter
        self._client = client
        self._cache = cache
        self._val_stmts = val_stmts
        self._val_roots = val_roots
        self._val_map = val_map
        self._gd_stmts = gd_stmts
        self._gd_roots = gd_roots
        self._gd_map = gd_map
        self._imdb_evaluate = imdb_evaluate
        self._base_val = baseline_val
        self._base_gd_t = baseline_gd_tpcds
        self._base_imdb = baseline_imdb
        self.preview_rows = 2048
        # ~10 units per formal PG judgment -> 20 units reserved for 2 rounds, leaving 25 units for exploration
        self.judge_rows = 10 * 1024
        self.history: list[dict] = []

    def preview(self, hook_fns: dict) -> dict:
        return {"status": "rejected", "numeric_integrity": True}

    @torch.no_grad()
    def evaluate(self, patch_bytes: int) -> dict:
        val_m, _ = hh.eval_role_pg(
            self._client, self._val_stmts, self._val_roots, self._val_map, "val_judge",
            self._adapter.predict_cardinalities, len(self._val_roots), self._cache, record_cache=False,
        )
        gd_m, gd_q = hh.eval_role_pg(
            self._client, self._gd_stmts, self._gd_roots, self._gd_map, "golden",
            self._adapter.predict_cardinalities, len(self._gd_roots), self._cache, record_cache=False,
        )
        imdb_m = self._imdb_evaluate(self._adapter.predict_cardinalities, pool_root_q_errors=gd_q)

        vr, vs = val_m["root"], val_m["subquery"]
        gold_t = gd_m["root"]
        g700_reg = int(gold_t["plan_regressions"]) + int(imdb_m["plan_regressions"])
        g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])

        base_sq_q50 = float(self._base_val["subquery"]["q_error"]["candidate"]["p50"])
        base_sq_q99 = float(self._base_val["subquery"]["q_error"]["candidate"]["p99"])
        base_rt_q99 = float(self._base_val["root"]["q_error"]["candidate"]["p99"])
        base_rt_p99 = float(self._base_val["root"]["p_error"]["candidate"]["p99"])

        cand_sq_q50 = float(vs["q_error"]["candidate"]["p50"])
        cand_sq_q99 = float(vs["q_error"]["candidate"]["p99"])
        cand_rt_q99 = float(vr["q_error"]["candidate"]["p99"])
        cand_rt_p99 = float(vr["p_error"]["candidate"]["p99"])
        rt_imp = int(vr["plan_improvements_5pct"])
        rt_reg = int(vr["plan_regressions"])
        rt_reg_rate = float(vr["regression_rate_pct"])

        score = {
            "subquery_q_p50": cand_sq_q50,
            "baseline_subquery_q_p50": base_sq_q50,
            "subquery_q_p99": cand_sq_q99,
            "baseline_subquery_q_p99": base_sq_q99,
            "root_q_p99": cand_rt_q99,
            "baseline_root_q_p99": base_rt_q99,
            "root_p_p90": float(vr["p_error"]["candidate"]["p90"]),
            "root_p_p95": float(vr["p_error"]["candidate"]["p95"]),
            "root_p_p99": cand_rt_p99,
            "baseline_root_p_p99": base_rt_p99,
            "root_plan_improvements": rt_imp,
            "root_plan_regressions": rt_reg,
            "root_net_plan_gain": rt_imp - rt_reg,
            "root_total_cost_change_pct": float(vr["total_cost_change_pct"]),
            "golden_regressions": g700_reg,
            "golden_tpcds_regressions": int(gold_t["plan_regressions"]),
            "golden_imdb_regressions": int(imdb_m["plan_regressions"]),
            "golden_count": 700,
            "golden_q_p50_ratio": g700_r50,
        }
        numeric_ok = all(math.isfinite(float(v)) for v in score.values())
        val_ok = (
            cand_sq_q99 <= 0.98 * base_sq_q99
            and cand_sq_q50 <= 1.02 * base_sq_q50
            and cand_rt_q99 <= base_rt_q99
            and cand_rt_p99 <= base_rt_p99
            and rt_imp >= rt_reg
            and rt_reg_rate < 1.5
        )
        golden_ok = (g700_reg == 0) and (g700_r50 <= 1.01)
        compact_ok = 0 < patch_bytes < 500_000
        report = {
            "status": "verified",
            "checks": {
                "numeric_integrity": numeric_ok,
                "validation_improved": val_ok,
                "golden_safe": golden_ok,
                "compact_static": compact_ok,
            },
            "score": score,
            "summary": score,
        }
        self.history.append({
            "patch_bytes": patch_bytes,
            "checks": report["checks"],
            "score": score,
            "val_root": vr,
            "val_subquery": vs,
            "golden_tpcds": gold_t,
            "golden_imdb": imdb_m,
        })
        print(
            f"[Judge Attempt {len(self.history)}] bytes={patch_bytes} checks={report['checks']} | "
            f"chQ50={cand_sq_q50:.2f}({(cand_sq_q50/base_sq_q50-1)*100:+.1f}%) "
            f"chQ99={cand_sq_q99:.1f}({(cand_sq_q99/base_sq_q99-1)*100:+.1f}%) | "
            f"rtQ99={cand_rt_q99:.1f}({(cand_rt_q99/base_rt_q99-1)*100:+.1f}%) "
            f"rtP99={cand_rt_p99:.3f}({(cand_rt_p99/base_rt_p99-1)*100:+.1f}%) "
            f"Imp={rt_imp} Reg={rt_reg} Cost={vr['total_cost_change_pct']:+.2f}% | "
            f"gd700={g700_reg}/700 r50={g700_r50:.4f}",
            flush=True,
        )
        return report


def run_open_prompt_session(workload_dir: Path, out_dir: Path, *, model: str = "deepseek-flash", max_calls: int = 40,
                            pre_fusion_only: bool = False, neuro_symbolic: bool = False):
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    out_dir.mkdir(parents=True, exist_ok=True)

    receipt = json.loads((workload_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(receipt["stats_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    sup_stmts, _, sup_map = hh.load_role_db(workload_dir / "support/evidence.sqlite", stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    if neuro_symbolic:
        # Full visible support cohort for neuro-symbolic pathology & closed-form solver (zero subsampling loss)
        cohort = list(sup_rows)
        sup_examples = [r.example for r in cohort]
        sup_truth = np.array([float(r.truth) for r in cohort], dtype=np.float64)
        sup_joins = np.array([float(r.record.num_joins) for r in cohort], dtype=np.float64)
        struct_keys = sorted({(r.record.join_subgraph_sig, r.record.filter_cols_sig) for r in cohort})
        struct_idx = {k: i for i, k in enumerate(struct_keys)}
        struct_arr = np.array([float(struct_idx[(r.record.join_subgraph_sig, r.record.filter_cols_sig)]) for r in cohort])
        struct_catalog = {}
        for k, idx_val in struct_idx.items():
            q_tables = json.loads(k[0])[1] if k[0].startswith("[") else [k[0]]
            f_cols = [f"{c[0]}.{c[1]}" for c in json.loads(k[1])] if k[1].startswith("[") else [k[1]]
            struct_catalog[idx_val] = {"tables": q_tables[:32], "filter_columns": f_cols[:32]}
        support_meta = {"num_joins": sup_joins, "structure": struct_arr}
    else:
        # Deterministic balanced support view (<= 1024 rows so 1 unit per full capture, stratified across join depths)
        rng = np.random.default_rng(20261206)
        base_res = np.array([math.log(max(1.0, r.baseline)) - r.record.true_log_card for r in sup_rows])
        joins_all = np.array([r.record.num_joins for r in sup_rows])
        parts = []
        for mask, cap in [
            ((base_res > 1.5) & (joins_all <= 3), 160),
            ((base_res > 1.5) & (joins_all >= 4), 160),
            ((base_res < -1.5) & (joins_all <= 3), 380),
            ((base_res < -1.5) & (joins_all >= 4), 220),
            (np.abs(base_res) < 0.3, 384),
        ]:
            idxs = np.where(mask)[0]
            if len(idxs):
                parts.append(rng.choice(idxs, size=min(cap, len(idxs)), replace=False))
        sel = np.unique(np.concatenate(parts))
        if len(sel) > 1024:
            sel = np.sort(rng.choice(sel, size=1024, replace=False))
        cohort = [sup_rows[int(i)] for i in sel]
        sup_examples = [r.example for r in cohort]
        sup_truth = np.array([float(r.truth) for r in cohort], dtype=np.float64)
        sup_joins = np.array([float(r.record.num_joins) for r in cohort], dtype=np.float64)
        # Active-dimension normalized pairwise L1 within matching (layout, vector-shape) groups (1.0 across distinct schemas)
        n_c = len(cohort)
        mean_l1 = np.ones((n_c, n_c), dtype=np.float64)
        np.fill_diagonal(mean_l1, 0.0)
        by_layout: dict[tuple[str, int], list[int]] = {}
        for idx_i, row in enumerate(cohort):
            key = (row.layout, int(row.record.aligned_feat_vec.shape[0]))
            by_layout.setdefault(key, []).append(idx_i)
        for idxs in by_layout.values():
            if len(idxs) < 2:
                continue
            sub = np.stack([cohort[i].record.aligned_feat_vec for i in idxs]).astype(np.float64)
            spans = sub.max(axis=0) - sub.min(axis=0)
            active = spans >= 1e-6
            if active.any():
                norm_v = (sub[:, active] - sub[:, active].min(axis=0)) / spans[active]
                dist_sub = np.abs(norm_v[:, None, :] - norm_v[None, :, :]).mean(axis=2)
            else:
                dist_sub = np.zeros((len(idxs), len(idxs)), dtype=np.float64)
            ix = np.asarray(idxs, dtype=int)
            mean_l1[np.ix_(ix, ix)] = dist_sub
        struct_keys = sorted({(r.record.join_subgraph_sig, r.record.filter_cols_sig) for r in cohort})
        struct_idx = {k: i for i, k in enumerate(struct_keys)}
        struct_arr = np.array([float(struct_idx[(r.record.join_subgraph_sig, r.record.filter_cols_sig)]) for r in cohort])
        struct_catalog = {}
        for k, idx_val in struct_idx.items():
            q_tables = json.loads(k[0])[1] if k[0].startswith("[") else [k[0]]
            f_cols = [f"{c[0]}.{c[1]}" for c in json.loads(k[1])] if k[1].startswith("[") else [k[1]]
            struct_catalog[idx_val] = {"tables": q_tables[:32], "filter_columns": f_cols[:32]}
        support_meta = {"mean_l1": mean_l1, "num_joins": sup_joins, "structure": struct_arr}

    val_stmts, val_roots, val_map = hh.load_role_db(workload_dir / "val_judge/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(workload_dir / "golden/evidence.sqlite", stats)
    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_all_w = [1] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]

    # Prepare GPU fast-screen fixtures (val_judge roots/children + 700 Golden roots, aggregate-only!)
    def _root_sql_from_desc(raw_desc: str) -> str:
        rk, mapping = json.loads(raw_desc)
        return mapping[rk]

    val_rt_sqls = [_root_sql_from_desc(r[4]) for r in val_roots]
    val_rt_ex = [val_map[s] for s in val_rt_sqls]
    val_rt_tr = np.array([val_stmts[s].truth for s in val_rt_sqls], dtype=np.float64)
    val_ch_sqls = [_root_sql_from_desc(r[5]) for r in val_roots if r[5] is not None]
    val_ch_ex = [val_map[s] for s in val_ch_sqls]
    val_ch_tr = np.array([val_stmts[s].truth for s in val_ch_sqls], dtype=np.float64)
    val_w2_sqls = sorted(s for s, st in val_stmts.items() if st.width == 2 and s in val_map)
    val_w2_ex = [val_map[s] for s in val_w2_sqls]
    val_w2_tr = np.array([val_stmts[s].truth for s in val_w2_sqls], dtype=np.float64)
    val_w3_sqls = sorted(s for s, st in val_stmts.items() if st.width == 3 and s in val_map)
    val_w3_ex = [val_map[s] for s in val_w3_sqls]
    val_w3_tr = np.array([val_stmts[s].truth for s in val_w3_sqls], dtype=np.float64)
    gd_t_rt_sqls = [_root_sql_from_desc(r[4]) for r in gd_roots]
    gd_t_rt_ex = [gd_map[s] for s in gd_t_rt_sqls]
    gd_t_rt_tr = np.array([gd_stmts[s].truth for s in gd_t_rt_sqls], dtype=np.float64)
    imdb_rt_ex, imdb_rt_tr = _load_imdb_golden_roots()

    with torch.no_grad():
        base_ch_c = adapter.predict_cardinalities(val_ch_ex)
        base_rt_c = adapter.predict_cardinalities(val_rt_ex)
        base_gt_c = adapter.predict_cardinalities(gd_t_rt_ex)
        base_gi_c = adapter.predict_cardinalities(imdb_rt_ex)
        base_im_c = adapter.predict_cardinalities(list(imdb_multi))
    base_ch_q = np.maximum(np.maximum(1.0, base_ch_c) / np.maximum(1.0, val_ch_tr),
                           np.maximum(1.0, val_ch_tr) / np.maximum(1.0, base_ch_c))
    base_rt_q = np.maximum(np.maximum(1.0, base_rt_c) / np.maximum(1.0, val_rt_tr),
                           np.maximum(1.0, val_rt_tr) / np.maximum(1.0, base_rt_c))
    base_gd700_q = np.concatenate([
        np.maximum(np.maximum(1.0, base_gt_c) / np.maximum(1.0, gd_t_rt_tr),
                   np.maximum(1.0, gd_t_rt_tr) / np.maximum(1.0, base_gt_c)),
        np.maximum(np.maximum(1.0, base_gi_c) / np.maximum(1.0, imdb_rt_tr),
                   np.maximum(1.0, imdb_rt_tr) / np.maximum(1.0, base_gi_c)),
    ])
    base_gd700_p50 = float(np.median(base_gd700_q))
    base_ch_over = (np.log(np.maximum(1.0, base_ch_c)) - np.log(np.maximum(1.0, val_ch_tr))) > 1.0
    base_ch_under = (np.log(np.maximum(1.0, base_ch_c)) - np.log(np.maximum(1.0, val_ch_tr))) < -1.0

    @torch.no_grad()
    def fast_screen_fn(adp: PRICEAdapter, _patch_bytes: int) -> dict:
        c_ch = adp.predict_cardinalities(val_ch_ex)
        c_rt = adp.predict_cardinalities(val_rt_ex)
        c_gt = adp.predict_cardinalities(gd_t_rt_ex)
        c_gi = adp.predict_cardinalities(imdb_rt_ex)
        q_ch = np.maximum(np.maximum(1.0, c_ch) / np.maximum(1.0, val_ch_tr),
                          np.maximum(1.0, val_ch_tr) / np.maximum(1.0, c_ch))
        q_rt = np.maximum(np.maximum(1.0, c_rt) / np.maximum(1.0, val_rt_tr),
                          np.maximum(1.0, val_rt_tr) / np.maximum(1.0, c_rt))
        q_700 = np.concatenate([
            np.maximum(np.maximum(1.0, c_gt) / np.maximum(1.0, gd_t_rt_tr),
                       np.maximum(1.0, gd_t_rt_tr) / np.maximum(1.0, c_gt)),
            np.maximum(np.maximum(1.0, c_gi) / np.maximum(1.0, imdb_rt_tr),
                       np.maximum(1.0, imdb_rt_tr) / np.maximum(1.0, c_gi)),
        ])
        max_gt_log = float(np.max(np.abs(np.log(np.maximum(1.0, c_gt)) - np.log(np.maximum(1.0, base_gt_c)))))
        max_gi_log = float(np.max(np.abs(np.log(np.maximum(1.0, c_gi)) - np.log(np.maximum(1.0, base_gi_c)))))
        c_im = adp.predict_cardinalities(list(imdb_multi))
        max_im_log = float(np.max(np.abs(np.log(np.maximum(1.0, c_im)) - np.log(np.maximum(1.0, base_im_c)))))
        out = {
            "subquery_q_p50": float(np.percentile(q_ch, 50)),
            "baseline_subquery_q_p50": float(np.percentile(base_ch_q, 50)),
            "subquery_q_p99": float(np.percentile(q_ch, 99)),
            "baseline_subquery_q_p99": float(np.percentile(base_ch_q, 99)),
            "root_q_p50": float(np.percentile(q_rt, 50)),
            "root_q_p99": float(np.percentile(q_rt, 99)),
            "baseline_root_q_p99": float(np.percentile(base_rt_q, 99)),
            "over_cluster_q_p95": float(np.percentile(q_ch[base_ch_over], 95)) if base_ch_over.any() else 1.0,
            "under_cluster_q_p95": float(np.percentile(q_ch[base_ch_under], 95)) if base_ch_under.any() else 1.0,
            "golden_q_p50_ratio": float(np.median(q_700)) / base_gd700_p50,
            "golden_tpcds_max_log_drift": max_gt_log,
            "golden_imdb_max_log_drift": max_gi_log,
            "golden_imdb_subquery_max_log_drift": max_im_log,
        }
        if val_w2_ex:
            c_w2 = adp.predict_cardinalities(val_w2_ex)
            q_w2 = np.maximum(np.maximum(1.0, c_w2) / np.maximum(1.0, val_w2_tr),
                              np.maximum(1.0, val_w2_tr) / np.maximum(1.0, c_w2))
            out["val_w2_q_p95"] = float(np.percentile(q_w2, 95))
        if val_w3_ex:
            c_w3 = adp.predict_cardinalities(val_w3_ex)
            q_w3 = np.maximum(np.maximum(1.0, c_w3) / np.maximum(1.0, val_w3_tr),
                              np.maximum(1.0, val_w3_tr) / np.maximum(1.0, c_w3))
            out["val_w3_q_p95"] = float(np.percentile(q_w3, 95))
        return out

    if pre_fusion_only:
        allowed = tuple(l for l in ("filter_encoder.output", "linear", "output") if l in adapter.get_surgical_targets())
    else:
        allowed = tuple(adapter.get_surgical_targets().keys())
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
        with exp_mod._tpcds(plan) as pg_client:
            cache = _ReplayCache(pg_digest(pg_client.deployment))
            print("[Baseline] Computing live V7 PG baseline + caching...", flush=True)
            base_val, _ = hh.eval_role_pg(pg_client, val_stmts, val_roots, val_map, "val_judge",
                                          None, len(val_roots), cache, record_cache=True)
            base_gd, base_gd_q = hh.eval_role_pg(pg_client, gd_stmts, gd_roots, gd_map, "golden",
                                                 None, len(gd_roots), cache, record_cache=True)
            base_imdb = imdb_evaluate(None, pool_root_q_errors=base_gd_q)

            judge = HighHeadroomLiveJudge(
                adapter, pg_client, cache,
                val_stmts, val_roots, val_map, gd_stmts, gd_roots, gd_map, imdb_evaluate,
                base_val, base_gd["root"], base_imdb,
            )
            sandbox = SurgerySandbox(
                adapter,
                support=sup_examples,
                golden=gd_all_ex,
                judge=judge,
                max_units=45,
                store_limit_bytes=512 * 1024**2,
                allowed_layers=allowed,
                support_truth=sup_truth,
                golden_occurrences=gd_all_w,
                support_metadata=support_meta,
                support_structures=struct_catalog,
                write_authorized=True,
                max_judge_attempts=2,
                fast_screen_fn=fast_screen_fn,
                fast_screen_cost=1 if neuro_symbolic else 2,
                support_rows=sup_rows if neuro_symbolic else None,
            )
            ds_client = DeepSeekClient.from_settings(model=model)
            trace_path = out_dir / "trace.jsonl"
            patch_path = out_dir / "selected-patch.pt"
            active_mission = NEURO_SYMBOLIC_WSP_MISSION if neuro_symbolic else OPEN_PROMPT_MISSION
            print(f"[OpenPrompt] Starting live {ds_client.model} two-round session (neuro_symbolic={neuro_symbolic}, program_resolver=None, NO macros)...", flush=True)
            try:
                result = run_deepseek(
                    sandbox, ds_client,
                    trace_path=trace_path,
                    patch_path=patch_path,
                    mission=active_mission,
                    max_calls=max_calls,
                    program_resolver=None,  # Strictly macro-free!
                )
            finally:
                ds_client.close()
                sandbox.rollback()

            summary = {
                "model": ds_client.model,
                "program_resolver": None,
                "macros_disabled": True,
                "allowed_layers": list(allowed),
                "session_result": result,
                "judge_attempts": judge.history,
                "elapsed_s": round(perf_counter() - t0, 1),
            }
            (out_dir / "open_prompt_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            print(f"[Done OpenPrompt] status={result.get('status')} calls={result.get('calls')} "
                  f"attempts={len(judge.history)} elapsed={summary['elapsed_s']}s", flush=True)
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-high-headroom-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "step3b-open-prompt-r1")
    p.add_argument("--model", default="deepseek-flash")
    p.add_argument("--max-calls", type=int, default=40)
    p.add_argument("--pre-fusion-only", action="store_true")
    p.add_argument("--neuro-symbolic", action="store_true")
    args = p.parse_args()
    run_open_prompt_session(args.workload, args.out, model=args.model, max_calls=args.max_calls,
                            pre_fusion_only=args.pre_fusion_only, neuro_symbolic=args.neuro_symbolic)


if __name__ == "__main__":
    main()
