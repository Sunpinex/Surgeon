"""Step 4b: Locked 5-arm final evaluation on independent holdout_test + paired real SQL wall-clock timing."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.data import collate
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.runs.dev_fdkv_surgery import (
    PreFusionStageConfig,
    fit_pre_fusion_sequential,
    load_lowrank_patch,
    save_lowrank_patch,
)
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


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def fit_adamw_baseline(
    ckpt_path: Path,
    sup_rows,
    gd_all_ex,
    device: torch.device,
    *,
    layers: tuple[str, ...] = ("linear", "output"),
    lr: float = 3e-4,
    weight_decay: float = 1e-3,
    steps: int = 80,
    batch_size: int = 128,
    golden_distill_weight: float = 2.0,
    seed: int = 20261206,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train matched-layer AdamW baseline on support truth + unlabeled Golden self-distillation."""
    t0 = perf_counter()
    adapter = PRICEAdapter.from_checkpoint(ckpt_path, device=device, include_pre_fusion_targets=True)
    model = adapter.model
    bins = model.config.bins
    orig_weights = {l: model.get_submodule(l).weight.detach().clone() for l in layers}

    # Precompute clean Golden teacher outputs (unlabeled!)
    model.eval()
    with torch.no_grad():
        gd_teacher = []
        for s in range(0, len(gd_all_ex), 256):
            inp = tuple(t.to(device) for t in collate(gd_all_ex[s : s + 256], bins))
            gd_teacher.append(model(*inp).detach())
        gd_teacher_all = torch.cat(gd_teacher, 0)

    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for l in layers:
        w = model.get_submodule(l).weight
        w.requires_grad_(True)
        params.append(w)

    sup_ex = [r.example for r in sup_rows]
    sup_y = torch.tensor([1.0 + math.log1p(r.truth) for r in sup_rows], dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    model.eval()  # keep deterministic eval layers (no dropout mismatch), optimize selected weights only
    with torch.enable_grad():
        for _ in range(steps):
            s_idx = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
            g_idx = rng.choice(len(gd_all_ex), size=min(batch_size, len(gd_all_ex)), replace=False)
            opt.zero_grad(set_to_none=True)
            s_inp = tuple(t.to(device) for t in collate([sup_ex[int(i)] for i in s_idx], bins))
            s_pred = model(*s_inp)
            loss_sup = nn.functional.smooth_l1_loss(s_pred, sup_y[torch.as_tensor(s_idx, device=device)], beta=0.5)
            g_inp = tuple(t.to(device) for t in collate([gd_all_ex[int(i)] for i in g_idx], bins))
            g_pred = model(*g_inp)
            loss_gd = nn.functional.mse_loss(g_pred, gd_teacher_all[torch.as_tensor(g_idx, device=device)])
            loss = loss_sup + golden_distill_weight * loss_gd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    deltas = {}
    for l in layers:
        deltas[l] = (model.get_submodule(l).weight.detach() - orig_weights[l]).cpu().double()
    meta = {
        "layers": list(layers), "lr": lr, "weight_decay": weight_decay, "steps": steps,
        "golden_distill_weight": golden_distill_weight, "elapsed_s": round(perf_counter() - t0, 2),
        "uses_backprop": True,
    }
    return deltas, meta


def eval_holdout_with_rows(client, stmts, roots, ex_map, role: str, predictor, quota: int, cache, record_cache: bool):
    preds = {}
    if predictor is not None:
        keys = sorted(ex_map)
        for s in range(0, len(keys), 128):
            batch = keys[s : s + 128]
            vals = predictor([ex_map[k] for k in batch])
            preds.update(zip(batch, map(float, vals), strict=True))

    by_kind = {"root": []}
    if role == "holdout_test":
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
            # AuditItem accepts 'val_judge' or 'golden' in non-frozen mode; tag holdout as 'val_judge' for audit_workload
            split_tag = "golden" if role == "golden" else "val_judge"
            by_kind[kind].append(AuditItem(uid, split_tag, kind, sql, rk, truth, base, cand, upper))

    metrics = {}
    raw_rows_by_kind = {}
    items_by_kind = by_kind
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
        metrics[kind] = out
        raw_rows_by_kind[kind] = rows
        if role == "golden":
            golden_q = root_vectors
    return metrics, golden_q, raw_rows_by_kind, items_by_kind


def run_paired_wallclock_timing(client, items: list[AuditItem], rows: list[dict], *, timeout_ms: int = 10000) -> dict:
    """Measure paired real SQL execution latency (ms) via EXPLAIN (ANALYZE, FORMAT JSON)
    with native PilotClient CARD_PUSH_ANCHOR using warmed alternating ABBA order."""
    from cardest_doctor.framework.pilot_client import _comment

    item_by_uid = {i.uid: i for i in items}
    changed_rows = [r for r in rows if r["plan_changed"]]
    if not changed_rows:
        return {"timed_queries": 0, "plan_changed_queries": 0}

    def _build_card_sql(sql: str, cards: dict[str, float]) -> str:
        payload = {"subquery": list(cards.keys()), "card": [max(1.0, float(v)) for v in cards.values()]}
        cmd = _comment("CARD_PUSH_ANCHOR", payload)
        return f"{cmd} EXPLAIN (ANALYZE, FORMAT JSON) {sql}"

    def _exec_ms(injected_sql: str) -> float | None:
        try:
            client.cursor.execute("SAVEPOINT timing_sp")
            client.cursor.execute(injected_sql)
            plan_json = client.cursor.fetchone()[0]
            client.cursor.execute("RELEASE SAVEPOINT timing_sp")
            if isinstance(plan_json, str):
                plan_json = json.loads(plan_json)
            return float(plan_json[0]["Execution Time"])
        except Exception:
            client.cursor.execute("ROLLBACK TO SAVEPOINT timing_sp")
            client.cursor.execute("RELEASE SAVEPOINT timing_sp")
            return None

    client.cursor.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
    per_query = []
    skipped = 0
    for idx, row in enumerate(changed_rows):
        item = item_by_uid[row["uid"]]
        sql_base = _build_card_sql(item.sql, item.baseline)
        sql_cand = _build_card_sql(item.sql, item.candidate)
        # Warm-up 1 pass (discarded)
        if _exec_ms(sql_base) is None or _exec_ms(sql_cand) is None:
            skipped += 1
            continue
        # Paired alternating ABBA timing to cancel OS/PG buffer drift
        order = ("base", "cand", "cand", "base") if idx % 2 == 0 else ("cand", "base", "base", "cand")
        b_times, c_times = [], []
        ok = True
        for arm in order:
            t_ms = _exec_ms(sql_base if arm == "base" else sql_cand)
            if t_ms is None:
                ok = False
                break
            (b_times if arm == "base" else c_times).append(t_ms)
        if not ok:
            skipped += 1
            continue
        b_med = float(np.median(b_times))
        c_med = float(np.median(c_times))
        per_query.append({
            "uid": item.uid,
            "baseline_ms": b_med,
            "candidate_ms": c_med,
            "speedup_ratio": b_med / max(1e-6, c_med),
            "delta_ms": c_med - b_med,
            "baseline_cost": float(row["true_costs"]["baseline"]),
            "candidate_cost": float(row["true_costs"]["candidate"]),
        })
    client.cursor.execute("SELECT set_config('statement_timeout', '120000', true)")
    if not per_query:
        return {"timed_queries": 0, "plan_changed_queries": len(changed_rows), "skipped": skipped}

    b_arr = np.array([q["baseline_ms"] for q in per_query], dtype=np.float64)
    c_arr = np.array([q["candidate_ms"] for q in per_query], dtype=np.float64)
    ratios = c_arr / np.maximum(1e-6, b_arr)
    return {
        "plan_changed_queries": len(changed_rows),
        "timed_queries": len(per_query),
        "skipped": skipped,
        "protocol": "warmed alternating ABBA EXPLAIN ANALYZE Execution Time (ms) with CARD_PUSH_ANCHOR",
        "baseline_total_ms": float(np.sum(b_arr)),
        "candidate_total_ms": float(np.sum(c_arr)),
        "total_latency_change_pct": float((np.sum(c_arr) / np.sum(b_arr) - 1.0) * 100.0),
        "baseline_p50_ms": float(np.percentile(b_arr, 50)),
        "candidate_p50_ms": float(np.percentile(c_arr, 50)),
        "baseline_p95_ms": float(np.percentile(b_arr, 95)),
        "candidate_p95_ms": float(np.percentile(c_arr, 95)),
        "geom_mean_latency_ratio": float(np.exp(np.mean(np.log(ratios)))),
        "faster_gt_5pct_count": int(np.sum(ratios < 1.0 / 1.05)),
        "slower_gt_5pct_count": int(np.sum(ratios > 1.05)),
        "net_faster_gt_5pct": int(np.sum(ratios < 1.0 / 1.05) - np.sum(ratios > 1.05)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-xtable-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "final-five-arm-holdout-r1")
    p.add_argument("--agent-patch", type=Path, default=None, help="Optional Step 3b open-prompt agent patch .pt")
    p.add_argument("--fixed-stage1-layer", default="linear")
    p.add_argument("--fixed-stage1-rank", type=int, default=16)
    p.add_argument("--fixed-lam", type=float, default=1e-4)
    p.add_argument("--fixed-mu-stage1", type=float, default=0.15)
    p.add_argument("--fixed-mu-out", type=float, default=0.10)
    p.add_argument("--fixed-error-threshold", type=float, default=1.5)
    args = p.parse_args()

    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    ckpt_sha_before = _file_sha256(CKPT)
    assert ckpt_sha_before == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = args.workload.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(wl_receipt["stats_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    # Load support + Golden (for fitting) and independent holdout_test (for one-shot locked evaluation ONLY!)
    sup_stmts, _, sup_map = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)
    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_all_w = [1] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]

    # Pre-lock all 5 arms before touching holdout_test!
    arm_deltas: dict[str, tuple[dict[str, torch.Tensor] | None, int, dict]] = {"price": (None, 0, {})}

    # Fixed WSP (locked Step 2 pre-fusion sequential champion: linear -> output)
    fixed_stages = [
        PreFusionStageConfig(
            layer=args.fixed_stage1_layer, rank=args.fixed_stage1_rank, lam_rel=args.fixed_lam,
            mu_rel=args.fixed_mu_stage1, error_threshold=args.fixed_error_threshold,
            max_per_sign=2000, use_soft_nullspace=True,
        ),
        PreFusionStageConfig(
            layer="output", rank=1, lam_rel=args.fixed_lam,
            mu_rel=args.fixed_mu_out, error_threshold=args.fixed_error_threshold,
            max_per_sign=2000, use_soft_nullspace=True,
        ),
    ]
    d_fix, m_fix = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_all_w, fixed_stages, batch_size=128)
    r_fix = save_lowrank_patch(out_dir / "fixed_wsp.pt", d_fix)
    arm_deltas["fixed_wsp"] = (d_fix, int(r_fix["bytes"]), {"stages": m_fix, "sha256": r_fix["sha256"]})

    # Matched no_soft_nullspace ablation (P_lambda = I on identical layers/hyperparams)
    nop_stages = [
        PreFusionStageConfig(
            layer=args.fixed_stage1_layer, rank=args.fixed_stage1_rank, lam_rel=args.fixed_lam,
            mu_rel=args.fixed_mu_stage1, error_threshold=args.fixed_error_threshold,
            max_per_sign=2000, use_soft_nullspace=False,
        ),
        PreFusionStageConfig(
            layer="output", rank=1, lam_rel=args.fixed_lam,
            mu_rel=args.fixed_mu_out, error_threshold=args.fixed_error_threshold,
            max_per_sign=2000, use_soft_nullspace=False,
        ),
    ]
    d_nop, m_nop = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_all_w, nop_stages, batch_size=128)
    r_nop = save_lowrank_patch(out_dir / "no_soft_nullspace.pt", d_nop)
    arm_deltas["no_soft_nullspace"] = (d_nop, int(r_nop["bytes"]), {"stages": m_nop, "sha256": r_nop["sha256"]})

    # Open-prompt Agent WSP-Card (from Step 3b) if supplied, else single-stage pre-fusion output arm
    if args.agent_patch is not None and args.agent_patch.exists():
        d_ag = load_lowrank_patch(args.agent_patch)
        arm_deltas["wsp_card_agent"] = (
            d_ag,
            args.agent_patch.stat().st_size,
            {"patch_path": str(args.agent_patch), "sha256": _file_sha256(args.agent_patch)},
        )
    else:
        ag_stages = [PreFusionStageConfig(layer="output", rank=1, lam_rel=args.fixed_lam, mu_rel=args.fixed_mu_out, use_soft_nullspace=True)]
        d_ag, m_ag = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_all_w, ag_stages, batch_size=128)
        r_ag = save_lowrank_patch(out_dir / "wsp_card_output.pt", d_ag)
        arm_deltas["wsp_card_output"] = (d_ag, int(r_ag["bytes"]), {"stages": m_ag, "sha256": r_ag["sha256"]})

    # AdamW gradient-based baseline on identical support + unlabeled Golden
    d_adam, m_adam = fit_adamw_baseline(CKPT, sup_rows, gd_all_ex, device)
    r_adam = save_lowrank_patch(out_dir / "adamw.pt", d_adam, max_rank=64)
    arm_deltas["adamw"] = (d_adam, int(r_adam["bytes"]), {**m_adam, "sha256": r_adam["sha256"]})

    lock_manifest = {
        "schema": 1,
        "scope": "locked_one_shot_holdout_5arm_and_wallclock_timing",
        "holdout_sqlite_sha256": wl_receipt["roles"]["holdout_test"]["sqlite_sha256"],
        "checkpoint_sha256": ckpt_sha_before,
        "arms": {k: {"bytes": v[1], "meta": v[2]} for k, v in arm_deltas.items()},
    }
    (out_dir / "locked_arms.json").write_text(json.dumps(lock_manifest, indent=2))
    print(f"[Locked] 5 arms sealed to {out_dir / 'locked_arms.json'}", flush=True)

    # Live V7 PG 13.1 5-arm evaluation + paired real SQL wall-clock timing
    results = {}
    timing_reports = {}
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
            for idx, (arm, (deltas, pbytes, meta)) in enumerate(arm_deltas.items()):
                ta = perf_counter()
                predict = None
                if deltas is not None:
                    for lname, delta in deltas.items():
                        adapter.apply_delta(lname, delta)
                    predict = adapter.predict_cardinalities
                try:
                    ho_m, _, ho_rows, ho_items = eval_holdout_with_rows(
                        client, ho_stmts, ho_roots, ho_map, "holdout_test",
                        predict, len(ho_roots), cache, record_cache=(idx == 0),
                    )
                    gd_m, gd_q, _, _ = eval_holdout_with_rows(
                        client, gd_stmts, gd_roots, gd_map, "golden",
                        predict, len(gd_roots), cache, record_cache=(idx == 0),
                    )
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                finally:
                    adapter.rollback()

                gold = gd_m["root"]
                g700_reg = int(gold["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                vr, vs = ho_m["root"], ho_m["subquery"]
                results[arm] = {
                    "patch_bytes": pbytes, "meta": meta,
                    "holdout_root": vr, "holdout_subquery": vs,
                    "golden_tpcds": gold, "golden_imdb": imdb_m,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gold["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                    "elapsed_s": round(perf_counter() - ta, 2),
                }
                b_vs = results["price"]["holdout_subquery"]["q_error"]["candidate"]
                b_vr = results["price"]["holdout_root"]["q_error"]["candidate"]
                b_vp = results["price"]["holdout_root"]["p_error"]["candidate"]
                print(
                    f"[FINAL-5ARM] {arm:18s} ({pbytes:6d}B) | "
                    f"chQ50={vs['q_error']['candidate']['p50']:.2f}({(vs['q_error']['candidate']['p50']/b_vs['p50']-1)*100:+5.1f}%) "
                    f"chQ99={vs['q_error']['candidate']['p99']:6.1f}({(vs['q_error']['candidate']['p99']/b_vs['p99']-1)*100:+5.1f}%) | "
                    f"rtQ99={vr['q_error']['candidate']['p99']:6.1f}({(vr['q_error']['candidate']['p99']/b_vr['p99']-1)*100:+5.1f}%) "
                    f"rtP99={vr['p_error']['candidate']['p99']:.3f}({(vr['p_error']['candidate']['p99']/b_vp['p99']-1)*100:+5.1f}%) "
                    f"Imp={vr['plan_improvements_5pct']:2d} Reg={vr['plan_regressions']:2d}(net={vr['net_plan_gain_5pct']:+3d},r={vr['regression_rate_pct']:.1f}%) "
                    f"Cost={vr['total_cost_change_pct']:+.2f}% | "
                    f"gd700={g700_reg}/700 r50={g700_r50:.4f}",
                    flush=True,
                )

                # Run paired real SQL wall-clock execution timing on key arms vs PRICE!
                if arm in ("wsp_card_agent", "wsp_card_output", "fixed_wsp", "adamw"):
                    print(f"[WallClock] Running paired ABBA EXPLAIN ANALYZE timing for {arm} vs PRICE...", flush=True)
                    t_rep = run_paired_wallclock_timing(client, ho_items["root"], ho_rows["root"])
                    timing_reports[arm] = t_rep
                    print(f"[WallClock] {arm}: {json.dumps(t_rep)}", flush=True)
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3

    ckpt_sha_after = _file_sha256(CKPT)
    assert ckpt_sha_after == WEIGHT_SHA, "official PRICE checkpoint mutated!"
    final = {
        "schema": 1,
        "scope": "locked_independent_holdout_5arm_and_wallclock_timing",
        "checkpoint_sha256": ckpt_sha_after,
        "official_checkpoint_unchanged": True,
        "arms": results,
        "paired_wallclock_timing": timing_reports,
        "elapsed_s": round(perf_counter() - t0, 1),
    }
    (out_dir / "final_five_arm_report.json").write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_dir / 'final_five_arm_report.json'} (total {final['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
