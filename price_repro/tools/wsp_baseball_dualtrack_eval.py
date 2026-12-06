"""Step 2: Real 5-7 table Baseball live PG 13.1 V7 dual-track evaluation (Track A vs Track A+B).

Uses strictly unsealed Day-1 formal assets (never touches CMS-encrypted frozen_test):
  - ``day1/formal/val_judge.sqlite``: 600 real 5-7 table Baseball roots, split cleanly 50/50 into
    300 support roots and 300 holdout roots (300 root + 300 subquery native PG 13.1 audits).
  - ``day1/formal/golden.sqlite``: 700 Golden roots (500 Hockey on ``pg13-sports-v7`` + 200 IMDB on
    ``day2/imdb-replay-r2``).

Arms:
  - ``price``: unmodified official PRICE baseline
  - ``track_a_wsp``: zero-tuning Stage-1 locked Route-and-Unfold champion (pure static ΔW)
  - ``track_ab_sketch``: Track A + zero-backprop isolated Track-B residual predicate sketch
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.framework.pilot_client import PilotClient
from price.sql import parse_sql
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_longtail_eval as lt
from wsp_card.adapters import PRICEAdapter, aligned_price_features
from wsp_card.core.blindspot_sketch import (
    SketchFitConfig,
    apply_blindspot_sketch_cards,
    fit_blindspot_sketch,
)
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    _SupportEvidence,
    default_price_route_and_unfold_config,
    fit_route_and_unfold,
    save_lowrank_patch,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import _copy_item, _evidence, _manifest, _role_db, _stats, load_judge_data
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"
SPORTS_ROOT = RUNTIME / "pg13-sports-v7"
SPORTS_PG_CTL = SPORTS_ROOT / "pg13-replay/bin/pg_ctl"
SPORTS_DATA = SPORTS_ROOT / "data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def _open_sports_client(database: str) -> PilotClient:
    pref = json.loads((SPORTS_ROOT / "native-preflight.json").read_text())
    os.environ["DOCTOR_PG_ENGINE_MANIFEST"] = str(SPORTS_ROOT / "replay-engine.json")
    os.environ.pop("PGPASSFILE", None)
    cfg = SimpleNamespace(
        db_host=pref["pg_host"],
        db_port=int(pref["pg_port"]),
        db_user=pref["pg_user"],
        db_user_pwd="",
        db=database,
        timeout_ms=120000,
    )
    return PilotClient(cfg)


def _eval_sources_pg(client, sources, pred_by_sid: dict[int, float] | None, quota: int, cache, record_cache: bool):
    items = []
    for src in sources:
        item = src.item
        if pred_by_sid is None:
            cand = dict(item.baseline)
        else:
            cand = {
                key: min(float(item.upper_bounds[key]), max(0.0, float(pred_by_sid.get(sid, item.baseline[key]))))
                for key, sid in src.statement_by_native_key.items()
            }
        items.append(_copy_item(item, cand))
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
    return out, root_vectors, rows, items


@torch.no_grad()
def run_baseball_dualtrack_eval(out_dir: Path, *, seed: int = 20261206, support_n: int = 300) -> dict:
    t0 = perf_counter()
    assert _pg_cmd(SPORTS_PG_CTL, SPORTS_DATA, "status").returncode == 3, "Sports PG already running"
    assert _pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    assert sha256(CKPT.read_bytes()).hexdigest() == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    formal, manifest, _, _ = _manifest(RUNTIME / "day1", CKPT, None)
    stats = _stats(RUNTIME / "day1", manifest, ("baseball", "hockey", "imdb"))
    judge_data = load_judge_data(RUNTIME / "day1", checkpoint=CKPT)

    with _role_db(formal, manifest, "val_judge") as con:
        val_ev = _evidence(con, stats, "val_judge")
        val_roots = list(con.execute("SELECT ordinal, uid, statement_id FROM roots WHERE database='baseball' ORDER BY ordinal"))
        root_members = defaultdict(set)
        for uid, sid in con.execute("SELECT root_uid, statement_id FROM members WHERE database='baseball'"):
            root_members[uid].add(sid)
    with _role_db(formal, manifest, "golden") as con:
        gd_ev = _evidence(con, stats, "golden")

    # Deterministic 50/50 root split on unsealed Baseball val_judge (300 support / 300 holdout)
    idx_order = list(range(len(val_roots)))
    random.Random(seed).shuffle(idx_order)
    sup_uids = {val_roots[i][1] for i in idx_order[:support_n]}
    ho_uids = {val_roots[i][1] for i in idx_order[support_n:]}
    sup_sids = set().union(*(root_members[u] for u in sup_uids))
    ho_sids = set().union(*(root_members[u] for u in ho_uids))

    all_bb_sources = judge_data._sources[("val_judge", "baseball")]
    ho_root_sources = tuple(s for s in all_bb_sources if s.item.kind == "root" and s.item.uid in ho_uids)
    ho_sub_sources = tuple(s for s in all_bb_sources if s.item.kind == "subquery" and s.item.uid in ho_uids)
    gd_hockey_sources = judge_data._sources[("golden", "hockey")]
    gd_imdb_sources = judge_data._sources[("golden", "imdb")]
    assert len(ho_root_sources) == 300 and len(ho_sub_sources) == 300
    assert len(gd_hockey_sources) == 500 and len(gd_imdb_sources) == 200

    # Active-dimension collision audit on support split
    sup_multi_sids = [s for s in sorted(sup_sids) if val_ev[s].width >= 2]
    ho_multi_sids = sorted({
        sid for src in (*ho_root_sources, *ho_sub_sources)
        for sid in src.statement_by_native_key.values()
        if val_ev[sid].width >= 2
    })
    gd_multi_sids_hockey = sorted({
        sid for src in gd_hockey_sources
        for sid in src.statement_by_native_key.values()
        if gd_ev[sid].width >= 2
    })
    gd_multi_sids_imdb = sorted({
        sid for src in gd_imdb_sources
        for sid in src.statement_by_native_key.values()
        if gd_ev[sid].width >= 2
    })

    sup_rows = []
    recs, pred_by_uid, layouts = [], {}, {}
    for sid in sup_multi_sids:
        e = val_ev[sid]
        ex = e.example(stats["baseball"])
        q = parse_sql(e.sql, stats["baseball"].schema)
        layout, vec = aligned_price_features(q, ex)
        rec = make_subquery_record(
            str(sid), str(sid), q,
            true_cardinality=int(round(e.truth)),
            aligned_feat_vec=vec,
            model_input=ex,
            database="baseball",
        )
        sup_rows.append(SimpleNamespace(example=ex, record=rec, layout=layout, width=e.width, truth=float(e.truth)))
        recs.append(rec)
        pred_by_uid[rec.uid] = float(np.log(max(1.0, e.baseline)))
        layouts[rec.uid] = layout

    ev_diag = _SupportEvidence(recs, pred_by_uid, layouts)
    hi_recs = [r for r in recs if abs(ev_diag.error[r.uid]) > 1.5]
    col_hi = [r for r in hi_recs if ev_diag.active_collides(r.uid)]
    global_iii = float(len(col_hi) / max(1, len(hi_recs)))
    print(f"[Baseball Diag] sup_roots=300 ({len(sup_rows)} w>=2) | ho_roots=300 ({len(ho_multi_sids)} w>=2) | high(|err|>1.5)={len(hi_recs)} active_III={global_iii:.4f} -> GO", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    # Golden anchor bank (all w>=2 from 500 Hockey + 200 IMDB)
    gd_exs, gd_w = [], []
    for sid, e in sorted(gd_ev.items()):
        if e.width < 2:
            continue
        gd_exs.append(e.example(stats[e.database]))
        gd_w.append(1.0 if e.database == "hockey" else 1.5)

    # Track A: Zero-tuning Stage-1 locked Route-and-Unfold champion
    t_a = perf_counter()
    ru_cfg = default_price_route_and_unfold_config()
    d_a, m_a = fit_route_and_unfold(
        adapter, sup_rows, gd_exs, gd_w, ru_cfg, batch_size=128, golden_extra_weights=3.0
    )
    fit_a_s = round(perf_counter() - t_a, 2)
    r_a = save_lowrank_patch(out_dir / "baseball_track_a_route_unfold.pt", d_a)
    print(f"[Track A] Route-and-Unfold bytes={r_a['bytes']} ({r_a['bytes']/1024:.1f} KB) fit_s={fit_a_s}s", flush=True)

    # Run Track A inference on support, holdout, hockey Golden, imdb Golden
    ho_exs = [val_ev[s].example(stats["baseball"]) for s in ho_multi_sids]
    sup_exs = [r.example for r in sup_rows]
    gd_h_exs = [gd_ev[s].example(stats["hockey"]) for s in gd_multi_sids_hockey]
    gd_i_exs = [gd_ev[s].example(stats["imdb"]) for s in gd_multi_sids_imdb]

    def _predict_batches(exs):
        out = []
        for i in range(0, len(exs), 128):
            out.extend(adapter.predict_cardinalities(exs[i : i + 128]).tolist())
        return np.asarray(out, dtype=np.float64)

    for lname, delta in d_a.items():
        adapter.apply_delta(lname, delta)
    try:
        sup_pred_a = _predict_batches(sup_exs)
        ho_pred_a = _predict_batches(ho_exs)
        gd_h_pred_a = _predict_batches(gd_h_exs)
        gd_i_pred_a = _predict_batches(gd_i_exs)
    finally:
        adapter.rollback()

    ho_map_a = dict(zip(ho_multi_sids, ho_pred_a.tolist(), strict=True))
    gd_h_map_a = dict(zip(gd_multi_sids_hockey, gd_h_pred_a.tolist(), strict=True))
    gd_i_map_a = dict(zip(gd_multi_sids_imdb, gd_i_pred_a.tolist(), strict=True))

    # Track A+B: Zero-backprop isolated residual predicate sketch on Baseball residuals (database="baseball")
    t_b = perf_counter()
    sup_qs = [parse_sql(val_ev[s].sql, stats["baseball"].schema) for s in sup_multi_sids]
    sup_tl = np.asarray([np.log(max(1.0, val_ev[s].truth)) for s in sup_multi_sids], dtype=np.float64)
    sup_bl = np.log(np.maximum(1.0, sup_pred_a))
    sketch = fit_blindspot_sketch(
        sup_qs, sup_bl, sup_tl, database="baseball",
        config=SketchFitConfig(min_samples=20, min_oof_improvement_ratio=0.10),
    )
    fit_b_s = round(perf_counter() - t_b, 2)
    sketch_bytes = sketch.to_bytes()
    (out_dir / "baseball_track_b_sketch.json").write_bytes(sketch_bytes)

    ho_qs = [parse_sql(val_ev[s].sql, stats["baseball"].schema) for s in ho_multi_sids]
    ho_upper = np.asarray([float(val_ev[s].upper) for s in ho_multi_sids], dtype=np.float64)
    t_inf = perf_counter()
    ho_pred_ab, touched_ho = apply_blindspot_sketch_cards(
        ho_pred_a, ho_qs, sketch, database="baseball", upper_bounds=ho_upper
    )
    inf_ms = (perf_counter() - t_inf) * 1000.0 / max(1, len(ho_multi_sids))
    ho_map_ab = dict(zip(ho_multi_sids, ho_pred_ab.tolist(), strict=True))

    # Verify Track B adds exact 0.0 extra perturbation on Hockey & IMDB Golden
    gd_h_qs = [parse_sql(gd_ev[s].sql, stats["hockey"].schema) for s in gd_multi_sids_hockey]
    gd_i_qs = [parse_sql(gd_ev[s].sql, stats["imdb"].schema) for s in gd_multi_sids_imdb]
    _, gh_hits = apply_blindspot_sketch_cards(gd_h_pred_a, gd_h_qs, sketch, database="hockey")
    _, gi_hits = apply_blindspot_sketch_cards(gd_i_pred_a, gd_i_qs, sketch, database="imdb")
    assert gh_hits == 0 and gi_hits == 0, f"Track B perturbed cross-DB Golden: hockey={gh_hits}, imdb={gi_hits}"
    print(f"[Track A+B] sketch entries={len(sketch.entries)} bytes={len(sketch_bytes)} ({len(sketch_bytes)/1024:.1f} KB) fit_s={fit_b_s}s touched={touched_ho}/{len(ho_multi_sids)} overhead={inf_ms:.4f} ms/subq", flush=True)

    # Live PG 13.1 V7 evaluation on pg13-sports-v7 (baseball + hockey) + day2/imdb-replay-r2 (imdb)
    results = {}
    timing = {}
    started_s = started_i = False
    try:
        sports_opts = (
            f"-k {SPORTS_ROOT / 'socket'} -p 55449 "
            "-c listen_addresses= -c shared_preload_libraries=pg_hint_plan "
            "-c default_transaction_read_only=on -c autovacuum=off"
        )
        rs = _pg_cmd(SPORTS_PG_CTL, SPORTS_DATA, "-l", str(out_dir / "pg_sports.log"), "-o", sports_opts, "-w", "start")
        assert rs.returncode == 0, f"Sports PG start failed: {rs.stderr}"
        started_s = True
        imdb_opts = (
            f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = _pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(out_dir / "pg_imdb.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB PG start failed: {ri.stderr}"
        started_i = True

        with closing(_open_sports_client("baseball")) as bb_client, \
             closing(_open_sports_client("hockey")) as hk_client, \
             closing(lt._open_imdb_client()) as im_client:
            cache_bb = _ReplayCache(pg_digest(bb_client.deployment))
            cache_hk = _ReplayCache(pg_digest(hk_client.deployment))
            cache_im = _ReplayCache(pg_digest(im_client.deployment))

            arms = [
                ("price", None, None, None, 0, {"track": "baseline"}),
                ("track_a_wsp", ho_map_a, gd_h_map_a, gd_i_map_a, int(r_a["bytes"]), {
                    "track": "Track A (zero-tuning Route-and-Unfold ΔW)",
                    "fit_s": fit_a_s,
                    "sha256": r_a["sha256"],
                    "uses_backprop": False,
                }),
                ("track_ab_sketch", ho_map_ab, gd_h_map_a, gd_i_map_a, int(r_a["bytes"]) + len(sketch_bytes), {
                    "track": "Track A+B (Route-and-Unfold ΔW + isolated Baseball residual sketch)",
                    "wsp_bytes": int(r_a["bytes"]),
                    "sketch_bytes": len(sketch_bytes),
                    "sketch_entries": len(sketch.entries),
                    "fit_s": round(fit_a_s + fit_b_s, 2),
                    "touched_holdout_subqueries": touched_ho,
                    "sketch_overhead_ms_per_subquery": round(inf_ms, 5),
                    "uses_backprop": False,
                }),
            ]
            base_gd_p50 = None
            for idx, (arm, bb_pred, hk_pred, im_pred, pbytes, meta) in enumerate(arms):
                vr, _, ho_r_rows, ho_r_items = _eval_sources_pg(
                    bb_client, ho_root_sources, bb_pred, len(ho_root_sources), cache_bb, record_cache=(idx == 0)
                )
                vs, _, _, _ = _eval_sources_pg(
                    bb_client, ho_sub_sources, bb_pred, len(ho_sub_sources), cache_bb, record_cache=(idx == 0)
                )
                gh, gh_qv, _, _ = _eval_sources_pg(
                    hk_client, gd_hockey_sources, hk_pred, len(gd_hockey_sources), cache_hk, record_cache=(idx == 0)
                )
                gi, gi_qv, _, _ = _eval_sources_pg(
                    im_client, gd_imdb_sources, im_pred, len(gd_imdb_sources), cache_im, record_cache=(idx == 0)
                )
                pooled_cand = gh_qv["candidate"] + gi_qv["candidate"]
                pooled_base = gh_qv["baseline"] + gi_qv["baseline"]
                cand_p50 = float(np.median(pooled_cand))
                if base_gd_p50 is None:
                    base_gd_p50 = float(np.median(pooled_base))
                r50 = cand_p50 / max(1e-12, base_gd_p50)
                hk_reg = int(gh["plan_regressions"]) if gh.get("plan_regressions") is not None else int(gh.get("plan_regressions_5pct", -1))
                im_reg = int(gi["plan_regressions"]) if gi.get("plan_regressions") is not None else int(gi.get("plan_regressions_5pct", -1))
                g700_reg = hk_reg + im_reg
                results[arm] = {
                    "patch_bytes": pbytes,
                    "meta": meta,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_hockey": gh,
                    "golden_imdb": gi,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "hockey_regressions": hk_reg,
                        "imdb_regressions": im_reg,
                        "q_error_p50_ratio": r50,
                    },
                }
                pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {"p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                qe = vr["q_error"]["candidate"]
                sq = vs["q_error"]["candidate"]
                nc = vr.get("native_coverage", {})
                imp_v = vr.get("plan_improvements_5pct", 0)
                reg_v = vr.get("plan_regressions_5pct") if vr.get("plan_regressions") is None else vr.get("plan_regressions")
                cost_v = vr.get("total_cost_change_pct", 0.0)
                print(
                    f"[Baseball-HO] {arm:16s} ({pbytes/1024:5.1f}KB) | cov={nc.get('verified',0)}/{nc.get('expected',0)} | "
                    f"sqQ99={sq['p99']:6.1f} | rtQ50={qe['p50']:4.2f} rtQ95={qe['p95']:5.1f} rtQ99={qe['p99']:6.1f} | "
                    f"PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={int(imp_v):3d} Reg={int(reg_v):2d} Cost={float(cost_v):+6.2f}% | "
                    f"gd700={g700_reg}/700 r50={r50:.4f}",
                    flush=True,
                )
                if arm in ("track_a_wsp", "track_ab_sketch") and ho_r_rows:
                    print(f"[WallClock-BB] Running warmed ABBA EXPLAIN ANALYZE timing for {arm}...", flush=True)
                    timing[arm] = f5.run_paired_wallclock_timing(bb_client, ho_r_items, ho_r_rows, timeout_ms=15000)
                    print(f"[WallClock-BB] {arm}: {json.dumps(timing[arm])}", flush=True)
    finally:
        if started_i:
            _pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_s:
            _pg_cmd(SPORTS_PG_CTL, SPORTS_DATA, "-m", "fast", "-w", "stop")
        st_s = _pg_cmd(SPORTS_PG_CTL, SPORTS_DATA, "status").returncode
        st_i = _pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "status").returncode
        print(f"[Shutdown] sports={st_s} imdb={st_i}", flush=True)
        assert st_s == 3 and st_i == 3

    report = {
        "schema": 1,
        "scope": "stage3_baseball_5to7table_dualtrack_eval",
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "seed": seed,
        "support_roots": len(sup_uids),
        "holdout_roots": len(ho_uids),
        "active_collision_iii": global_iii,
        "arms": results,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "baseball_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_dir / 'baseball_report.json'} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUNTIME / "stage3-baseball-dualtrack-r1")
    args = p.parse_args()
    run_baseball_dualtrack_eval(args.out)


if __name__ == "__main__":
    main()
