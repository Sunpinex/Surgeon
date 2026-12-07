"""Four-benchmark live PostgreSQL 13.1 V7 comparison against canonical CL / model-editing baselines.

Evaluates 5 newly added canonical baselines (plus matched AdamW/LoRA on MSCN) across ALL FOUR
locked benchmarks using identical support splits, identical unlabeled Golden sets, identical
frozen base checkpoints, and identical PG 13.1 V7 native replay + ABBA wall-clock protocols:

  Benchmarks:
    1. ``price_tpcds`` : Official PRICE on ``same-db-xtable-r1/holdout_test`` (240 roots + 700 dual-DB Golden + ABBA)
    2. ``price_imdb``  : Official PRICE on ``imdb-longtail-r1/holdout_test`` (150 roots + 700 dual-DB Golden + 30s ABBA)
    3. ``alece_tpcds`` : Frozen PyTorch ALECE on ``same-db-xtable-r1/holdout_test`` (240 roots + 500 TPC-DS Golden)
    4. ``mscn_tpcds``  : Frozen single-DB MSCN on ``same-db-xtable-r1/holdout_test`` (240 roots + 500 TPC-DS Golden)

  Baselines evaluated:
    - ``pg_native``       : PostgreSQL 13.1 native histogram/MCV cardinality estimator
    - ``ewc_lwf``         : Elastic Weight Consolidation (PNAS'17) + LwF (TPAMI'17)
    - ``adam_nscl_ogd``   : Nullspace-projected backpropagation (Adam-NSCL CVPR'21 / OGD AISTATS'20)
    - ``alphaedit_style`` : Hard-SVD null-space closed-form editing (AlphaEdit ICLR'25 Oral paradigm)
    - ``full_ft_lwf``     : Full-parameter AdamW fine-tuning + unlabeled Golden self-distillation
    - (+ ``mscn_adamw_2layer`` & ``mscn_lora_2layer`` on MSCN to complete the 9-arm matrix)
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
from tools import wsp_alece_longtail_eval as alece_eval
from tools import wsp_baselines as base_lib
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from wsp_card.adapters.alece_adapter import ALECEAdapter
from wsp_card.adapters.alece_features import ALECEFeatures
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import save_lowrank_patch
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_all_pg_stopped() -> None:
    st_t = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "status").returncode
    st_i = lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "status").returncode
    assert st_t == 3, f"TPC-DS PG not stopped (status={st_t})"
    assert st_i == 3, f"IMDB PG not stopped (status={st_i})"


def _eval_pred_map_pg(
    client,
    stmts,
    roots,
    role: str,
    base_map: dict[str, float],
    cand_map: dict[str, float] | None,
    quota: int,
    cache,
    record_cache: bool,
):
    """Evaluate any cardinality map ``sql -> float`` against ``base_map`` on live PG 13.1 V7."""
    by_kind = {"root": []}
    if role == "holdout_test":
        by_kind["subquery"] = []
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: min(float(stmts[s].upper), max(0.0, float(base_map.get(s, stmts[s].baseline)))) for k, s in mapping.items()}
            if cand_map is None:
                cand = dict(base)
            else:
                cand = {k: min(float(stmts[s].upper), max(0.0, float(cand_map.get(s, base[k])))) for k, s in mapping.items()}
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


def _predict_all(adapter, ex_map: dict[str, object], batch_size: int = 128) -> dict[str, float]:
    keys = sorted(ex_map)
    out = {}
    with torch.no_grad():
        for s in range(0, len(keys), batch_size):
            b = keys[s : s + batch_size]
            vals = adapter.predict_cardinalities([ex_map[k] for k in b])
            out.update(zip(b, map(float, vals), strict=True))
    return out


def _print_arm_line(tag: str, arm: str, pbytes: int, vr: dict, vs: dict, gd_str: str) -> None:
    pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {
        "p90": float("nan"), "p95": float("nan"), "p99": float("nan"),
    }
    imp = vr.get("plan_improvements_5pct") or 0
    reg = vr.get("plan_regressions") if vr.get("plan_regressions") is not None else vr.get("plan_regressions_5pct", -1)
    cost = vr.get("total_cost_change_pct") or 0.0
    print(
        f"[{tag:11s}] {arm:18s} ({pbytes/1024:6.1f}KB) | "
        f"sqQ99={vs['q_error']['candidate']['p99']:7.1f} rtQ99={vr['q_error']['candidate']['p99']:7.1f} | "
        f"PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
        f"Imp={int(imp):3d} Reg={int(reg):2d} Cost={float(cost):+6.2f}% | {gd_str}",
        flush=True,
    )


def _fit_common_baselines(
    adapter,
    sup_rows,
    gd_all_ex,
    gd_weights,
    out_dir: Path,
    prefix: str,
    *,
    include_adamw_lora: bool = False,
    ewc_lambda: float = 500.0,
    nscl_lam_rel: float = 1e-4,
    alpha_svd_th: float = 1e-2,
    alpha_err_th: float = 0.7,
) -> dict[str, dict]:
    """Fit EWC+LwF, Adam-NSCL(OGD), AlphaEdit-Style, Full-FT+LwF (+ optional AdamW/LoRA)."""
    arms: dict[str, dict] = {}

    d_ewc, m_ewc = base_lib.fit_ewc_lwf_baseline(
        adapter, sup_rows, gd_all_ex, gd_weights, ewc_lambda=ewc_lambda,
    )
    r_ewc = save_lowrank_patch(out_dir / f"{prefix}_ewc_lwf.pt", d_ewc, max_rank=64)
    arms["ewc_lwf"] = {"kind": "deltas", "payload": d_ewc, "bytes": int(r_ewc["bytes"]), "meta": {**m_ewc, "sha256": r_ewc["sha256"]}}

    d_nscl, m_nscl = base_lib.fit_adam_nscl_ogd_baseline(
        adapter, sup_rows, gd_all_ex, gd_weights, lam_rel=nscl_lam_rel,
    )
    r_nscl = save_lowrank_patch(out_dir / f"{prefix}_adam_nscl_ogd.pt", d_nscl, max_rank=64)
    arms["adam_nscl_ogd"] = {"kind": "deltas", "payload": d_nscl, "bytes": int(r_nscl["bytes"]), "meta": {**m_nscl, "sha256": r_nscl["sha256"]}}

    d_ae, m_ae = base_lib.fit_alphaedit_style_baseline(
        adapter, sup_rows, gd_all_ex, gd_weights, svd_threshold=alpha_svd_th, error_threshold=alpha_err_th,
    )
    r_ae = save_lowrank_patch(out_dir / f"{prefix}_alphaedit_style.pt", d_ae, max_rank=64)
    arms["alphaedit_style"] = {"kind": "deltas", "payload": d_ae, "bytes": int(r_ae["bytes"]), "meta": {**m_ae, "sha256": r_ae["sha256"]}}

    sd_full, full_bytes, m_full = base_lib.fit_full_ft_lwf_baseline(
        adapter, sup_rows, gd_all_ex, gd_weights,
    )
    arms["full_ft_lwf"] = {"kind": "full_state", "payload": sd_full, "bytes": int(full_bytes), "meta": m_full}

    if include_adamw_lora:
        d_ad, m_ad = base_lib.fit_adamw_matched_baseline(adapter, sup_rows, gd_all_ex, gd_weights)
        r_ad = save_lowrank_patch(out_dir / f"{prefix}_adamw_matched.pt", d_ad, max_rank=64)
        arms["adamw_matched"] = {"kind": "deltas", "payload": d_ad, "bytes": int(r_ad["bytes"]), "meta": {**m_ad, "sha256": r_ad["sha256"]}}

        d_lo, m_lo = base_lib.fit_lora_matched_baseline(adapter, sup_rows, gd_all_ex, gd_weights)
        r_lo = save_lowrank_patch(out_dir / f"{prefix}_lora_matched.pt", d_lo, max_rank=16)
        arms["lora_matched"] = {"kind": "deltas", "payload": d_lo, "bytes": int(r_lo["bytes"]), "meta": {**m_lo, "sha256": r_lo["sha256"]}}

    for k, spec in arms.items():
        print(f"[Fit {prefix}] {k:18s} | bytes={spec['bytes']:8d} ({spec['bytes']/1024:7.1f} KB) | fit_s={spec['meta']['fit_s']}s", flush=True)
    return arms


def run_price_benchmark(
    bench_name: str,
    workload_dir: Path,
    out_dir: Path,
    *,
    is_imdb: bool,
    abba_timeout_ms: int,
) -> dict:
    t0 = perf_counter()
    _assert_all_pg_stopped()
    assert _file_sha256(CKPT) == WEIGHT_SHA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    wl_dir = workload_dir.resolve()
    wl_stats = DatabaseStats.load(json.loads((wl_dir / "export_receipt.json").read_text())["stats_path"])
    tpcds_dir = (RUNTIME / "same-db-xtable-r1").resolve()
    tpcds_stats = DatabaseStats.load(json.loads((tpcds_dir / "export_receipt.json").read_text())["stats_path"])

    sup_stmts, _, sup_map = hh.load_role_db(wl_dir / "support/evidence.sqlite", wl_stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, wl_stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", wl_stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(tpcds_dir / "golden/evidence.sqlite", tpcds_stats)

    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_w_bal = [2] * len(gd_tpcds_multi) + [int((6 if is_imdb else 4) * w) for w in imdb_weights]

    fitted = _fit_common_baselines(
        adapter, sup_rows, gd_all_ex, gd_w_bal, out_dir, bench_name,
        ewc_lambda=500.0, nscl_lam_rel=1e-4, alpha_svd_th=1e-2, alpha_err_th=1.0,
    )

    ho_base_map = {s: float(st.baseline) for s, st in ho_stmts.items()}
    ho_pg_map = {s: float(st.pg) for s, st in ho_stmts.items()}

    results = {}
    timing = {}
    started_t = started_i = False
    try:
        rt = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / f"pg_tpcds_{bench_name}.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started_t = True
        imdb_opts = (
            f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(out_dir / f"pg_imdb_{bench_name}.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started_i = True

        plan_t = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan_t) as tpcds_client, closing(lt._open_imdb_client()) as imdb_client:
            ho_client = imdb_client if is_imdb else tpcds_client
            cache_ho = _ReplayCache(pg_digest(ho_client.deployment))
            cache_gd = cache_ho if not is_imdb else _ReplayCache(pg_digest(tpcds_client.deployment))

            # 0. Baseline PRICE (populate replay cache identically)
            ho_m0, _, _, _ = f5.eval_holdout_with_rows(
                ho_client, ho_stmts, ho_roots, ho_map, "holdout_test", None, len(ho_roots), cache_ho, record_cache=True,
            )
            gd_m0, gd_q0, _, _ = f5.eval_holdout_with_rows(
                tpcds_client, gd_stmts, gd_roots, gd_map, "golden", None, len(gd_roots), cache_gd, record_cache=True,
            )
            imdb_m0 = imdb_evaluate(None, pool_root_q_errors=gd_q0)
            results["price_baseline"] = {
                "patch_bytes": 0, "meta": {"method": "baseline"},
                "holdout_root": ho_m0["root"], "holdout_subquery": ho_m0["subquery"],
                "golden_700": {
                    "plan_regressions": int(gd_m0["root"]["plan_regressions"]) + int(imdb_m0["plan_regressions"]),
                    "tpcds_regressions": int(gd_m0["root"]["plan_regressions"]),
                    "imdb_regressions": int(imdb_m0["plan_regressions"]),
                    "q_error_p50_ratio": float(imdb_m0["pooled_700_q_error_p50_ratio"]),
                },
            }
            _print_arm_line(bench_name, "price_baseline", 0, ho_m0["root"], ho_m0["subquery"], "gd700= 0/700 r50=1.0000")

            # 1. PostgreSQL 13.1 Native Estimator
            pg_m, pg_rows, pg_items = _eval_pred_map_pg(
                ho_client, ho_stmts, ho_roots, "holdout_test", ho_base_map, ho_pg_map, len(ho_roots), cache_ho, record_cache=False,
            )
            results["pg_native"] = {
                "patch_bytes": 0, "meta": {"method": "pg_native"},
                "holdout_root": pg_m["root"], "holdout_subquery": pg_m["subquery"], "golden_700": None,
            }
            _print_arm_line(bench_name, "pg_native", 0, pg_m["root"], pg_m["subquery"], "gd700=N/A (PG native)")
            if pg_rows.get("root"):
                print(f"[ABBA {bench_name}] timing pg_native (timeout={abba_timeout_ms}ms)...", flush=True)
                timing["pg_native"] = f5.run_paired_wallclock_timing(ho_client, pg_items["root"], pg_rows["root"], timeout_ms=abba_timeout_ms)
                print(f"[ABBA {bench_name}] pg_native: {json.dumps(timing['pg_native'])}", flush=True)

            # 2..5. Neural continual-learning & model-editing baselines
            for arm, spec in fitted.items():
                full_snap = None
                if spec["kind"] == "deltas":
                    for lname, d in spec["payload"].items():
                        adapter.apply_delta(lname, d)
                else:
                    full_snap = base_lib.apply_full_state_delta(adapter.model, spec["payload"])
                try:
                    predict = adapter.predict_cardinalities
                    ho_m, _, ho_rows, ho_items = f5.eval_holdout_with_rows(
                        ho_client, ho_stmts, ho_roots, ho_map, "holdout_test", predict, len(ho_roots), cache_ho, record_cache=False,
                    )
                    gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(
                        tpcds_client, gd_stmts, gd_roots, gd_map, "golden", predict, len(gd_roots), cache_gd, record_cache=False,
                    )
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                    eval_err = None
                except Exception as exc:
                    eval_err = str(exc)
                    ho_m = gd_m = imdb_m = ho_rows = ho_items = None
                finally:
                    if full_snap is not None:
                        base_lib._restore_state(adapter.model, full_snap)
                    else:
                        adapter.rollback()

                if eval_err is not None:
                    results[arm] = {"patch_bytes": spec["bytes"], "meta": spec["meta"], "status": "diverged_invalid_cardinality", "error": eval_err}
                    print(f"[{bench_name:11s}] {arm:18s} ({spec['bytes']/1024:6.1f}KB) | DIVERGED: {eval_err}", flush=True)
                    continue

                g700_reg = int(gd_m["root"]["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                results[arm] = {
                    "patch_bytes": spec["bytes"], "meta": spec["meta"],
                    "holdout_root": ho_m["root"], "holdout_subquery": ho_m["subquery"],
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gd_m["root"]["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                }
                _print_arm_line(
                    bench_name, arm, spec["bytes"], ho_m["root"], ho_m["subquery"],
                    f"gd700={g700_reg:2d}/700 (t={gd_m['root']['plan_regressions']},i={imdb_m['plan_regressions']}) r50={g700_r50:.4f}",
                )
                if ho_rows.get("root"):
                    print(f"[ABBA {bench_name}] timing {arm} (timeout={abba_timeout_ms}ms)...", flush=True)
                    timing[arm] = f5.run_paired_wallclock_timing(ho_client, ho_items["root"], ho_rows["root"], timeout_ms=abba_timeout_ms)
                    print(f"[ABBA {bench_name}] {arm}: {json.dumps(timing[arm])}", flush=True)
    finally:
        if started_i:
            lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        _assert_all_pg_stopped()

    assert _file_sha256(CKPT) == WEIGHT_SHA
    report = {
        "schema": 1,
        "benchmark": bench_name,
        "workload_dir": str(wl_dir),
        "results": results,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / f"{bench_name}_baselines.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE {bench_name}] Saved {dest} in {report['elapsed_s']}s", flush=True)
    return report


def run_single_db_tpcds_benchmark(bench_name: str, out_dir: Path) -> dict:
    """Run all new baselines on ALECE @ TPC-DS or MSCN @ TPC-DS reusing frozen baseline checkpoints."""
    t0 = perf_counter()
    _assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wl_dir = (RUNTIME / "same-db-xtable-r1").resolve()
    stats = DatabaseStats.load(json.loads((wl_dir / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, _, _ = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)

    if bench_name == "alece_tpcds":
        # Rebuild exact ALECEFeatures from same corpus used for stage3-alece-longtail-r1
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
        ckpt = RUNTIME / "stage3-alece-longtail-r1/alece_baseline.pt"
        adapter = ALECEAdapter.from_checkpoint(
            ckpt, encoding_id=featurizer.encoding_id, source_sha256=featurizer.source_sha256, device=device
        )
        sup_ex_map = {s: featurizer.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
        ho_ex_map = {s: featurizer.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
        gd_ex_map = {s: featurizer.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
        include_adamw_lora = False
        nscl_lam = 1e-5
        alpha_err_th = 0.5
        base_tag = "alece_baseline"
    elif bench_name == "mscn_tpcds":
        trained_dir = RUNTIME / "stage3-mscn-longtail-r4/trained-baseline"
        encoder = JointMSCNFeatures.from_state(json.loads((trained_dir / "encoder-state.json").read_text()))
        adapter = MSCNAdapter.from_checkpoint(
            trained_dir / "baseline.pt",
            encoding_id=encoder.encoding_id,
            source_sha256=encoder.source_sha256,
            device=device,
        )
        sup_ex_map = {s: encoder.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
        ho_ex_map = {s: encoder.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
        gd_ex_map = {s: encoder.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
        include_adamw_lora = True
        nscl_lam = 1e-3
        alpha_err_th = 0.5
        base_tag = "mscn_baseline"
    else:
        raise ValueError(f"Unknown benchmark {bench_name!r}")

    sup_bp = _predict_all(adapter, sup_ex_map)
    ho_bp = _predict_all(adapter, ho_ex_map)
    gd_bp = _predict_all(adapter, gd_ex_map)
    # Fill width=1 entries with native PG estimates (same protocol as alece/mscn eval scripts)
    ho_base_full = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
    gd_base_full = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
    ho_pg_full = {s: float(st.pg) for s, st in ho_stmts.items()}

    sup_rows = []
    for sql in sorted(sup_ex_map):
        st = sup_stmts[sql]
        q = parse_sql(sql, stats.schema)
        sid = sha256(sql.encode()).hexdigest()
        ex = sup_ex_map[sql]
        afv = getattr(ex, "aligned_feat_vec", np.array([0.5], dtype=np.float64))
        rec = make_subquery_record(sid, 0, q, true_cardinality=st.truth, aligned_feat_vec=afv, model_input=ex, database="tpcds")
        sup_rows.append(SupportRow(sid, "tpcds", rec, ex, bench_name, st.truth, sup_bp[sql], sup_bp[sql], st.upper, st.width))

    gd_examples = [gd_ex_map[k] for k in sorted(gd_ex_map)]
    gd_weights = [1.0] * len(gd_examples)

    fitted = _fit_common_baselines(
        adapter, sup_rows, gd_examples, gd_weights, out_dir, bench_name,
        include_adamw_lora=include_adamw_lora, ewc_lambda=500.0, nscl_lam_rel=nscl_lam, alpha_svd_th=1e-2, alpha_err_th=alpha_err_th,
    )

    results = {}
    started_t = False
    try:
        rt = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / f"pg_tpcds_{bench_name}.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started_t = True
        plan_t = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan_t) as client:
            cache = _ReplayCache(pg_digest(client.deployment))

            # 0. Frozen baseline
            ho_m0, _, _ = _eval_pred_map_pg(client, ho_stmts, ho_roots, "holdout_test", ho_base_full, None, len(ho_roots), cache, record_cache=True)
            gd_m0, _, _ = _eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, None, len(gd_roots), cache, record_cache=True)
            base_gd_p50 = float(gd_m0["root"]["q_error"]["candidate"]["p50"])
            results[base_tag] = {
                "patch_bytes": 0, "meta": {"method": "baseline"},
                "holdout_root": ho_m0["root"], "holdout_subquery": ho_m0["subquery"], "golden_tpcds": gd_m0["root"],
            }
            _print_arm_line(bench_name, base_tag, 0, ho_m0["root"], ho_m0["subquery"], "gd500=0/500 r50=1.0000")

            # 1. PG Native
            pg_m, _, _ = _eval_pred_map_pg(client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_pg_full, len(ho_roots), cache, record_cache=False)
            results["pg_native"] = {
                "patch_bytes": 0, "meta": {"method": "pg_native"},
                "holdout_root": pg_m["root"], "holdout_subquery": pg_m["subquery"], "golden_tpcds": None,
            }
            _print_arm_line(bench_name, "pg_native", 0, pg_m["root"], pg_m["subquery"], "gd500=N/A (PG native)")

            # 2..N. Neural baselines
            for arm, spec in fitted.items():
                full_snap = None
                if spec["kind"] == "deltas":
                    for lname, d in spec["payload"].items():
                        adapter.apply_delta(lname, d)
                else:
                    full_snap = base_lib.apply_full_state_delta(adapter.model, spec["payload"])
                try:
                    ho_cand_multi = _predict_all(adapter, ho_ex_map)
                    gd_cand_multi = _predict_all(adapter, gd_ex_map)
                finally:
                    if full_snap is not None:
                        base_lib._restore_state(adapter.model, full_snap)
                    else:
                        adapter.rollback()

                ho_cand_full = {s: ho_cand_multi.get(s, ho_base_full[s]) for s in ho_stmts}
                gd_cand_full = {s: gd_cand_multi.get(s, gd_base_full[s]) for s in gd_stmts}
                ho_m, _, _ = _eval_pred_map_pg(client, ho_stmts, ho_roots, "holdout_test", ho_base_full, ho_cand_full, len(ho_roots), cache, record_cache=False)
                gd_m, _, _ = _eval_pred_map_pg(client, gd_stmts, gd_roots, "golden", gd_base_full, gd_cand_full, len(gd_roots), cache, record_cache=False)
                g_reg = int(gd_m["root"]["plan_regressions_5pct"])
                r50 = float(gd_m["root"]["q_error"]["candidate"]["p50"]) / max(1e-12, base_gd_p50)
                results[arm] = {
                    "patch_bytes": spec["bytes"], "meta": spec["meta"],
                    "holdout_root": ho_m["root"], "holdout_subquery": ho_m["subquery"],
                    "golden_tpcds": gd_m["root"], "golden_500": {"plan_regressions": g_reg, "r50": r50},
                }
                _print_arm_line(bench_name, arm, spec["bytes"], ho_m["root"], ho_m["subquery"], f"gd500={g_reg:2d}/500 r50={r50:.4f}")
    finally:
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        _assert_all_pg_stopped()

    report = {
        "schema": 1,
        "benchmark": bench_name,
        "workload_dir": str(wl_dir),
        "results": results,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / f"{bench_name}_baselines.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE {bench_name}] Saved {dest} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--benchmarks",
        nargs="+",
        default=["price_tpcds", "price_imdb", "alece_tpcds", "mscn_tpcds"],
        choices=["price_tpcds", "price_imdb", "alece_tpcds", "mscn_tpcds"],
    )
    p.add_argument("--out", type=Path, default=RUNTIME / "baseline-comparison-r1")
    args = p.parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"schema": 1, "benchmarks": {}}
    t0 = perf_counter()
    for b in args.benchmarks:
        print(f"\n==================== Running {b} ====================", flush=True)
        if b == "price_tpcds":
            rep = run_price_benchmark(b, RUNTIME / "same-db-xtable-r1", out_dir, is_imdb=False, abba_timeout_ms=10000)
        elif b == "price_imdb":
            rep = run_price_benchmark(b, RUNTIME / "imdb-longtail-r1", out_dir, is_imdb=True, abba_timeout_ms=30000)
        else:
            rep = run_single_db_tpcds_benchmark(b, out_dir)
        summary["benchmarks"][b] = str(out_dir / f"{b}_baselines.json")
    summary["total_elapsed_s"] = round(perf_counter() - t0, 2)
    dest = out_dir / "baseline_comparison_summary.json"
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[ALL DONE] Saved {dest} in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
