"""Shared PostgreSQL 13.1 V7 evaluation helpers for WSP-Card Universal tools.

Consolidates IMDB PG lifecycle control, crash-resilient per-query replay with automatic
postmaster reconnect, 200-root IMDB Golden auditing, and baseline statement rebasing
across all multi-architecture evaluation scripts.
"""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import subprocess
import time
from time import perf_counter

import numpy as np
import psycopg2

from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.runs.gate1_data import _copy_item, _evidence, _manifest, _role_db, _stats as _day1_stats, load_judge_data
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT_PRICE = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"

IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"
IMDB_SOCKET = RUNTIME / "day2/imdb-replay-r2/socket"


def pg_cmd(pg_ctl: Path, data: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def start_imdb_pg(log_path: Path) -> None:
    opts = (
        f"-k {IMDB_SOCKET} -p 55448 "
        "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
    )
    res = pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-l", str(log_path), "-o", opts, "-w", "start")
    assert res.returncode == 0, f"IMDB PG start failed: {res.stderr}"


def stop_imdb_pg() -> None:
    pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
    assert pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3


def open_imdb_client_retry(max_wait_s: float = 15.0):
    deadline = perf_counter() + max_wait_s
    last_exc = None
    while perf_counter() < deadline:
        try:
            return lt._open_imdb_client()
        except Exception as exc:
            last_exc = exc
            time.sleep(0.5)
    raise RuntimeError(f"IMDB PG did not recover within {max_wait_s}s: {last_exc}")


def rebase_stmts(stmts_d: dict, base_pm: dict[str, float]) -> dict:
    """Rebase ``Statement.baseline`` for width >= 2 to a custom estimator's predictions."""
    return {
        s: exp_mod.Statement(
            st.pg,
            st.truth,
            float(base_pm[s]) if (st.width >= 2 and s in base_pm) else float(st.pg),
            st.upper,
            st.width,
        )
        for s, st in stmts_d.items()
    }


def eval_imdb_resilient(
    stmts,
    roots,
    base_map: dict[str, float],
    cand_map: dict[str, float] | None,
    quota: int,
    cache,
    *,
    record_cache: bool,
    known_baseline_crash_uids: set[str] | None = None,
):
    """Evaluate IMDB PG 13.1 V7 with automatic reconnect on PG backend replay crash."""
    by_kind: dict[str, list[AuditItem]] = {"root": [], "subquery": []}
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
            by_kind[kind].append(AuditItem(uid, "val_judge", kind, sql, rk, truth, base, cand, upper))

    metrics, raw_rows = {}, {}
    client = open_imdb_client_retry()
    try:
        for kind, items in by_kind.items():
            rows: list[dict] = []
            refused = 0
            reasons: dict[str, int] = {}
            for item in items:
                crash_key = f"{kind}:{item.uid}"
                if known_baseline_crash_uids is not None and cand_map is not None and crash_key in known_baseline_crash_uids:
                    refused += 1
                    reasons["pg_backend_segfault_baseline_replay"] = reasons.get("pg_backend_segfault_baseline_replay", 0) + 1
                    continue
                try:
                    r_one, ref_one, reas_one = _native_rows(
                        client, (item,), allow_frozen=False, cache=cache, record_cache=record_cache
                    )
                    rows.extend(r_one)
                    refused += int(ref_one)
                    for rk_s, cnt in (reas_one or {}).items():
                        reasons[rk_s] = reasons.get(rk_s, 0) + int(cnt)
                except (psycopg2.OperationalError, psycopg2.InterfaceError, psycopg2.DatabaseError) as exc:
                    refused += 1
                    rtag = "pg_backend_segfault_replay_finalize"
                    reasons[rtag] = reasons.get(rtag, 0) + 1
                    if known_baseline_crash_uids is not None and cand_map is None:
                        known_baseline_crash_uids.add(crash_key)
                    print(f"[IMDB Resilient] {kind}/{item.uid} triggered PG backend recovery ({type(exc).__name__}); reconnecting...", flush=True)
                    try:
                        client.close()
                    except Exception:
                        pass
                    time.sleep(1.0)
                    client = open_imdb_client_retry()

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
    finally:
        try:
            client.close()
        except Exception:
            pass
    return metrics, raw_rows, by_kind


def load_imdb_golden_context():
    """Load Day-1 200-root IMDB Golden evidence, statement IDs, and audit sources."""
    formal, manifest, _, _ = _manifest(RUNTIME / "day1", CKPT_PRICE, None)
    d1_stats_map = _day1_stats(RUNTIME / "day1", manifest, ("hockey", "imdb"))
    d1_imdb = d1_stats_map["imdb"]
    with _role_db(formal, manifest, "golden") as con:
        gd_ev = _evidence(con, d1_stats_map, "golden")
        gd_sids = sorted({sid for (sid,) in con.execute("SELECT DISTINCT statement_id FROM members WHERE database='imdb'")})
    judge_data = load_judge_data(RUNTIME / "day1", checkpoint=CKPT_PRICE)
    gd_sources = judge_data._sources[("golden", "imdb")]
    return d1_imdb, gd_ev, gd_sids, gd_sources


def eval_imdb_golden_200(
    gd_sources,
    gd_ev,
    base_map_by_sid: dict[str, float],
    cand_map_by_sid: dict[str, float] | None,
) -> dict:
    """Live PG 13.1 V7 evaluation of 200 IMDB Golden roots for any estimator."""
    items = []
    for src in gd_sources:
        item = src.item
        base_c = {
            k: min(float(item.upper_bounds[k]), max(1.0, float(base_map_by_sid.get(sid, item.baseline[k]))))
            if gd_ev[sid].width >= 2 else float(item.baseline[k])
            for k, sid in src.statement_by_native_key.items()
        }
        if cand_map_by_sid is None:
            cand_c = dict(base_c)
        else:
            cand_c = {
                k: min(float(item.upper_bounds[k]), max(1.0, float(cand_map_by_sid.get(sid, base_c[k]))))
                if gd_ev[sid].width >= 2 else float(base_c[k])
                for k, sid in src.statement_by_native_key.items()
            }
        it_base = type(item)(
            item.uid, item.split, item.kind, item.sql, item.root_key,
            item.truth, base_c, cand_c, item.upper_bounds,
        )
        items.append(_copy_item(it_base, cand_c))

    with closing(open_imdb_client_retry()) as client:
        cache = _ReplayCache(pg_digest(client.deployment))
        rows, ref, _reas = _native_rows(client, items, allow_frozen=False, cache=cache, record_cache=True)

    reg = int(sum(1 for r in rows if r["plan_regressed"]))
    chg = int(sum(1 for r in rows if r["plan_changed"]))
    q_b = _summary([_q_error(i.baseline[i.root_key], i.truth[i.root_key]) for i in items])
    q_c = _summary([_q_error(i.candidate[i.root_key], i.truth[i.root_key]) for i in items])
    return {
        "golden_total": len(items),
        "verified": len(rows),
        "refused": int(ref),
        "plan_changes": chg,
        "plan_regressions": reg,
        "q_error_p50_ratio": round(float(q_c["p50"] / max(1e-9, q_b["p50"])), 5),
        "q_p50_base": round(float(q_b["p50"]), 4),
        "q_p50_cand": round(float(q_c["p50"]), 4),
        "q_p99_base": round(float(q_b["p99"]), 2),
        "q_p99_cand": round(float(q_c["p99"]), 2),
    }


__all__ = [
    "CKPT_PRICE",
    "IMDB_DATA",
    "IMDB_PG_CTL",
    "IMDB_SOCKET",
    "PROJECT",
    "RUNTIME",
    "WEIGHT_SHA",
    "eval_imdb_golden_200",
    "eval_imdb_resilient",
    "load_imdb_golden_context",
    "open_imdb_client_retry",
    "pg_cmd",
    "rebase_stmts",
    "start_imdb_pg",
    "stop_imdb_pg",
]
