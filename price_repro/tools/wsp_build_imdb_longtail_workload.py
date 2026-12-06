"""Build a clean, zero-leakage multi-table IMDB long-tail benchmark on local PG 13.1 V7.

Uses real 3-6 table IMDB queries from ``finetune/imdb/workloads.sql`` (strictly disjoint
from the 200 signed IMDB Golden roots in ``day1/formal/golden.sqlite`` and official
``test/imdb/workloads.sql``), exact ground truth via the cached ``MovieJoinCounter``
factorized projection, and native PG 13.1 V7 descriptors on ``day2/imdb-replay-r2``.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.audit_inputs import _semantic_key
from cardest_doctor.integration.factorized import FROZEN_PROJECTION, FROZEN_SOURCE, KEYS, MovieJoinCounter
from price.data import Example
from price.features import featurize
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools.wsp_day6_holdout import _native
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, _q_error, audit_workload
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
IMDB_STATS_DIR = PROJECT / "price_repro/cardest_doctor_assets/input/datas/statistics/finetune/imdb"
IMDB_FINETUNE_SQL = PROJECT / "price_repro/cardest_doctor_assets/input/datas/workloads/finetune/imdb/workloads.sql"
IMDB_TEST_SQL = PROJECT / "price_repro/artifacts/official/datas/workloads/test/imdb/workloads.sql"
IMDB_COUNTER_DIR = PROJECT / ".runtime/imdb_counter"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"
IMDB_GOLDEN_SQLITE = RUNTIME / "day1/formal/golden.sqlite"
ALLOWED_TABLES = frozenset(KEYS.keys())


def _pg_cmd(*args: str):
    return subprocess.run([str(IMDB_PG_CTL), "-D", str(IMDB_DATA), *args], capture_output=True, text=True)


def _schema(db: sqlite3.Connection):
    db.executescript("""
    CREATE TABLE statements (
        sql TEXT PRIMARY KEY,
        pg INTEGER,
        truth INTEGER,
        baseline REAL,
        upper_decimal TEXT,
        width INTEGER
    );
    CREATE TABLE roots (
        ordinal INTEGER PRIMARY KEY,
        uid TEXT UNIQUE,
        sql TEXT UNIQUE,
        child TEXT,
        descriptor TEXT,
        child_descriptor TEXT,
        width INTEGER
    );
    """)


def _open_imdb_client() -> PilotClient:
    pref = json.loads((IMDB_DATA.parent / "native-preflight.json").read_text())
    os.environ["DOCTOR_PG_ENGINE_MANIFEST"] = str(IMDB_DATA.parent / "replay-engine.json")
    os.environ["PGPASSFILE"] = str(IMDB_DATA.parent / "pgpass")
    cfg = SimpleNamespace(
        db_host=pref["pg_host"],
        db_port=int(pref["pg_port"]),
        db_user=pref["pg_user"],
        db_user_pwd="",
        db=pref["database"],
        timeout_ms=120000,
    )
    return PilotClient(cfg)


def _pg_plan_rows(client: PilotClient, sql: str) -> int:
    star_sql = sql.replace("SELECT COUNT(*) ", "SELECT * ", 1) if sql.startswith("SELECT COUNT(*) ") else sql
    client.cursor.execute("SAVEPOINT imdb_est_sp")
    try:
        client.cursor.execute("EXPLAIN (FORMAT JSON) " + star_sql)
        plan = client.cursor.fetchone()[0]
        if isinstance(plan, str):
            plan = json.loads(plan)
        return max(1, int(plan[0]["Plan"]["Plan Rows"]))
    finally:
        client.cursor.execute("RELEASE SAVEPOINT imdb_est_sp")


def _parts(sql: str, schema):
    root = parse_sql(sql, schema)
    logical = connected_subqueries(root)
    only = [q for q in logical if 2 <= len(q.tables) < len(root.tables)]
    child = min(only, key=lambda q: (-len(q.tables), render_count_sql(q))) if only else None
    return tuple(render_count_sql(q) for q in logical), (render_count_sql(child) if child else None)


def _load_forbidden_keys(schema) -> set[str]:
    forbidden: set[str] = set()
    # 1. All 200 signed IMDB Golden roots in day1/formal/golden.sqlite
    with closing(sqlite3.connect(IMDB_GOLDEN_SQLITE)) as db:
        for (sql,) in db.execute(
            "SELECT e.sql FROM roots r JOIN estimates e ON r.statement_id=e.statement_id WHERE r.database='imdb'"
        ):
            try:
                forbidden.add(_semantic_key(parse_sql(sql, schema)))
            except Exception:
                pass
    # 2. All official test/imdb/workloads.sql queries
    for line in IMDB_TEST_SQL.read_text(encoding="utf-8").splitlines():
        sql_part = line.split("||", 1)[0].strip()
        if not sql_part:
            continue
        try:
            forbidden.add(_semantic_key(parse_sql(sql_part, schema)))
        except Exception:
            pass
    return forbidden


@torch.no_grad()
def build_imdb_workload(
    out_dir: Path,
    *,
    support_roots: int = 300,
    val_roots: int = 150,
    holdout_roots: int = 150,
    min_width: int = 4,
    seed: int = 20261206,
    min_pg_q_hint: float = 1.0,
) -> dict:
    t0 = perf_counter()
    assert _pg_cmd("status").returncode == 3, "IMDB PG already running"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = DatabaseStats.from_official(IMDB_STATS_DIR)
    stats_json_path = out_dir / "imdb_stats.json"
    stats.save(stats_json_path)
    counter = MovieJoinCounter.from_cache(
        IMDB_COUNTER_DIR, snapshot_id=FROZEN_SOURCE, projection_sha256=FROZEN_PROJECTION
    )
    forbidden = _load_forbidden_keys(stats.schema)
    print(f"[Init] IMDB stats loaded, forbidden_keys={len(forbidden)}", flush=True)

    # Fast pre-scan finetune/imdb/workloads.sql using file-provided cardinality hints first,
    # then verify exact truth via MovieJoinCounter ONLY on the shuffled working sample!
    raw_pool = []
    seen_keys = set(forbidden)
    for line in IMDB_FINETUNE_SQL.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("||")
        if len(parts) < 3:
            continue
        try:
            tr_hint = float(parts[1])
            pg_hint = max(1.0, float(parts[2]))
        except Exception:
            continue
        if tr_hint < 10.0:
            continue
        q_hint = max(pg_hint / tr_hint, tr_hint / pg_hint)
        if q_hint < min_pg_q_hint:
            continue
        raw_sql = parts[0].strip()
        try:
            q = parse_sql(raw_sql, stats.schema)
        except Exception:
            continue
        if len(q.tables) < min_width or not set(q.tables) <= ALLOWED_TABLES:
            continue
        skey = _semantic_key(q)
        if skey in seen_keys:
            continue
        try:
            featurize(stats, q, artifact_compat=True)
        except Exception:
            continue
        seen_keys.add(skey)
        raw_pool.append((render_count_sql(q), len(q.tables), q_hint))

    print(f"[FastScan] Disjoint featurizable IMDB w>={min_width} star pool (q_hint>={min_pg_q_hint}): {len(raw_pool)}", flush=True)
    rng = random.Random(seed)
    rng.shuffle(raw_pool)

    total_needed = support_roots + val_roots + holdout_roots
    candidates = []
    for canon_sql, width, q_hint in raw_pool:
        if len(candidates) >= int(total_needed * 1.4) + 50:
            break
        try:
            truth = int(counter.count(parse_sql(canon_sql, stats.schema)))
        except Exception:
            continue
        if truth > 0:
            candidates.append((canon_sql, width, truth, q_hint))
    print(f"[CounterVerified] Verified exact MovieJoinCounter candidates: {len(candidates)} in {perf_counter()-t0:.1f}s", flush=True)
    if len(candidates) < total_needed:
        raise RuntimeError(f"Only {len(candidates)} eligible IMDB candidates, need {total_needed}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    stmt_cache: dict[str, tuple[int, int, float, int, int]] = {}  # sql -> (pg, truth, baseline, upper, width)
    role_quotas = {"support": support_roots, "val_judge": val_roots, "holdout_test": holdout_roots}
    role_receipts = {}

    started = False
    try:
        opts = (
            f"-k {IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        r = _pg_cmd("-l", str(out_dir / "pg_imdb_build.log"), "-o", opts, "-w", "start")
        assert r.returncode == 0, f"IMDB PG start failed: {r.stderr}"
        started = True

        with closing(_open_imdb_client()) as client:
            def resolve_many(sqls: list[str]) -> bool:
                missing = [s for s in set(sqls) if s not in stmt_cache]
                if not missing:
                    return True
                multi_ex, multi_sqls = [], []
                tmp = {}
                for s in missing:
                    try:
                        q = parse_sql(s, stats.schema)
                        truth = int(counter.count(q))
                        pg_rows = _pg_plan_rows(client, s)
                        upper = int(prod(stats.sizes[t] for t in q.tables))
                        w = len(q.tables)
                        if w >= 2:
                            groups = featurize(stats, q, artifact_compat=True)
                            multi_ex.append(Example(tuple(np.asarray(g, dtype=np.float32) for g in groups), pg_rows))
                            multi_sqls.append(s)
                            tmp[s] = (pg_rows, truth, None, upper, w)
                        else:
                            tmp[s] = (pg_rows, truth, float(pg_rows), upper, w)
                    except Exception:
                        return False
                if multi_ex:
                    preds = adapter.predict_cardinalities(multi_ex)
                    for s, val in zip(multi_sqls, preds, strict=True):
                        pg_rows, truth, _, upper, w = tmp[s]
                        if not np.isfinite(val) or val < 0:
                            return False
                        tmp[s] = (pg_rows, truth, min(float(upper), max(0.0, float(val))), upper, w)
                stmt_cache.update(tmp)
                return True

            # Score root PRICE predictions on a working pool so we get natural heavy-tail distribution
            # without touching holdout_test labels for tuning (identical structural pool split cleanly 3 ways!)
            cursor = 0
            for role, quota in role_quotas.items():
                tr = perf_counter()
                role_dir = out_dir / role
                role_dir.mkdir(parents=True, exist_ok=True)
                rows_out = []
                needed_stmts: set[str] = set()
                while len(rows_out) < quota and cursor < len(candidates):
                    canon_sql, width, _truth, _qh = candidates[cursor]
                    cursor += 1
                    try:
                        q = parse_sql(canon_sql, stats.schema)
                        logical, child_sql = _parts(canon_sql, stats.schema)
                        desc = _native(client, canon_sql, q, stats.schema)
                        child_desc = (
                            _native(client, child_sql, parse_sql(child_sql, stats.schema), stats.schema)
                            if child_sql is not None
                            else None
                        )
                    except Exception:
                        continue
                    reqs = list(logical) + list(desc[1].values())
                    if child_desc is not None:
                        reqs.extend(child_desc[1].values())
                    if not resolve_many(reqs):
                        continue
                    needed_stmts.update(reqs)
                    rows_out.append((
                        len(rows_out),
                        f"imdb-{role}-{len(rows_out):04d}",
                        canon_sql,
                        child_sql,
                        json.dumps(desc),
                        json.dumps(child_desc) if child_desc is not None else None,
                        width,
                    ))
                    if len(rows_out) % 50 == 0:
                        print(f"[{role}] {len(rows_out)}/{quota} (cursor={cursor}, {perf_counter()-tr:.1f}s)", flush=True)

                db_path = role_dir / "evidence.sqlite"
                if db_path.exists():
                    db_path.unlink()
                with closing(sqlite3.connect(db_path)) as db:
                    _schema(db)
                    db.executemany("INSERT INTO roots VALUES(?,?,?,?,?,?,?)", rows_out)
                    db.executemany(
                        "INSERT INTO statements VALUES(?,?,?,?,?,?)",
                        ((s, stmt_cache[s][0], stmt_cache[s][1], stmt_cache[s][2], str(stmt_cache[s][3]), stmt_cache[s][4])
                         for s in sorted(needed_stmts)),
                    )
                    db.commit()
                    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

                role_receipts[role] = {
                    "roots": len(rows_out),
                    "quota": quota,
                    "quota_met": len(rows_out) == quota,
                    "unique_statements": len(needed_stmts),
                    "multitable_statements": sum(1 for s in needed_stmts if stmt_cache[s][4] >= 2),
                    "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
                    "elapsed_s": round(perf_counter() - tr, 1),
                }
                print(f"[{role}] DONE {role_receipts[role]}", flush=True)

            # Audit baseline Q/P & Oracle headroom strictly on val_judge ONLY (never inspect holdout_test!)
            val_items = []
            with closing(sqlite3.connect(out_dir / "val_judge/evidence.sqlite")) as db:
                for _ord, uid, sql, _ch, desc_raw, _cd, _w in db.execute("SELECT * FROM roots ORDER BY ordinal"):
                    rk, mapping = json.loads(desc_raw)
                    truth_m = {k: stmt_cache[s][1] for k, s in mapping.items()}
                    base_m = {k: stmt_cache[s][2] for k, s in mapping.items()}
                    w2_cand = {k: (float(stmt_cache[s][1]) if stmt_cache[s][4] >= 2 else float(stmt_cache[s][2]))
                               for k, s in mapping.items()}
                    upper_m = {k: stmt_cache[s][3] for k, s in mapping.items()}
                    val_items.append(AuditItem(uid, "val_judge", "root", sql, rk, truth_m, base_m, w2_cand, upper_m))
            pe_vals, b_costs, c_costs, o_costs, q_vals = [], [], [], [], []
            refused = 0
            for item in val_items:
                try:
                    row = audit_workload(client, (item,), allow_frozen=False).private_rows[0]
                except Exception:
                    refused += 1
                    continue
                bc = float(row["true_costs"]["baseline"])
                cc = float(row["true_costs"]["candidate"])
                oc = float(row["true_costs"]["truth"])
                pe_vals.append(float(row["p_error"]["baseline"]))
                q_vals.append(float(row["q_error"]["baseline"]))
                b_costs.append(bc)
                c_costs.append(cc)
                o_costs.append(oc)
            pe_arr = np.asarray(pe_vals, dtype=np.float64)
            q_arr = np.asarray(q_vals, dtype=np.float64)
            val_headroom = {
                "verified": len(pe_arr), "refused": refused,
                "q_p50": float(np.percentile(q_arr, 50)),
                "q_p90": float(np.percentile(q_arr, 90)),
                "q_p95": float(np.percentile(q_arr, 95)),
                "q_p99": float(np.percentile(q_arr, 99)),
                "q_max": float(np.max(q_arr)),
                "pe_p50": float(np.percentile(pe_arr, 50)),
                "pe_p90": float(np.percentile(pe_arr, 90)),
                "pe_p95": float(np.percentile(pe_arr, 95)),
                "pe_p99": float(np.percentile(pe_arr, 99)),
                "w2_oracle_imp_5pct": int(np.sum(np.asarray(c_costs) / np.asarray(b_costs) < 1.0 / 1.05)),
                "w2_oracle_total_cost_reduction_pct": float((1.0 - sum(c_costs) / sum(b_costs)) * 100.0),
                "oracle_total_cost_reduction_pct": float((1.0 - sum(o_costs) / sum(b_costs)) * 100.0),
            }
            print(f"[IMDB val_judge Headroom] {json.dumps(val_headroom)}", flush=True)
    finally:
        if started:
            _pg_cmd("-m", "fast", "-w", "stop")
        st = _pg_cmd("status").returncode
        print(f"[Shutdown] imdb_status={st}", flush=True)
        assert st == 3

    receipt = {
        "schema": 1,
        "scope": "multi-table IMDB long-tail benchmark (strictly disjoint from 200 IMDB Golden & test/imdb)",
        "database": "imdb",
        "stats_path": str(stats_json_path),
        "stats_sha256": sha256(stats_json_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "seed": seed,
        "min_width": min_width,
        "roles": role_receipts,
        "val_judge_oracle_headroom": val_headroom,
        "holdout_test_uninspected": True,
        "elapsed_s": round(perf_counter() - t0, 1),
    }
    (out_dir / "export_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"[Saved] {out_dir / 'export_receipt.json'}", flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUNTIME / "imdb-longtail-r1")
    p.add_argument("--support", type=int, default=300)
    p.add_argument("--val", type=int, default=150)
    p.add_argument("--holdout", type=int, default=150)
    p.add_argument("--min-width", type=int, default=4)
    p.add_argument("--min-pg-q-hint", type=float, default=1.0)
    args = p.parse_args()
    build_imdb_workload(
        args.out,
        support_roots=args.support,
        val_roots=args.val,
        holdout_roots=args.holdout,
        min_width=args.min_width,
        min_pg_q_hint=args.min_pg_q_hint,
    )


if __name__ == "__main__":
    main()
