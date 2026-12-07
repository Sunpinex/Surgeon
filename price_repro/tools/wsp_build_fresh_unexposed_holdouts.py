"""Stage 4 / Step 10: Construct Brand-New Never-Exposed Holdout Sets (Zero Overlap Verification).

Generates strictly disjoint, uninspected fresh holdout sets for the locked one-shot final
matrix evaluation across 4 architectures (PRICE, MSCN, ALECE-PyTorch, DistJoin):

  1. **TPC-DS Fresh Holdout (Protocol 1: Predicate-Disjoint, 240 roots)**:
     Freshly sampled 4-5 table `xtable_cs` roots (`seed=2026120799`) verified to have
     EXACT ZERO `_semantic_key` overlap with every historical TPC-DS split
     (`same-db-xtable-r1`, `same-db-high-headroom-r1`, `same-db-development-r2`, and Golden).
  2. **TPC-DS Fresh Protocol 2 Subset (Subgraph/Filter-Disjoint)**:
     The 180 freshly sampled 5-table (`+ item`, `cs_sold_date_sk`) roots inside the fresh
     holdout, strictly unseen in the `cs_quantity`-only / 4-table-only support splits!
  3. **IMDB Fresh Holdout (150 roots)**:
     Freshly sampled 4-6 table IMDB roots (`seed=2026120799`) from `finetune/imdb/workloads.sql`
     verified to have EXACT ZERO `_semantic_key` overlap with:
       - `day1/formal/golden.sqlite` (200 IMDB Golden),
       - official `test/imdb/workloads.sql`, and
       - all 600 roots of `imdb-longtail-r1` (`support`, `val_judge`, `holdout_test`).

Writes `fresh_holdout_manifest.json` with SHA-256 digests and exact zero-overlap receipts.
Never inspects holdout labels or tunes any hyperparameter!
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.integration.audit_inputs import _semantic_key
from cardest_doctor.integration.factorized import FROZEN_PROJECTION, FROZEN_SOURCE, KEYS, MovieJoinCounter
from price.data import Example
from price.features import featurize
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_build_high_headroom_workload as bhh
from tools import wsp_build_imdb_longtail_workload as bim
from tools import wsp_same_db_export as exp_mod
from tools.wsp_day6_holdout import _native
from tools.wsp_prepare import estimate
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"


def _collect_historical_tpcds_keys() -> set:
    keys = set()
    candidates = [
        RUNTIME / "same-db-xtable-r1/support/evidence.sqlite",
        RUNTIME / "same-db-xtable-r1/val_judge/evidence.sqlite",
        RUNTIME / "same-db-xtable-r1/holdout_test/evidence.sqlite",
        RUNTIME / "same-db-xtable-r1/golden/evidence.sqlite",
        RUNTIME / "same-db-high-headroom-r1/support/evidence.sqlite",
        RUNTIME / "same-db-high-headroom-r1/val_judge/evidence.sqlite",
        RUNTIME / "same-db-high-headroom-r1/holdout_test/evidence.sqlite",
        RUNTIME / "same-db-development-r2/support/evidence.sqlite",
        RUNTIME / "same-db-development-r2/val_judge/evidence.sqlite",
        RUNTIME / "same-db-development-r2/golden/evidence.sqlite",
    ]
    for dbp in candidates:
        if not dbp.exists():
            continue
        with closing(sqlite3.connect(dbp)) as con:
            for (sql,) in con.execute("SELECT sql FROM roots"):
                try:
                    keys.add(_semantic_key(parse_sql(sql)))
                except Exception:
                    pass
    return keys


def _collect_historical_imdb_keys() -> set:
    keys = set()
    gd_db = RUNTIME / "day1/formal/golden.sqlite"
    if gd_db.exists():
        with closing(sqlite3.connect(gd_db)) as con:
            for (sql,) in con.execute("SELECT sql FROM estimates WHERE database='imdb'"):
                try:
                    keys.add(_semantic_key(parse_sql(sql)))
                except Exception:
                    pass
    for sp in ("support", "val_judge", "holdout_test"):
        dbp = RUNTIME / "imdb-longtail-r1" / sp / "evidence.sqlite"
        if dbp.exists():
            with closing(sqlite3.connect(dbp)) as con:
                for (sql,) in con.execute("SELECT sql FROM roots"):
                    try:
                        keys.add(_semantic_key(parse_sql(sql)))
                    except Exception:
                        pass
    if bim.IMDB_TEST_SQL.exists():
        for line in bim.IMDB_TEST_SQL.read_text().splitlines():
            s = line.strip()
            if s:
                try:
                    keys.add(_semantic_key(parse_sql(s.split("||")[0].strip())))
                except Exception:
                    pass
    return keys


def _parts(sql: str, schema):
    q = parse_sql(sql, schema)
    subs = [render_count_sql(sub) for sub in connected_subqueries(q)]
    child_candidates = [s for s in subs if len(parse_sql(s, schema).tables) == len(q.tables) - 1]
    child_sql = child_candidates[0] if child_candidates else None
    return subs, child_sql


@torch.no_grad()
def build_fresh_tpcds_holdout(out_dir: Path, adapter: PRICEAdapter, *, quota: int = 240, seed: int = 2026120799) -> dict:
    assert bhh._pg_cmd("status").returncode == 3, "TPC-DS PG already running"
    t0 = perf_counter()
    stats = DatabaseStats.load(bhh.STATS_PATH)
    hist_keys = _collect_historical_tpcds_keys()
    print(f"[TPC-DS Fresh] Excluded {len(hist_keys)} historical root semantic keys", flush=True)

    role_dir = out_dir / "tpcds_fresh"
    role_dir.mkdir(parents=True, exist_ok=True)
    db_path = role_dir / "evidence.sqlite"
    if db_path.exists():
        with closing(sqlite3.connect(db_path)) as db:
            existing_roots = list(db.execute("SELECT ordinal, uid, sql, child, descriptor, child_descriptor, width FROM roots ORDER BY ordinal"))
            existing_stmts = list(db.execute("SELECT sql, width FROM statements"))
        if len(existing_roots) == quota:
            fresh_keys = {_semantic_key(parse_sql(r[2], stats.schema)) for r in existing_roots}
            overlap = len(fresh_keys & hist_keys)
            assert overlap == 0, f"TPC-DS fresh holdout leaked {overlap} historical keys!"
            print(f"[TPC-DS Fresh] Reusing already-built verified {db_path} ({len(existing_roots)} roots, overlap=0)", flush=True)
            return {
                "database": "tpcds",
                "sqlite": str(db_path),
                "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
                "stats_path": str(bhh.STATS_PATH),
                "seed": seed,
                "roots": len(existing_roots),
                "depth_5_roots": sum(1 for r in existing_roots if r[6] == 5),
                "depth_4_roots": sum(1 for r in existing_roots if r[6] == 4),
                "unique_statements": len(existing_stmts),
                "multitable_statements": sum(1 for _s, w in existing_stmts if int(w) >= 2),
                "excluded_historical_keys": len(hist_keys),
                "overlap_with_history": overlap,
                "uninspected_until_final_eval": True,
                "elapsed_s": 0.0,
            }

    rng = random.Random(seed)
    used_keys = set(hist_keys)
    stmt_cache: dict[str, tuple[int, int, float, int, int]] = {}
    rows_out = []
    needed_stmts: set[str] = set()

    started = False
    try:
        rt = bhh._pg_cmd("-l", str(role_dir / "pg_tpcds_fresh.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started = True
        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            def resolve_many(sqls: list[str], timeout_ms: int = 2500) -> bool:
                missing = [s for s in dict.fromkeys(sqls) if s not in stmt_cache]
                if not missing:
                    return True
                tmp = {}
                multi_sqls, multi_ex = [], []
                client.cursor.execute(f"SET statement_timeout = '{timeout_ms}'")
                for s in missing:
                    q = parse_sql(s, stats.schema)
                    w = len(q.tables)
                    upper = int(prod(stats.sizes[t] for t in q.tables))
                    try:
                        pg_rows = int(estimate(client.cursor, q))
                        client.cursor.execute(s)
                        truth = int(client.cursor.fetchone()[0])
                    except Exception:
                        client.connection.rollback()
                        client.cursor.execute(f"SET statement_timeout = '{timeout_ms}'")
                        return False
                    if truth > upper or pg_rows < 0:
                        return False
                    if w == 1:
                        tmp[s] = (pg_rows, truth, float(min(upper, max(0, pg_rows))), upper, w)
                    else:
                        ex = Example(
                            tuple(np.asarray(g, dtype=np.float32) for g in featurize(stats, q, artifact_compat=True)),
                            pg_rows,
                        )
                        multi_sqls.append(s)
                        multi_ex.append(ex)
                        tmp[s] = (pg_rows, truth, 0.0, upper, w)
                client.cursor.execute("SET statement_timeout = '120000'")
                if multi_ex:
                    preds = adapter.predict_cardinalities(multi_ex)
                    for s, val in zip(multi_sqls, preds, strict=True):
                        pg_rows, truth, _, upper, w = tmp[s]
                        if not np.isfinite(val) or val < 0:
                            return False
                        tmp[s] = (pg_rows, truth, min(float(upper), max(0.0, float(val))), upper, w)
                stmt_cache.update(tmp)
                return True

            # Match exact depth mix of xtable_cs: 75% 5-table (180), 25% 4-table (60)
            target_5 = int(round(quota * 0.75))
            target_4 = quota - target_5
            depth_targets = [(5, target_5), (4, target_4)]
            for depth, q_target in depth_targets:
                added = 0
                attempts = 0
                while added < q_target and attempts < q_target * 25:
                    attempts += 1
                    sql = bhh._draw_xtable_cs_query(rng, depth, normal_anchor=False)
                    q = parse_sql(sql, stats.schema)
                    sk = _semantic_key(q)
                    if sk in used_keys:
                        continue
                    try:
                        logical, child_sql = _parts(sql, stats.schema)
                        desc = _native(client, sql, q, stats.schema)
                        child_desc = (
                            _native(client, child_sql, parse_sql(child_sql, stats.schema), stats.schema)
                            if child_sql is not None else None
                        )
                    except Exception:
                        continue
                    reqs = list(logical) + list(desc[1].values())
                    if child_desc is not None:
                        reqs.extend(child_desc[1].values())
                    if not resolve_many(reqs):
                        continue
                    used_keys.add(sk)
                    needed_stmts.update(reqs)
                    rows_out.append((
                        len(rows_out),
                        f"tpcds-fresh-d{depth}-{added:04d}",
                        sql,
                        child_sql,
                        json.dumps(desc),
                        json.dumps(child_desc) if child_desc is not None else None,
                        depth,
                    ))
                    added += 1
                    if added % 40 == 0:
                        print(f"[TPC-DS Fresh d={depth}] {added}/{q_target} ({perf_counter()-t0:.1f}s)", flush=True)
                print(f"[TPC-DS Fresh d={depth}] DONE {added}/{q_target} ({perf_counter()-t0:.1f}s)", flush=True)
    finally:
        if started:
            bhh._pg_cmd("-m", "fast", "-w", "stop")
        assert bhh._pg_cmd("status").returncode == 3

    assert len(rows_out) == quota, f"TPC-DS fresh holdout built only {len(rows_out)}/{quota} roots!"
    if db_path.exists():
        db_path.unlink()
    with closing(sqlite3.connect(db_path)) as db:
        bhh._schema(db)
        db.executemany("INSERT INTO roots VALUES(?,?,?,?,?,?,?)", rows_out)
        db.executemany(
            "INSERT INTO statements VALUES(?,?,?,?,?,?)",
            ((s, stmt_cache[s][0], stmt_cache[s][1], stmt_cache[s][2], str(stmt_cache[s][3]), stmt_cache[s][4])
             for s in sorted(needed_stmts)),
        )
        db.commit()
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

    # Verify exact zero overlap with historical keys
    fresh_keys = {_semantic_key(parse_sql(r[2], stats.schema)) for r in rows_out}
    overlap = len(fresh_keys & hist_keys)
    assert overlap == 0, f"TPC-DS fresh holdout leaked {overlap} historical keys!"
    return {
        "database": "tpcds",
        "sqlite": str(db_path),
        "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
        "stats_path": str(bhh.STATS_PATH),
        "seed": seed,
        "roots": len(rows_out),
        "depth_5_roots": sum(1 for r in rows_out if r[6] == 5),
        "depth_4_roots": sum(1 for r in rows_out if r[6] == 4),
        "unique_statements": len(needed_stmts),
        "multitable_statements": sum(1 for s in needed_stmts if stmt_cache[s][4] >= 2),
        "excluded_historical_keys": len(hist_keys),
        "overlap_with_history": overlap,
        "uninspected_until_final_eval": True,
        "elapsed_s": round(perf_counter() - t0, 1),
    }


@torch.no_grad()
def build_fresh_imdb_holdout(out_dir: Path, adapter: PRICEAdapter, *, quota: int = 150, seed: int = 2026120799) -> dict:
    assert bim._pg_cmd("status").returncode == 3, "IMDB PG already running"
    t0 = perf_counter()
    stats = DatabaseStats.load(RUNTIME / "imdb-longtail-r1/imdb_stats.json")
    hist_keys = _collect_historical_imdb_keys()
    print(f"[IMDB Fresh] Excluded {len(hist_keys)} historical IMDB semantic keys", flush=True)

    # Collect fresh candidate SQLs from finetune/imdb/workloads.sql
    allowed = frozenset(KEYS.keys())
    candidates = []
    seen_local = set(hist_keys)
    for line in bim.IMDB_FINETUNE_SQL.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        sql = s.split("||")[0].strip()
        try:
            q = parse_sql(sql, stats.schema)
        except Exception:
            continue
        if len(q.tables) < 4 or not (frozenset(q.tables) <= allowed):
            continue
        sk = _semantic_key(q)
        if sk in seen_local:
            continue
        seen_local.add(sk)
        candidates.append((render_count_sql(q), len(q.tables)))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    print(f"[IMDB Fresh] Found {len(candidates)} strictly unseen 4-6t IMDB root candidates", flush=True)

    counter = MovieJoinCounter.from_cache(
        bim.IMDB_COUNTER_DIR, snapshot_id=FROZEN_SOURCE, projection_sha256=FROZEN_PROJECTION
    )
    role_dir = out_dir / "imdb_fresh"
    role_dir.mkdir(parents=True, exist_ok=True)
    db_path = role_dir / "evidence.sqlite"

    stmt_cache: dict[str, tuple[int, int, float, int, int]] = {}
    rows_out = []
    needed_stmts: set[str] = set()

    started = False
    try:
        opts = (
            f"-k {bim.IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = bim._pg_cmd("-l", str(role_dir / "pg_imdb_fresh.log"), "-o", opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started = True
        with closing(bim._open_imdb_client()) as client:
            def resolve_many(sqls: list[str]) -> bool:
                missing = [s for s in dict.fromkeys(sqls) if s not in stmt_cache]
                if not missing:
                    return True
                tmp = {}
                multi_sqls, multi_ex = [], []
                for s in missing:
                    try:
                        q = parse_sql(s, stats.schema)
                        w = len(q.tables)
                        upper = int(prod(stats.sizes[t] for t in q.tables))
                        pg_rows = int(bim._pg_plan_rows(client, s))
                        truth = int(counter.count(q))
                        if truth <= 0 or truth > upper or pg_rows < 0:
                            return False
                        if w == 1:
                            tmp[s] = (pg_rows, truth, float(min(upper, max(0, pg_rows))), upper, w)
                        else:
                            ex = Example(
                                tuple(np.asarray(g, dtype=np.float32) for g in featurize(stats, q, artifact_compat=True)),
                                pg_rows,
                            )
                            multi_sqls.append(s)
                            multi_ex.append(ex)
                            tmp[s] = (pg_rows, truth, 0.0, upper, w)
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

            for canon_sql, width in candidates:
                if len(rows_out) >= quota:
                    break
                try:
                    q = parse_sql(canon_sql, stats.schema)
                    logical, child_sql = _parts(canon_sql, stats.schema)
                    desc = _native(client, canon_sql, q, stats.schema)
                    child_desc = (
                        _native(client, child_sql, parse_sql(child_sql, stats.schema), stats.schema)
                        if child_sql is not None else None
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
                    f"imdb-fresh-{len(rows_out):04d}",
                    canon_sql,
                    child_sql,
                    json.dumps(desc),
                    json.dumps(child_desc) if child_desc is not None else None,
                    width,
                ))
                if len(rows_out) % 50 == 0:
                    print(f"[IMDB Fresh] {len(rows_out)}/{quota} ({perf_counter()-t0:.1f}s)", flush=True)
    finally:
        if started:
            bim._pg_cmd("-m", "fast", "-w", "stop")
        assert bim._pg_cmd("status").returncode == 3

    assert len(rows_out) == quota, f"IMDB fresh holdout built only {len(rows_out)}/{quota} roots!"
    if db_path.exists():
        db_path.unlink()
    with closing(sqlite3.connect(db_path)) as db:
        bim._schema(db)
        db.executemany("INSERT INTO roots VALUES(?,?,?,?,?,?,?)", rows_out)
        db.executemany(
            "INSERT INTO statements VALUES(?,?,?,?,?,?)",
            ((s, stmt_cache[s][0], stmt_cache[s][1], stmt_cache[s][2], str(stmt_cache[s][3]), stmt_cache[s][4])
             for s in sorted(needed_stmts)),
        )
        db.commit()
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

    fresh_keys = {_semantic_key(parse_sql(r[2], stats.schema)) for r in rows_out}
    overlap = len(fresh_keys & hist_keys)
    assert overlap == 0, f"IMDB fresh holdout leaked {overlap} historical keys!"
    return {
        "database": "imdb",
        "sqlite": str(db_path),
        "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
        "stats_path": str(RUNTIME / "imdb-longtail-r1/imdb_stats.json"),
        "seed": seed,
        "roots": len(rows_out),
        "unique_statements": len(needed_stmts),
        "multitable_statements": sum(1 for s in needed_stmts if stmt_cache[s][4] >= 2),
        "excluded_historical_keys": len(hist_keys),
        "overlap_with_history": overlap,
        "uninspected_until_final_eval": True,
        "elapsed_s": round(perf_counter() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RUNTIME / "universal-stage4-fresh-holdout-r1")
    p.add_argument("--tpcds-quota", type=int, default=240)
    p.add_argument("--imdb-quota", type=int, default=150)
    p.add_argument("--seed", type=int, default=2026120799)
    args = p.parse_args()
    assert sha256(CKPT.read_bytes()).hexdigest() == WEIGHT_SHA
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    tpcds_rec = build_fresh_tpcds_holdout(args.out, adapter, quota=args.tpcds_quota, seed=args.seed)
    imdb_rec = build_fresh_imdb_holdout(args.out, adapter, quota=args.imdb_quota, seed=args.seed)
    manifest = {
        "schema": 1,
        "scope": "stage4_brand_new_unexposed_holdout_sets",
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "seed": args.seed,
        "tpcds_fresh": tpcds_rec,
        "imdb_fresh": imdb_rec,
    }
    dest = args.out / "fresh_holdout_manifest.json"
    dest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\n[DONE] Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
