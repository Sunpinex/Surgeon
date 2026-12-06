"""Build high-headroom TPC-DS same-DB workload (support, val_judge, holdout_test) and 2-5 table Golden."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import shutil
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
from price.sql import Column, Join, Predicate, Query, parse_sql
from price.stats import DatabaseStats
from tools import wsp_same_db_export as exp_mod
from tools.wsp_day6_holdout import _native
from tools.wsp_prepare import estimate
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import AuditItem, _q_error, audit_workload
from wsp_card.core.subquery_data import connected_subqueries, render_count_sql

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
STATS_PATH = RUNTIME / "same-db-large-stats-r1/stats.json"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"


def _pg_cmd(*args: str):
    return subprocess.run([str(TPCDS_PG_CTL), "-D", str(TPCDS_DATA), *args], capture_output=True, text=True)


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


def _corr_pair(rng: random.Random, lo: float, hi: float):
    """Correlated amount & tax-inclusive amount windows (balanced overlap & offset)."""
    mode = rng.choice(["overlap_tight", "overlap_mid", "offset_narrow", "wide_overlap"])
    span = hi - lo
    if mode == "overlap_tight":
        w = rng.uniform(0.005, 0.03) * span
        a = rng.uniform(lo, hi - w)
        b = a + w
        c = a * rng.uniform(0.99, 1.03)
        d = b * rng.uniform(1.01, 1.08)
    elif mode == "overlap_mid":
        w = rng.uniform(0.03, 0.12) * span
        a = rng.uniform(lo, hi - w)
        b = a + w
        c = a * rng.uniform(0.98, 1.05)
        d = b * rng.uniform(1.00, 1.09)
    elif mode == "offset_narrow":
        w = rng.uniform(0.01, 0.06) * span
        a = rng.uniform(lo + 0.05 * span, hi - 0.15 * span)
        b = a + w
        shift = rng.choice([-1.15, -0.85, 0.95, 1.35]) * w
        c = max(lo, a + shift)
        d = min(hi * 1.09, c + w)
    else:
        w = rng.uniform(0.10, 0.30) * span
        a = rng.uniform(lo, hi - w)
        b = a + w
        c = a * rng.uniform(0.95, 1.04)
        d = b * rng.uniform(1.00, 1.08)
    return round(a, 2), round(b, 2), round(c, 2), round(d, 2)


YEAR_SK = {
    1998: (2450815, 2451179),
    1999: (2451180, 2451544),
    2000: (2451545, 2451910),
    2001: (2451911, 2452275),
    2002: (2452276, 2452640),
}


def _draw_xtable_cs_query(rng: random.Random, depth: int, *, normal_anchor: bool = False) -> str:
    """Pure w>=2 cross-table correlated catalog_sales + date_dim + item + customer + customer_demographics.

    Every single table has at most one simple range predicate so PostgreSQL w=1 estimates are exact (Q90 ~ 1.0),
    isolating 100% of cardinality error and plan headroom strictly inside multi-table joins (w >= 2).
    """
    if depth == 5:
        tables = ("catalog_sales", "customer", "customer_demographics", "date_dim", "item")
        joins = (
            Join(Column("catalog_sales", "cs_sold_date_sk"), Column("date_dim", "d_date_sk")),
            Join(Column("catalog_sales", "cs_item_sk"), Column("item", "i_item_sk")),
            Join(Column("catalog_sales", "cs_bill_customer_sk"), Column("customer", "c_customer_sk")),
            Join(Column("customer", "c_current_cdemo_sk"), Column("customer_demographics", "cd_demo_sk")),
        )
    else:
        tables = ("catalog_sales", "customer", "customer_demographics", "date_dim")
        joins = (
            Join(Column("catalog_sales", "cs_sold_date_sk"), Column("date_dim", "d_date_sk")),
            Join(Column("catalog_sales", "cs_bill_customer_sk"), Column("customer", "c_customer_sk")),
            Join(Column("customer", "c_current_cdemo_sk"), Column("customer_demographics", "cd_demo_sk")),
        )
    yr = rng.choice([1998, 1999, 2000, 2001, 2002])
    if normal_anchor:
        qty_lo = rng.randint(1, 55)
        qty_hi = min(100, qty_lo + rng.randint(20, 45))
        preds = [
            Predicate(Column("catalog_sales", "cs_quantity"), ">=", qty_lo),
            Predicate(Column("catalog_sales", "cs_quantity"), "<=", qty_hi),
            Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2000)),
            Predicate(Column("customer_demographics", "cd_purchase_estimate"), ">=", rng.choice([500, 1500, 3000, 5000])),
        ]
    else:
        sk_lo, sk_hi = YEAR_SK[yr]
        w = rng.randint(40, 220)
        a = rng.randint(sk_lo, sk_hi - w)
        b = a + w
        preds = [
            Predicate(Column("catalog_sales", "cs_sold_date_sk"), ">=", a),
            Predicate(Column("catalog_sales", "cs_sold_date_sk"), "<=", b),
            Predicate(Column("date_dim", "d_year"), ">=", yr),
            Predicate(Column("date_dim", "d_year"), "<=", yr),
            Predicate(Column("customer_demographics", "cd_purchase_estimate"), ">=", rng.choice([500, 2000, 5000, 7500])),
        ]
    if depth == 5:
        preds.append(Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(5.0, 50.0), 2)))
    return render_count_sql(Query(tables, joins, tuple(preds)))


def _draw_cr_target_query(rng: random.Random, depth: int) -> str:
    """High-headroom PK-indexed catalog_returns + large dims (4 or 5 tables)."""
    if depth == 5:
        tables = ("catalog_returns", "customer", "customer_demographics", "date_dim", "item")
        joins = (
            Join(Column("catalog_returns", "cr_refunded_customer_sk"), Column("customer", "c_customer_sk")),
            Join(Column("customer", "c_current_cdemo_sk"), Column("customer_demographics", "cd_demo_sk")),
            Join(Column("catalog_returns", "cr_item_sk"), Column("item", "i_item_sk")),
            Join(Column("catalog_returns", "cr_returned_date_sk"), Column("date_dim", "d_date_sk")),
        )
    else:
        tables = ("catalog_returns", "customer", "customer_demographics", "date_dim")
        joins = (
            Join(Column("catalog_returns", "cr_refunded_customer_sk"), Column("customer", "c_customer_sk")),
            Join(Column("customer", "c_current_cdemo_sk"), Column("customer_demographics", "cd_demo_sk")),
            Join(Column("catalog_returns", "cr_returned_date_sk"), Column("date_dim", "d_date_sk")),
        )
    a, b, c, d = _corr_pair(rng, 2.0, 2200.0)
    preds = [
        Predicate(Column("catalog_returns", "cr_return_amount"), ">=", a),
        Predicate(Column("catalog_returns", "cr_return_amount"), "<=", b),
        Predicate(Column("catalog_returns", "cr_return_amt_inc_tax"), ">=", c),
        Predicate(Column("catalog_returns", "cr_return_amt_inc_tax"), "<=", d),
        Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2001)),
        Predicate(Column("customer_demographics", "cd_purchase_estimate"), ">=", rng.choice([500, 1500, 3000, 5000, 7000])),
    ]
    if depth == 5:
        preds.append(Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(1.0, 45.0), 2)))
    return render_count_sql(Query(tables, joins, tuple(preds)))


def _draw_golden_depth_query(rng: random.Random, depth: int) -> str:
    """Normal multi-table TPC-DS Golden queries spanning depths 2, 3, 4, and 5 (fast, exact, low Q-error)."""
    if depth == 5:
        joins = (
            Join(Column("web_sales", "ws_item_sk"), Column("item", "i_item_sk")),
            Join(Column("web_sales", "ws_sold_date_sk"), Column("date_dim", "d_date_sk")),
            Join(Column("web_sales", "ws_bill_customer_sk"), Column("customer", "c_customer_sk")),
            Join(Column("customer", "c_current_addr_sk"), Column("customer_address", "ca_address_sk")),
        )
        tables = tuple(sorted({c.table for j in joins for c in (j.left, j.right)}))
        qty_lo = rng.randint(1, 55)
        qty_hi = min(100, qty_lo + rng.randint(20, 45))
        preds = [
            Predicate(Column("web_sales", "ws_quantity"), ">=", qty_lo),
            Predicate(Column("web_sales", "ws_quantity"), "<=", qty_hi),
            Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2000)),
        ]
        if rng.random() < 0.6:
            preds.append(Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(1.0, 40.0), 2)))
        if rng.random() < 0.5:
            preds.append(Predicate(Column("customer", "c_birth_year"), ">=", rng.randint(1925, 1965)))
        return render_count_sql(Query(tables, joins, tuple(preds)))

    all_edges = [
        Join(Column("store_returns", "sr_item_sk"), Column("item", "i_item_sk")),
        Join(Column("store_returns", "sr_returned_date_sk"), Column("date_dim", "d_date_sk")),
        Join(Column("store_returns", "sr_customer_sk"), Column("customer", "c_customer_sk")),
    ]
    joins = tuple(all_edges[: depth - 1])
    tables = tuple(sorted({c.table for j in joins for c in (j.left, j.right)}))
    qty_lo = rng.randint(1, 55)
    qty_hi = min(100, qty_lo + rng.randint(20, 45))
    preds = [
        Predicate(Column("store_returns", "sr_return_quantity"), ">=", qty_lo),
        Predicate(Column("store_returns", "sr_return_quantity"), "<=", qty_hi),
    ]
    if "item" in tables and depth <= 3:
        preds.append(Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(1.0, 40.0), 2)))
    if "date_dim" in tables and rng.random() < 0.8:
        preds.append(Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2000)))
    if "customer" in tables and depth == 4 and rng.random() < 0.5:
        preds.append(Predicate(Column("customer", "c_birth_year"), ">=", rng.randint(1925, 1965)))
    return render_count_sql(Query(tables, joins, tuple(preds)))


def _parts(sql: str):
    root = parse_sql(sql)
    logical = connected_subqueries(root)
    proper = [q for q in logical if 2 <= len(q.tables) < len(root.tables)]
    child = min(proper, key=lambda q: (-len(q.tables), render_count_sql(q))) if proper else None
    return tuple(render_count_sql(q) for q in logical), (render_count_sql(child) if child else None)


@torch.no_grad()
def build_workload(
    out_dir: Path,
    *,
    support_roots: int = 360,
    val_roots: int = 240,
    holdout_roots: int = 240,
    golden_per_depth: int = 125,
    seed: int = 20261206,
    family: str = "cr_corr",
    reuse_golden: Path | None = None,
) -> dict:
    t0 = perf_counter()
    assert _pg_cmd("status").returncode == 3, "TPC-DS PG already running"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = DatabaseStats.load(STATS_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device)

    started = False
    try:
        res = _pg_cmd("-l", str(out_dir / "pg_export.log"), "-w", "start")
        assert res.returncode == 0, f"PG start failed: {res.stdout} {res.stderr}"
        started = True
        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}

        with exp_mod._tpcds(plan) as client:
            stmt_cache: dict[str, tuple[int, int, float, int, int]] = {}  # sql -> (pg, truth, base, upper, width)

            def resolve_many(sql_list: list[str], timeout_ms: int = 2500) -> bool:
                missing = [s for s in dict.fromkeys(sql_list) if s not in stmt_cache]
                if not missing:
                    return True
                work_ex, work_meta = [], []
                client.cursor.execute(f"SET statement_timeout = '{timeout_ms}'")
                for s in missing:
                    q = parse_sql(s, stats.schema)
                    pg_est = estimate(client.cursor, q)
                    try:
                        client.cursor.execute(s)
                        truth = int(client.cursor.fetchone()[0])
                    except Exception:
                        client.connection.rollback()
                        client.cursor.execute(f"SET statement_timeout = '{timeout_ms}'")
                        return False
                    upper = math.prod(stats.sizes[t] for t in q.tables)
                    w = len(q.tables)
                    if w == 1:
                        stmt_cache[s] = (pg_est, truth, float(pg_est), upper, 1)
                    else:
                        feats = tuple(np.asarray(g, dtype=np.float32) for g in featurize(stats, q, artifact_compat=True))
                        work_ex.append(Example(feats, pg_est))
                        work_meta.append((s, pg_est, truth, upper, w))
                client.cursor.execute("SET statement_timeout = '120000'")
                if work_ex:
                    preds = adapter.predict_cardinalities(work_ex)
                    for (s, pg_est, truth, upper, w), pval in zip(work_meta, preds, strict=True):
                        stmt_cache[s] = (pg_est, truth, min(float(upper), max(0.0, float(pval))), upper, w)
                return True

            global_used_roots: set[str] = set()
            role_receipts = {}

            # 1. Target roles: support, val_judge, holdout_test (disjoint SQL roots, same high-headroom family)
            role_specs = [
                ("support", support_roots, seed + 11, False),
                ("val_judge", val_roots, seed + 29, True),
                ("holdout_test", holdout_roots, seed + 47, True),
            ]
            for role, quota, rseed, need_native in role_specs:
                tr = perf_counter()
                rng = random.Random(rseed)
                role_dir = out_dir / role
                role_dir.mkdir(parents=True, exist_ok=True)
                db_path = role_dir / "evidence.sqlite"
                if db_path.exists():
                    with closing(sqlite3.connect(db_path)) as db:
                        ok = db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                        r_count = db.execute("SELECT count(*) FROM roots").fetchone()[0] if ok else 0
                        if ok and r_count == quota:
                            for s, pg_v, tr_v, bs_v, up_v, w_v in db.execute("SELECT * FROM statements"):
                                stmt_cache[s] = (int(pg_v), int(tr_v), float(bs_v), int(up_v), int(w_v))
                            for (rsql,) in db.execute("SELECT sql FROM roots"):
                                global_used_roots.add(rsql)
                            n_st = db.execute("SELECT count(*) FROM statements").fetchone()[0]
                            n_mt = db.execute("SELECT count(*) FROM statements WHERE width >= 2").fetchone()[0]
                            role_receipts[role] = {
                                "roots": int(r_count), "quota": quota, "quota_met": True,
                                "unique_statements": int(n_st), "multitable_statements": int(n_mt),
                                "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
                                "reused": True,
                            }
                            print(f"[Reuse {role}] {json.dumps(role_receipts[role])}", flush=True)
                            continue
                    db_path.unlink()
                selected_rows = []
                needed_sqls: set[str] = set()
                attempts = 0
                while len(selected_rows) < quota and attempts < quota * 15:
                    attempts += 1
                    depth = 5 if (len(selected_rows) % 4 != 3) else 4  # 75% 5-table, 25% 4-table
                    if family == "xtable_cs":
                        is_anchor = (role == "support") and (len(selected_rows) >= int(0.80 * quota))
                        sql = _draw_xtable_cs_query(rng, depth, normal_anchor=is_anchor)
                    else:
                        sql = _draw_cr_target_query(rng, depth)
                    if sql in global_used_roots:
                        continue
                    logical, child = _parts(sql)
                    desc = child_desc = None
                    reqs = list(logical)
                    if need_native:
                        try:
                            desc = _native(client, sql, parse_sql(sql), stats.schema)
                            reqs.extend(desc[1].values())
                            if child is not None:
                                child_desc = _native(client, child, parse_sql(child), stats.schema)
                                reqs.extend(child_desc[1].values())
                        except Exception:
                            continue
                    if not resolve_many(reqs):
                        continue
                    global_used_roots.add(sql)
                    needed_sqls.update(reqs)
                    selected_rows.append((
                        len(selected_rows),
                        f"{role}-cr-{len(selected_rows):04d}",
                        sql, child,
                        json.dumps(desc) if desc is not None else None,
                        json.dumps(child_desc) if child_desc is not None else None,
                        depth,
                    ))
                    if len(selected_rows) % 60 == 0:
                        print(f"[{role}] {len(selected_rows)}/{quota} ({perf_counter() - tr:.1f}s)", flush=True)

                with closing(sqlite3.connect(db_path)) as db:
                    _schema(db)
                    db.executemany("INSERT INTO roots VALUES(?,?,?,?,?,?,?)", selected_rows)
                    db.executemany(
                        "INSERT INTO statements VALUES(?,?,?,?,?,?)",
                        ((s, stmt_cache[s][0], stmt_cache[s][1], stmt_cache[s][2], str(stmt_cache[s][3]), stmt_cache[s][4])
                         for s in sorted(needed_sqls)),
                    )
                    db.commit()
                    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

                role_receipts[role] = {
                    "roots": len(selected_rows),
                    "quota": quota,
                    "quota_met": len(selected_rows) == quota,
                    "unique_statements": len(needed_sqls),
                    "multitable_statements": sum(1 for s in needed_sqls if stmt_cache[s][4] >= 2),
                    "sqlite_sha256": sha256(db_path.read_bytes()).hexdigest(),
                    "elapsed_s": round(perf_counter() - tr, 1),
                }
                print(f"[Done {role}] {json.dumps(role_receipts[role])}", flush=True)

            # 2. Depth-matched (2, 3, 4, 5 table) TPC-DS Golden normal cohort
            tg = perf_counter()
            rng_g = random.Random(seed + 97)
            gd_dir = out_dir / "golden"
            gd_dir.mkdir(parents=True, exist_ok=True)
            gd_path = gd_dir / "evidence.sqlite"
            if reuse_golden is not None and reuse_golden.exists():
                shutil.copy2(reuse_golden, gd_path)
                with closing(sqlite3.connect(gd_path)) as db:
                    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                    gd_cnt = db.execute("SELECT count(*) FROM roots").fetchone()[0]
                    gd_st = db.execute("SELECT count(*) FROM statements").fetchone()[0]
                    gd_mt = db.execute("SELECT count(*) FROM statements WHERE width >= 2").fetchone()[0]
                    by_d = dict(db.execute("SELECT width, count(*) FROM roots GROUP BY width").fetchall())
                role_receipts["golden"] = {
                    "roots": int(gd_cnt),
                    "by_depth": {int(k): int(v) for k, v in sorted(by_d.items())},
                    "quota": 4 * golden_per_depth,
                    "quota_met": int(gd_cnt) == 4 * golden_per_depth,
                    "unique_statements": int(gd_st),
                    "multitable_statements": int(gd_mt),
                    "sqlite_sha256": sha256(gd_path.read_bytes()).hexdigest(),
                    "reused_from": str(reuse_golden),
                }
                print(f"[Reuse golden] {json.dumps(role_receipts['golden'])}", flush=True)
            else:
                if gd_path.exists():
                    gd_path.unlink()
                gd_rows = []
                gd_needed: set[str] = set()
                gd_by_depth = {2: 0, 3: 0, 4: 0, 5: 0}
                for depth in (2, 3, 4, 5):
                    # Depth-aware normal band: <= exp(0.3) for 2-3 tables, <= exp(0.6) (~1.82) for 4-5 tables
                    max_golden_q = math.exp(0.30) if depth <= 3 else math.exp(0.60)
                    attempts = 0
                    while gd_by_depth[depth] < golden_per_depth and attempts < golden_per_depth * 12:
                        attempts += 1
                        sql = _draw_golden_depth_query(rng_g, depth)
                        if sql in global_used_roots:
                            continue
                        if not resolve_many([sql]):
                            continue
                        _, truth, base, _, _ = stmt_cache[sql]
                        if _q_error(base, truth) > max_golden_q:
                            continue
                        logical, _ = _parts(sql)
                        try:
                            desc = _native(client, sql, parse_sql(sql), stats.schema)
                        except Exception:
                            continue
                        reqs = list(logical) + list(desc[1].values())
                        if not resolve_many(reqs):
                            continue
                        global_used_roots.add(sql)
                        gd_needed.update(reqs)
                        gd_rows.append((
                            len(gd_rows),
                            f"golden-d{depth}-{gd_by_depth[depth]:04d}",
                            sql, None, json.dumps(desc), None, depth,
                        ))
                        gd_by_depth[depth] += 1
                        if gd_by_depth[depth] % 40 == 0:
                            print(f"[golden depth={depth}] {gd_by_depth[depth]}/{golden_per_depth} (att={attempts}, {perf_counter() - tg:.1f}s)", flush=True)
                    print(f"[golden depth={depth}] DONE {gd_by_depth[depth]}/{golden_per_depth} (att={attempts}, {perf_counter() - tg:.1f}s)", flush=True)

                with closing(sqlite3.connect(gd_path)) as db:
                    _schema(db)
                    db.executemany("INSERT INTO roots VALUES(?,?,?,?,?,?,?)", gd_rows)
                    db.executemany(
                        "INSERT INTO statements VALUES(?,?,?,?,?,?)",
                        ((s, stmt_cache[s][0], stmt_cache[s][1], stmt_cache[s][2], str(stmt_cache[s][3]), stmt_cache[s][4])
                         for s in sorted(gd_needed)),
                    )
                    db.commit()
                    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)

                role_receipts["golden"] = {
                    "roots": len(gd_rows),
                    "by_depth": gd_by_depth,
                    "quota": 4 * golden_per_depth,
                    "quota_met": len(gd_rows) == 4 * golden_per_depth,
                    "unique_statements": len(gd_needed),
                    "multitable_statements": sum(1 for s in gd_needed if stmt_cache[s][4] >= 2),
                    "sqlite_sha256": sha256(gd_path.read_bytes()).hexdigest(),
                    "elapsed_s": round(perf_counter() - tg, 1),
                }

            # 3. Verify BOTH Full Oracle & PRICE-Scope (w>=2) Oracle Headroom on val_judge ONLY (never inspect holdout_test!)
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
            pe_vals, w2_pe_vals, b_costs, c_costs, o_costs, q_vals = [], [], [], [], [], []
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
                w2_pe_vals.append(bc / max(1e-12, cc))
                q_vals.append(float(row["q_error"]["baseline"]))
                b_costs.append(bc)
                c_costs.append(cc)
                o_costs.append(oc)
            pe_arr = np.asarray(pe_vals, dtype=np.float64)
            w2_arr = np.asarray(w2_pe_vals, dtype=np.float64)
            q_arr = np.asarray(q_vals, dtype=np.float64)
            val_headroom = {
                "verified": len(pe_arr), "refused": refused,
                "pe_gt_1_05_pct": float(np.mean(pe_arr > 1.05) * 100.0),
                "pe_gt_1_20_pct": float(np.mean(pe_arr > 1.20) * 100.0),
                "pe_gt_1_50_pct": float(np.mean(pe_arr > 1.50) * 100.0),
                "w2_oracle_pe_gt_1_20_pct": float(np.mean(w2_arr > 1.20) * 100.0),
                "w2_oracle_imp_5pct": int(np.sum(np.asarray(c_costs) / np.asarray(b_costs) < 1.0 / 1.05)),
                "w2_oracle_reg_5pct": int(np.sum(np.asarray(c_costs) / np.asarray(b_costs) > 1.05)),
                "w2_oracle_total_cost_reduction_pct": float((1.0 - sum(c_costs) / sum(b_costs)) * 100.0),
                "pe_p50": float(np.percentile(pe_arr, 50)),
                "pe_p90": float(np.percentile(pe_arr, 90)),
                "pe_p95": float(np.percentile(pe_arr, 95)),
                "pe_p99": float(np.percentile(pe_arr, 99)),
                "q_p50": float(np.percentile(q_arr, 50)),
                "q_p99": float(np.percentile(q_arr, 99)),
                "oracle_total_cost_reduction_pct": float((1.0 - sum(o_costs) / sum(b_costs)) * 100.0),
            }
            print(f"[Val Oracle Headroom] {json.dumps(val_headroom)}", flush=True)
    finally:
        if started:
            _pg_cmd("-m", "fast", "-w", "stop")
        st = _pg_cmd("status").returncode
        print(f"[Shutdown] tpcds_status={st}", flush=True)
        assert st == 3

    receipt = {
        "schema": 1,
        "scope": "same-db high-headroom TPC-DS workload + 2-5 table depth-matched Golden",
        "stats_path": str(STATS_PATH),
        "stats_sha256": sha256(STATS_PATH.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "seed": seed,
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
    p.add_argument("--out", type=Path, default=RUNTIME / "same-db-high-headroom-r1")
    p.add_argument("--support", type=int, default=360)
    p.add_argument("--val", type=int, default=240)
    p.add_argument("--holdout", type=int, default=240)
    p.add_argument("--golden-per-depth", type=int, default=125)
    p.add_argument("--family", choices=("cr_corr", "xtable_cs"), default="cr_corr")
    p.add_argument("--reuse-golden", type=Path, default=None)
    args = p.parse_args()
    build_workload(args.out, support_roots=args.support, val_roots=args.val,
                   holdout_roots=args.holdout, golden_per_depth=args.golden_per_depth,
                   family=args.family, reuse_golden=args.reuse_golden)


if __name__ == "__main__":
    main()
