"""Step 4a: Train single-DB TPC-DS MSCN baseline (15,000+ queries, regularized + early stop)
and verify zero-modification WSP-Card surgery + live PG 13.1 V7 plan evaluation."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import Column, Join, Predicate, Query, parse_sql
from price.stats import DatabaseStats
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_mscn_baseline as mscn_train
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters.mscn_adapter import MSCNAdapter
from wsp_card.adapters.mscn_features import JointMSCNFeatures
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.subquery_data import connected_subqueries, make_subquery_record, render_count_sql
from wsp_card.runs.dev_fdkv_surgery import (
    PreFusionStageConfig,
    fit_pre_fusion_sequential,
    save_lowrank_patch,
)
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"
RAW_TPCDS = Path("/var/tmp/ggqo-stage5-tpcds.AIqvSjlW")
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"


def _pg_cmd(*args: str):
    return subprocess.run([str(TPCDS_PG_CTL), "-D", str(TPCDS_DATA), *args], capture_output=True, text=True)


def _read_tpcds_schema() -> dict[str, list[str]]:
    ddl = RAW_TPCDS / "DSGen-software-code-4.0.0/tools/tpcds.sql"
    sql = re.sub(r"--[^\n]*", "", ddl.read_text())
    schema = {}
    for name, body in re.findall(r"create\s+table\s+(\w+)\s*\((.*?)\)\s*;", sql, re.I | re.S):
        cols = []
        for line in body.strip().splitlines():
            item = line.strip().rstrip(",").strip()
            if item and not re.match(r"primary\s+key\s*\(", item, re.I):
                cols.append(item.split()[0])
        schema[name] = cols
    return schema


def _load_table_numeric_columns(table: str, cols: list[str], schema_cols: list[str]) -> dict[str, np.ndarray]:
    positions = [schema_cols.index(c) for c in cols]
    width = len(schema_cols)
    buffers = [[] for _ in cols]
    with (RAW_TPCDS / "data" / f"{table}.dat").open("rb") as src:
        for line in src:
            vals = line.rstrip(b"\r\n").split(b"|")
            if len(vals) == width + 1 and vals[-1] == b"":
                vals.pop()
            for idx, pos in enumerate(positions):
                raw = vals[pos]
                buffers[idx].append(float(raw) if raw else math.nan)
    return {c: np.asarray(buf, dtype=np.float64) for c, buf in zip(cols, buffers, strict=True)}


def _collect_sql_pool(db_paths: list[Path]) -> list[tuple[str, int, int, int]]:
    """Return unique (sql, pg, truth, width) rows across SQLite files."""
    seen = {}
    for path in db_paths:
        if not path.exists():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            for sql, pg, truth, width in db.execute("SELECT sql, pg, truth, width FROM statements"):
                if sql not in seen:
                    seen[sql] = (int(pg), int(truth), int(width))
    return [(sql, *vals) for sql, vals in sorted(seen.items())]


def _extract_tables_cols_joins(sqls: list[str]):
    tables_cols: dict[str, set[str]] = {}
    joins: set[tuple[str, tuple[str, str], tuple[str, str]]] = set()
    for sql in sqls:
        q = parse_sql(sql)
        for t in q.tables:
            tables_cols.setdefault(t, set())
        for p in q.filters:
            tables_cols.setdefault(p.column.table, set()).add(p.column.name)
        for j in q.joins:
            tables_cols.setdefault(j.left.table, set()).add(j.left.name)
            tables_cols.setdefault(j.right.table, set()).add(j.right.name)
            joins.add(("tpcds", (j.left.table, j.left.name), (j.right.table, j.right.name)))
    return {t: sorted(cs) for t, cs in sorted(tables_cols.items())}, sorted(joins)


def eval_mscn_role_pg(client, stmts, roots, ex_map, role: str, adapter: MSCNAdapter | None,
                      base_preds: dict[str, float], quota: int, cache, record_cache: bool):
    cand_preds = {}
    if adapter is not None:
        keys = sorted(ex_map)
        for s in range(0, len(keys), 128):
            batch = keys[s : s + 128]
            vals = adapter.predict_cardinalities([ex_map[k] for k in batch])
            cand_preds.update(zip(batch, map(float, vals), strict=True))

    by_kind = {"root": []}
    if role == "val_judge":
        by_kind["subquery"] = []
    for _ord, uid, root_sql, child_sql, desc, child_desc in roots:
        for kind, sql, raw in [("root", root_sql, desc), ("subquery", child_sql, child_desc)]:
            if raw is None:
                continue
            rk, mapping = json.loads(raw)
            truth = {k: stmts[s].truth for k, s in mapping.items()}
            base = {k: min(float(stmts[s].upper), max(0.0, base_preds.get(s, float(stmts[s].pg)))) for k, s in mapping.items()}
            cand = {
                k: min(float(stmts[s].upper), max(0.0, cand_preds.get(s, base[k])))
                if adapter is not None else base[k]
                for k, s in mapping.items()
            }
            upper = {k: stmts[s].upper for k, s in mapping.items()}
            by_kind[kind].append(AuditItem(uid, role, kind, sql, rk, truth, base, cand, upper))

    metrics = {}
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
    return metrics


def _draw_disjoint_sr_vocab(client, protected_sem: set, target_roots: int = 120, seed: int = 998877) -> list[tuple[str, int, int, int]]:
    """Sample disjoint store_returns width 2..4 statements to guarantee full TPC-DS Golden schema coverage."""
    rng = random.Random(seed)
    all_edges = [
        Join(Column("store_returns", "sr_item_sk"), Column("item", "i_item_sk")),
        Join(Column("store_returns", "sr_returned_date_sk"), Column("date_dim", "d_date_sk")),
        Join(Column("store_returns", "sr_customer_sk"), Column("customer", "c_customer_sk")),
        Join(Column("customer", "c_current_cdemo_sk"), Column("customer_demographics", "cd_demo_sk")),
    ]
    rows: dict[str, tuple[str, int, int, int]] = {}
    client.cursor.execute("SET statement_timeout = '3000'")
    for depth in (2, 3, 4):
        got = 0
        attempts = 0
        joins = tuple(all_edges[: depth - 1])
        tables = tuple(sorted({c.table for j in joins for c in (j.left, j.right)}))
        while got < target_roots // 3 and attempts < 400:
            attempts += 1
            qty_lo = rng.randint(5, 60)
            qty_hi = min(100, qty_lo + rng.randint(15, 40))
            preds = [
                Predicate(Column("store_returns", "sr_return_quantity"), ">=", qty_lo),
                Predicate(Column("store_returns", "sr_return_quantity"), "<=", qty_hi),
                Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(2.0, 50.0), 2)),
            ]
            if "date_dim" in tables:
                preds.append(Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2001)))
            if "customer" in tables:
                preds.append(Predicate(Column("customer", "c_birth_year"), ">=", rng.randint(1925, 1975)))
            q = Query(tables, joins, tuple(preds))
            subqs = [render_count_sql(sq) for sq in connected_subqueries(q)]
            if any(_semantic_key(parse_sql(s)) in protected_sem for s in subqs):
                continue
            ok = True
            batch = []
            for s in subqs:
                if s in rows:
                    continue
                try:
                    client.cursor.execute(s)
                    tr = int(client.cursor.fetchone()[0])
                except Exception:
                    client.connection.rollback()
                    client.cursor.execute("SET statement_timeout = '3000'")
                    ok = False
                    break
                batch.append((s, tr, tr, len(parse_sql(s).tables)))
            if not ok:
                continue
            for item in batch:
                rows[item[0]] = item
            got += 1
    # Also cover depth-5 web_sales + customer_address Golden schema (strictly disjoint from protected_sem)
    ws_edges = [
        Join(Column("web_sales", "ws_item_sk"), Column("item", "i_item_sk")),
        Join(Column("web_sales", "ws_sold_date_sk"), Column("date_dim", "d_date_sk")),
        Join(Column("web_sales", "ws_bill_customer_sk"), Column("customer", "c_customer_sk")),
        Join(Column("customer", "c_current_addr_sk"), Column("customer_address", "ca_address_sk")),
    ]
    for depth in (2, 3, 4):
        got = 0
        attempts = 0
        joins = tuple(ws_edges[: depth - 1])
        tables = tuple(sorted({c.table for j in joins for c in (j.left, j.right)}))
        while got < 15 and attempts < 120:
            attempts += 1
            qty_lo = rng.randint(5, 60)
            qty_hi = min(100, qty_lo + rng.randint(15, 40))
            preds = [
                Predicate(Column("web_sales", "ws_quantity"), ">=", qty_lo),
                Predicate(Column("web_sales", "ws_quantity"), "<=", qty_hi),
                Predicate(Column("item", "i_current_price"), ">=", round(rng.uniform(2.0, 50.0), 2)),
            ]
            if "date_dim" in tables:
                preds.append(Predicate(Column("date_dim", "d_year"), ">=", rng.randint(1998, 2001)))
            if "customer" in tables:
                preds.append(Predicate(Column("customer", "c_birth_year"), ">=", rng.randint(1925, 1975)))
            q = Query(tables, joins, tuple(preds))
            subqs = [render_count_sql(sq) for sq in connected_subqueries(q)]
            if any(_semantic_key(parse_sql(s)) in protected_sem for s in subqs):
                continue
            ok = True
            batch = []
            for s in subqs:
                if s in rows:
                    continue
                try:
                    client.cursor.execute(s)
                    tr = int(client.cursor.fetchone()[0])
                except Exception:
                    client.connection.rollback()
                    client.cursor.execute("SET statement_timeout = '3000'")
                    ok = False
                    break
                batch.append((s, tr, tr, len(parse_sql(s).tables)))
            if not ok:
                continue
            for item in batch:
                rows[item[0]] = item
            got += 1
    # Fast 2-table & 3-table customer <-> customer_address coverage (disjoint from protected_sem)
    ca_joins = (Join(Column("customer", "c_current_addr_sk"), Column("customer_address", "ca_address_sk")),)
    got = 0
    for yr_lo in range(1924, 1990):
        if got >= 30:
            break
        q = Query(
            ("customer", "customer_address"),
            ca_joins,
            (Predicate(Column("customer", "c_birth_year"), ">=", yr_lo),
             Predicate(Column("customer", "c_birth_year"), "<=", yr_lo + 12)),
        )
        s = render_count_sql(q)
        if _semantic_key(parse_sql(s)) in protected_sem or s in rows:
            continue
        client.cursor.execute(s)
        tr = int(client.cursor.fetchone()[0])
        rows[s] = (s, tr, tr, 2)
        got += 1
    client.cursor.execute("SET statement_timeout = '120000'")
    return sorted(rows.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-high-headroom-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "mscn-single-db-tpcds-r1")
    p.add_argument("--holdout-xtable-drift", action="store_true",
                   help="Exclude width >= 3 catalog_sales joins from pre-drift MSCN baseline training (join-depth OOD drift)")
    args = p.parse_args()

    t0 = perf_counter()
    assert _pg_cmd("status").returncode == 3, "TPC-DS PG already running"
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = args.workload.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(wl_receipt["stats_path"])

    # 1. Load target workload splits (val_judge and golden remain strictly protected from MSCN training!)
    sup_stmts, _, _ = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    val_stmts, val_roots, _ = hh.load_role_db(wl_dir / "val_judge/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)
    protected_sem = {_semantic_key(parse_sql(s)) for s in (*val_stmts.keys(), *gd_stmts.keys())}

    # 1b. Collect disjoint store_returns schema coverage (cached to disk, strictly disjoint from protected_sem)
    sr_cache_path = out_dir / "sr_vocab_train_cache_v2.json"
    if sr_cache_path.exists():
        sr_vocab = [tuple(x) for x in json.loads(sr_cache_path.read_text())]
    else:
        res = _pg_cmd("-l", str(out_dir / "pg_tpcds_vocab.log"), "-w", "start")
        assert res.returncode == 0, f"PG start failed: {res.stderr}"
        try:
            plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
            with exp_mod._tpcds(plan) as client:
                sr_vocab = _draw_disjoint_sr_vocab(client, protected_sem)
        finally:
            _pg_cmd("-m", "fast", "-w", "stop")
            assert _pg_cmd("status").returncode == 3
        sr_cache_path.write_text(json.dumps(sr_vocab))
    print(f"[MSCN Data] disjoint store_returns vocab rows={len(sr_vocab)}", flush=True)

    # 2. Gather single-DB TPC-DS training pool (15,000+ unique statements strictly disjoint from val_judge & golden!)
    # Use existing historical TPC-DS exact-count statements + non-drifted low-width prefix of high-headroom support
    # so MSCN has full schema/join vocabulary coverage while still experiencing correlated-range drift on 4-5 table target!
    hist_pool = _collect_sql_pool([
        RUNTIME / "same-db-development-r1/support/evidence.sqlite",
        RUNTIME / "same-db-development-r1/val_judge/evidence.sqlite",
        RUNTIME / "same-db-isolated-r1/support/evidence.sqlite",
    ])
    # Include pre-drift vocabulary rows of support while holding out drifted correlated joins when requested!
    if args.holdout_xtable_drift:
        hh_sup_vocab = [
            (sql, st.pg, st.truth, st.width)
            for sql, st in sorted(sup_stmts.items())
            if st.width <= 2 and not ("cs_sold_date_sk >=" in sql and "d_year" in sql)
        ]
    else:
        hh_sup_vocab = [
            (sql, st.pg, st.truth, st.width)
            for sql, st in sorted(sup_stmts.items())
            if st.width <= 3
        ]
    combined = {}
    for sql, pg, truth, width in (*hist_pool, *hh_sup_vocab, *sr_vocab):
        sem = _semantic_key(parse_sql(sql))
        if sem in protected_sem or sem in combined:
            continue
        combined[sem] = (sql, pg, truth, width)

    all_items = list(combined.values())
    rng = np.random.default_rng(20261206)
    perm = rng.permutation(len(all_items))
    # Cap at 20,000 (18,000 train + 2,000 val) so training is fast (~30s on GPU) and exceeds 15,000+ target
    selected = [all_items[int(i)] for i in perm[: min(20_000, len(all_items))]]
    # Ensure 100% vocabulary coverage in baseline_train: always include hh_sup_vocab and sr_vocab!
    vocab_sqls = {s for s, *_ in (*hh_sup_vocab, *sr_vocab)}
    train_raw = [x for x in all_items if x[0] in vocab_sqls]
    selected_set = {x[0] for x in train_raw}
    other_raw = [x for x in selected if x[0] not in selected_set]
    n_val = min(2000, max(500, len(other_raw) // 9))
    val_raw = other_raw[:n_val]
    train_raw.extend(other_raw[n_val:])
    print(f"[MSCN Data] single-DB TPC-DS train={len(train_raw)}, baseline_val={len(val_raw)}, "
          f"protected_val_stmts={len(val_stmts)}, protected_gd_stmts={len(gd_stmts)}", flush=True)

    # 3. Build single-DB JointMSCNFeatures encoder (pure TPC-DS vocabulary, zero IMDB mixing!)
    all_sqls = [x[0] for x in (*train_raw, *val_raw)] + list(sup_stmts.keys()) + list(val_stmts.keys()) + list(gd_stmts.keys())
    tables_cols, joins = _extract_tables_cols_joins(all_sqls)
    schema = _read_tpcds_schema()
    print(f"[MSCN Encoder] Loading {len(tables_cols)} TPC-DS tables, {len(joins)} join edges...", flush=True)
    db_tables = {t: _load_table_numeric_columns(t, cols, schema[t]) for t, cols in tables_cols.items()}
    encoder = JointMSCNFeatures(
        databases={"tpcds": db_tables},
        joins=joins,
        bits=1000,
        seed=20261206,
        source_sha256=sha256(b"tpcds-sf1-single-db-mscn-v1").hexdigest(),
    )
    print(f"[MSCN Encoder] widths={encoder.widths}, encoding_id={encoder.encoding_id[:16]}", flush=True)

    # 4. Train & freeze single-DB MSCN baseline with weight decay + dropout + cosine LR + early stopping!
    train_recs = [
        {"uid": f"tr_{i:06d}", "database": "tpcds", "sql": sql, "cardinality": float(truth),
         "sources": [f"tr_src_{i:06d}"], "role": "baseline_train"}
        for i, (sql, _pg, truth, _w) in enumerate(train_raw)
    ]
    val_recs = [
        {"uid": f"va_{i:06d}", "database": "tpcds", "sql": sql, "cardinality": float(truth),
         "sources": [f"va_src_{i:06d}"], "role": "baseline_validation"}
        for i, (sql, _pg, truth, _w) in enumerate(val_raw)
    ]
    prot_recs = [
        {"uid": f"pr_{i:06d}", "database": "tpcds", "sql": sql, "sources": [f"pr_src_{i:06d}"], "role": "protected"}
        for i, sql in enumerate(sorted(set(val_stmts.keys()) | set(gd_stmts.keys())))
    ]
    cfg = mscn_train.BaselineConfig(
        hidden=128,
        learning_rate=1.5e-3,
        epochs=100,
        batch_size=128,
        seed=20261206,
        weight_decay=1e-4,
        dropout=0.10,
        early_stopping_patience=12,
        use_cosine_lr=True,
        grad_clip=2.0,
        smooth_l1_beta=0.25,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trained_dir = out_dir / "trained-baseline"
    if (trained_dir / "report.json").exists():
        train_report = json.loads((trained_dir / "report.json").read_text())
        print(f"[MSCN Baseline Reused] val_q={train_report['validation_q_error']}", flush=True)
    else:
        train_report = mscn_train.train_baseline(
            encoder, train_recs, val_recs, prot_recs, trained_dir, config=cfg, device=device,
        )
        print(f"[MSCN Baseline Trained] epochs={train_report['training_epochs']} "
              f"selected={train_report['selected_epoch']} | "
              f"train_q={train_report['train_q_error']} | val_q={train_report['validation_q_error']}", flush=True)

    # 5. Load frozen MSCNAdapter and run ZERO-MODIFICATION WSP-Card surgery (hidden_layer -> output)!
    adapter = MSCNAdapter.from_checkpoint(
        trained_dir / "baseline.pt",
        encoding_id=encoder.encoding_id,
        source_sha256=encoder.source_sha256,
        device=device,
    )
    sup_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in sup_stmts.items() if st.width >= 2}
    val_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in val_stmts.items() if st.width >= 2}
    gd_ex_map = {sql: encoder.encode("tpcds", sql) for sql, st in gd_stmts.items() if st.width >= 2}

    with torch.no_grad():
        sup_keys = sorted(sup_ex_map)
        sup_base_preds = {}
        for s in range(0, len(sup_keys), 128):
            b = sup_keys[s : s + 128]
            sup_base_preds.update(zip(b, map(float, adapter.predict_cardinalities([sup_ex_map[k] for k in b])), strict=True))
        val_keys = sorted(val_ex_map)
        val_base_preds = {}
        for s in range(0, len(val_keys), 128):
            b = val_keys[s : s + 128]
            val_base_preds.update(zip(b, map(float, adapter.predict_cardinalities([val_ex_map[k] for k in b])), strict=True))
        gd_keys = sorted(gd_ex_map)
        gd_base_preds = {}
        for s in range(0, len(gd_keys), 128):
            b = gd_keys[s : s + 128]
            gd_base_preds.update(zip(b, map(float, adapter.predict_cardinalities([gd_ex_map[k] for k in b])), strict=True))

    # Build SupportRows strictly for high-headroom support (width >= 4 target focus + all width >= 2 clean anchors)
    sup_rows = []
    for sql in sup_keys:
        st = sup_stmts[sql]
        q = parse_sql(sql, stats.schema)
        sid = sha256(sql.encode()).hexdigest()
        rec = make_subquery_record(
            sid, 0, q, true_cardinality=st.truth,
            aligned_feat_vec=np.array([0.5], dtype=np.float64), model_input=sup_ex_map[sql], database="tpcds",
        )
        sup_rows.append(SupportRow(sid, "tpcds", rec, sup_ex_map[sql], "mscn", st.truth, sup_base_preds[sql],
                                   sup_base_preds[sql], st.upper, st.width))

    gd_examples = [gd_ex_map[k] for k in gd_keys]
    gd_weights = [1] * len(gd_examples)

    # Zero-modification call to fit_pre_fusion_sequential on MSCNAdapter!
    # Also test lower error_threshold=1.0 in case well-trained MSCN has smaller errors on target
    mscn_arms = {
        "wsp_mscn_seq_safe": [
            PreFusionStageConfig(layer="hidden_layer", rank=8, lam_rel=1e-4, mu_rel=0.25, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=True),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.15, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=True),
        ],
        "wsp_mscn_seq": [
            PreFusionStageConfig(layer="hidden_layer", rank=8, lam_rel=1e-3, mu_rel=0.15, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=True),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-3, mu_rel=0.10, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=True),
        ],
        "wsp_mscn_output_only": [
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.10, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=True),
        ],
        "wsp_mscn_no_P_ablation": [
            PreFusionStageConfig(layer="hidden_layer", rank=8, lam_rel=1e-4, mu_rel=0.25, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=False),
            PreFusionStageConfig(layer="output", rank=1, lam_rel=1e-4, mu_rel=0.15, error_threshold=0.7, max_per_sign=2000, use_soft_nullspace=False),
        ],
    }
    mscn_patches = {}
    for arm, stages in mscn_arms.items():
        deltas, metas = fit_pre_fusion_sequential(
            adapter, sup_rows, gd_examples, gd_weights, stages, head_layer="output", batch_size=128,
        )
        rec = save_lowrank_patch(out_dir / f"{arm}.pt", deltas)
        mscn_patches[arm] = (deltas, metas, int(rec["bytes"]))
        print(f"[MSCN Surgery] {arm:24s} | bytes={rec['bytes']:6d} | stages={len(metas)}", flush=True)

    # 6. Live PG 13.1 V7 verification on val_judge + depth-matched TPC-DS Golden!
    pg_results = {}
    started = False
    try:
        res = _pg_cmd("-l", str(out_dir / "pg_tpcds_mscn.log"), "-w", "start")
        assert res.returncode == 0, f"PG start failed: {res.stderr}"
        started = True
        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for idx, arm in enumerate(["mscn_baseline", *mscn_patches.keys()]):
                active_adapter = None
                pbytes = 0
                if arm != "mscn_baseline":
                    deltas, _, pbytes = mscn_patches[arm]
                    for lname, d in deltas.items():
                        adapter.apply_delta(lname, d)
                    active_adapter = adapter
                try:
                    val_m = eval_mscn_role_pg(client, val_stmts, val_roots, val_ex_map, "val_judge",
                                              active_adapter, val_base_preds, len(val_roots), cache, record_cache=(idx == 0))
                    gd_m = eval_mscn_role_pg(client, gd_stmts, gd_roots, gd_ex_map, "golden",
                                             active_adapter, gd_base_preds, len(gd_roots), cache, record_cache=(idx == 0))
                finally:
                    adapter.rollback()

                vr, vs, gd = val_m["root"], val_m["subquery"], gd_m["root"]
                pg_results[arm] = {"patch_bytes": pbytes, "val_root": vr, "val_subquery": vs, "golden_tpcds": gd}
                b_vs = pg_results["mscn_baseline"]["val_subquery"]["q_error"]["candidate"]
                b_vr = pg_results["mscn_baseline"]["val_root"]["q_error"]["candidate"]
                b_gd = pg_results["mscn_baseline"]["golden_tpcds"]["q_error"]["candidate"]
                print(
                    f"[PG13-MSCN] {arm:22s} ({pbytes:5d}B) | "
                    f"chQ50={vs['q_error']['candidate']['p50']:.2f} chQ99={vs['q_error']['candidate']['p99']:6.1f}"
                    f"({(vs['q_error']['candidate']['p99']/b_vs['p99']-1)*100:+5.1f}%) | "
                    f"rtQ99={vr['q_error']['candidate']['p99']:6.1f}({(vr['q_error']['candidate']['p99']/b_vr['p99']-1)*100:+5.1f}%) "
                    f"rtP99={vr['p_error']['candidate']['p99']:.3f} Imp={vr['plan_improvements_5pct']:2d} "
                    f"Reg={vr['plan_regressions']:2d}(net={vr['net_plan_gain_5pct']:+3d}) Cost={vr['total_cost_change_pct']:+.2f}% | "
                    f"gd500={gd['plan_regressions']}/500 r50={gd['q_error']['candidate']['p50']/b_gd['p50']:.4f}",
                    flush=True,
                )
    finally:
        if started:
            _pg_cmd("-m", "fast", "-w", "stop")
        st = _pg_cmd("status").returncode
        print(f"[Shutdown] tpcds={st}", flush=True)
        assert st == 3

    final = {
        "train_report": train_report,
        "pg_results": pg_results,
        "zero_core_modifications": True,
        "elapsed_s": round(perf_counter() - t0, 1),
    }
    (out_dir / "mscn_surgery_report.json").write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_dir / 'mscn_surgery_report.json'} (total {final['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
