"""QueryFormer (VLDB 2022) Dual-Database Live PG 13.1 V7 Evaluation Suite.

Evaluates PyTorch QueryFormer (physical PG ``EXPLAIN (FORMAT JSON)`` plan trees +
50-bin column histograms + 1,000-row table sample bitmaps + original Sigmoid readout)
across BOTH heterogeneous databases using strictly model-agnostic WSP-Card components:
  1. TPC-DS (``same-db-xtable-r1`` support -> brand-new ``tpcds_fresh`` 240 roots + 500 Golden)
  2. IMDB   (``imdb-longtail-r1`` support -> ``holdout_test`` 150 + brand-new ``imdb_fresh`` 150 + 200 Golden)

Zero model-specific surgery presets:
  - Track A uses the universal zero-backprop ``auto_calibrate_pre_fusion()`` engine
    through QueryFormer's nonlinear ``Sigmoid`` readout via two-sided finite differences.
  - Pure blackbox Track B & Track A+B reuse the locked universal ``FactorizedSoftNullspaceSketch``.
  - Canonical gradient & continual-learning baselines run via generic ``forward_grad()``.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psycopg2
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.integration.audit_inputs import _semantic_key
from cardest_doctor.integration.factorized import (
    FROZEN_PROJECTION,
    FROZEN_SOURCE,
    KEYS as IMDB_KEYS,
    MovieJoinCounter,
)
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_baselines as base_lib
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_distjoin_imdb as dj_mod
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from tools.wsp_high_headroom_step2_eval import SupportRow
from tools.wsp_pg_eval_common import (
    CKPT_PRICE,
    RUNTIME,
    WEIGHT_SHA,
    eval_imdb_golden_200,
    eval_imdb_resilient,
    load_imdb_golden_context,
    open_imdb_client_retry,
    rebase_stmts,
    start_imdb_pg,
    stop_imdb_pg,
)
from wsp_card.adapters.queryformer_adapter import (
    QueryFormer,
    QueryFormerAdapter,
    QueryFormerConfig,
    collate_queryformer_batch,
)
from wsp_card.adapters.queryformer_features import (
    QueryFormerExample,
    QueryFormerFeatures,
    extract_or_load_pg_plans,
    extract_or_load_table_samples,
)
from wsp_card.core.factorized_sketch import (
    FactorizedSketchConfig,
    apply_factorized_sketch_cards,
    fit_factorized_soft_nullspace_sketch,
    save_factorized_sketch,
)
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    AutoCalibrateConfig,
    PreFusionStageConfig,
    auto_calibrate_pre_fusion,
    fit_pre_fusion_sequential,
    save_lowrank_patch,
)
from wsp_card.core.router import RouterConfig, UniversalCausalRouter
from wsp_card.core.subquery_data import make_subquery_record, render_count_sql
from wsp_card.runs.gate3_judge import _ReplayCache

FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
IMDB_DIR = RUNTIME / "imdb-longtail-r1"
IMDB_FINETUNE_SQL = PROJECT / "price_repro/cardest_doctor_assets/input/datas/workloads/finetune/imdb/workloads.sql"
IMDB_COUNTER_DIR = PROJECT / ".runtime/imdb_counter"
IMDB_ALLOWED_TABLES = frozenset(IMDB_KEYS.keys())

LOCKED_FACTORIZED_CFG = FactorizedSketchConfig(
    lam_rel=1e-3,
    mu_rel=1.0,
    deadzone_threshold=1.0,
    anchor_weight=3.0,
    output_deadzone=0.90,
    min_pair_col_cooccur=15,
    min_same_table_col_cooccur=15,
    min_cross_table_col_cooccur=15,
    use_soft_nullspace=True,
)


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _connect_tpcds_ro():
    prov = json.loads((RUNTIME / "same-db-tpcds-v7-r1/provision_receipt.json").read_text())
    cfg = prov["config"]
    os.environ["PGPASSFILE"] = str(RUNTIME / "same-db-tpcds-v7-r1/unused-password-file")
    return psycopg2.connect(
        host=str(cfg["db_host"]),
        port=int(cfg["db_port"]),
        user=str(cfg["db_user"]),
        dbname=str(cfg["db"]),
    )


def _connect_imdb_ro():
    pref = json.loads((RUNTIME / "day2/imdb-replay-r2/native-preflight.json").read_text())
    os.environ["PGPASSFILE"] = str(RUNTIME / "day2/imdb-replay-r2/pgpass")
    return psycopg2.connect(
        host=str(pref["pg_host"]),
        port=int(pref["pg_port"]),
        user=str(pref["pg_user"]),
        dbname=str(pref["database"]),
    )


def _warmed_predict_all(adapter: QueryFormerAdapter, ex_map: dict[str, QueryFormerExample], batch_size: int = 128):
    keys = sorted(ex_map)
    if not keys:
        return {}, 0.0
    _ = adapter.predict_cardinalities([ex_map[k] for k in keys[: min(32, len(keys))]])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = perf_counter()
    out = bbe._predict_all(adapter, ex_map, batch_size=batch_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (perf_counter() - t0) * 1000.0


def _apply_deltas(adapter: QueryFormerAdapter, deltas: dict[str, torch.Tensor] | None) -> None:
    adapter.rollback()
    if deltas:
        for lname, dw in deltas.items():
            adapter.apply_delta(lname, dw)


def _train_or_load_queryformer(
    train_examples: list[QueryFormerExample],
    train_truths: list[float],
    feat: QueryFormerFeatures,
    ckpt_dir: Path,
    *,
    device: torch.device,
    epochs: int = 70,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 42,
) -> tuple[QueryFormerAdapter, dict]:
    """Train or reload frozen PyTorch QueryFormer (original Sigmoid normalized readout)."""
    ckpt_path = ckpt_dir / "queryformer_baseline.pt"
    state_path = ckpt_dir / "featurizer_state.json"
    info_path = ckpt_dir / "train_info.json"

    if ckpt_path.exists() and info_path.exists():
        adapter = QueryFormerAdapter.from_checkpoint(
            ckpt_path,
            encoding_id=feat.encoding_id,
            source_sha256=feat.source_sha256,
            device=device,
        )
        info = json.loads(info_path.read_text())
        info["reloaded_from_cache"] = True
        return adapter, info

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(feat.to_state(), indent=2), encoding="utf-8")

    t0 = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    y_all = np.log1p(np.maximum(0.0, np.asarray(train_truths, dtype=np.float64)))
    log_max = float(max(22.0, float(np.max(y_all)) + 3.0))

    cfg = QueryFormerConfig(
        **feat.vocab_sizes,
        embed_size=64,
        d_model=256,
        num_heads=8,
        d_ff=512,
        num_layers=4,
        pred_hid=256,
        pred_mid=128,
        dropout=0.05,
        log_max=log_max,
        use_sigmoid_head=True,
        encoding_id=feat.encoding_id,
    )
    model = QueryFormer(cfg).to(device)

    n = len(train_examples)
    perm = rng.permutation(n)
    n_val = max(128, int(round(n * 0.10)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val_loss = float("inf")
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(tr_idx)
        tr_loss_sum = 0.0
        for s in range(0, len(order), batch_size):
            b_idx = order[s : s + batch_size]
            batch_ex = [train_examples[int(i)] for i in b_idx]
            tens = collate_queryformer_batch(batch_ex, device)
            yb = torch.as_tensor(y_all[b_idx], dtype=torch.float32, device=device)

            opt.zero_grad()
            pred = model(
                tens["node_type_ids"],
                tens["join_ids"],
                tens["table_ids"],
                tens["filter_col_ids"],
                tens["filter_op_ids"],
                tens["filter_vals"],
                tens["hist_vecs"],
                tens["sample_bitmaps"],
                tens["heights"],
                tens["rel_pos"],
                tens["attn_bias"],
            )
            loss = F.smooth_l1_loss(pred, yb, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(b_idx)
        sched.step()

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_abs_errs = []
        with torch.no_grad():
            for s in range(0, len(val_idx), batch_size):
                b_idx = val_idx[s : s + batch_size]
                batch_ex = [train_examples[int(i)] for i in b_idx]
                tens = collate_queryformer_batch(batch_ex, device)
                yb = torch.as_tensor(y_all[b_idx], dtype=torch.float32, device=device)
                pred = model(
                    tens["node_type_ids"],
                    tens["join_ids"],
                    tens["table_ids"],
                    tens["filter_col_ids"],
                    tens["filter_op_ids"],
                    tens["filter_vals"],
                    tens["hist_vecs"],
                    tens["sample_bitmaps"],
                    tens["heights"],
                    tens["rel_pos"],
                    tens["attn_bias"],
                )
                vloss = F.smooth_l1_loss(pred, yb, beta=0.25)
                val_loss_sum += float(vloss.item()) * len(b_idx)
                val_abs_errs.append(torch.abs(pred - yb).detach().cpu().numpy())
        mean_val = val_loss_sum / max(1, len(val_idx))
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 15, 35, 55, epochs):
            va_err = np.concatenate(val_abs_errs)
            q50 = float(np.exp(np.percentile(va_err, 50)))
            q95 = float(np.exp(np.percentile(va_err, 95)))
            print(
                f"[Train QueryFormer/{feat.database}] ep={ep:2d}/{epochs} "
                f"tr_loss={tr_loss_sum/max(1,len(tr_idx)):.4f} val_loss={mean_val:.4f} "
                f"val_Q50={q50:.2f} val_Q95={q95:.2f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.eval().requires_grad_(False)
    train_s = round(perf_counter() - t0, 2)
    info = {
        "database": feat.database,
        "train_rows": len(tr_idx),
        "val_rows": len(val_idx),
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_loss": round(best_val_loss, 5),
        "log_max": round(log_max, 3),
        "use_sigmoid_head": True,
        "train_s": train_s,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "reloaded_from_cache": False,
    }
    QueryFormerAdapter.save_checkpoint(ckpt_path, model, source_sha256=feat.source_sha256, extra_meta=info)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return QueryFormerAdapter(model, device=device), info


def _summarize_arm(
    name: str,
    track: str,
    patch_bytes: int,
    vr: dict,
    vs: dict,
    *,
    gd_same: int | None,
    gd_same_total: int | None,
    gd_r50: float | None,
    meta: dict | None = None,
) -> dict:
    pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {}
    return {
        "arm": name,
        "track": track,
        "patch_bytes": int(patch_bytes),
        "coverage": vr.get("native_coverage"),
        "sq_q50": float(vs["q_error"]["candidate"]["p50"]),
        "sq_q95": float(vs["q_error"]["candidate"]["p95"]),
        "sq_q99": float(vs["q_error"]["candidate"]["p99"]),
        "rt_q50": float(vr["q_error"]["candidate"]["p50"]),
        "rt_q95": float(vr["q_error"]["candidate"]["p95"]),
        "rt_q99": float(vr["q_error"]["candidate"]["p99"]),
        "pe90": float(pe.get("p90", float("nan"))),
        "pe95": float(pe.get("p95", float("nan"))),
        "pe99": float(pe.get("p99", float("nan"))),
        "plan_changes": int(vr.get("plan_changes") or 0),
        "plan_improvements_5pct": int(vr.get("plan_improvements_5pct") or 0),
        "plan_regressions_5pct": int(
            vr.get("plan_regressions_5pct")
            if vr.get("plan_regressions_5pct") is not None
            else (vr.get("plan_regressions") or 0)
        ),
        "total_cost_change_pct": float(vr.get("total_cost_change_pct") or 0.0),
        "golden_same_domain": None
        if gd_same is None
        else {"regressions": int(gd_same), "total": int(gd_same_total or 0)},
        "golden_q50_ratio": None if gd_r50 is None else round(float(gd_r50), 5),
        "meta": meta or {},
    }


def _print_row(tag: str, row: dict) -> None:
    gs = row["golden_same_domain"]
    gs_s = "N/A" if gs is None else f"{gs['regressions']}/{gs['total']}"
    r50_s = "" if row["golden_q50_ratio"] is None else f"(r50={row['golden_q50_ratio']:.4f})"
    print(
        f"[{tag:16s}] {row['arm']:22s} ({row['patch_bytes']/1024:6.1f}KB) | "
        f"sqQ99={row['sq_q99']:7.1f} rtQ50={row['rt_q50']:5.2f} rtQ99={row['rt_q99']:7.1f} | "
        f"PE90={row['pe90']:.3f} PE95={row['pe95']:.3f} PE99={row['pe99']:.3f} | "
        f"Imp={row['plan_improvements_5pct']:3d} Reg={row['plan_regressions_5pct']:2d} "
        f"Cost={row['total_cost_change_pct']:+6.2f}% | gd={gs_s}{r50_s}",
        flush=True,
    )


def _apply_factorized_map(
    stmts,
    base_map: dict[str, float],
    sketch,
    stats: DatabaseStats,
) -> tuple[dict[str, float], int, int, float]:
    sqls = sorted(s for s in base_map if stmts[s].width >= 2)
    qs = [parse_sql(s, stats.schema) for s in sqls]
    b_arr = np.array([base_map[s] for s in sqls], dtype=np.float64)
    ub_arr = np.array([float(stmts[s].upper) for s in sqls], dtype=np.float64)
    t0 = perf_counter()
    adj, hits = apply_factorized_sketch_cards(b_arr, qs, sketch, upper_bounds=ub_arr)
    ov_ms = (perf_counter() - t0) * 1000.0
    out = dict(base_map)
    for s, v in zip(sqls, adj.tolist(), strict=True):
        out[s] = float(v)
    return out, int(hits), len(sqls), float(ov_ms)


def run_tpcds_queryformer(out_dir: Path, device: torch.device, *, epochs: int = 70) -> dict:
    """Full TPC-DS QueryFormer loop: read-only EXPLAIN/samples -> train -> auto-calibrate -> live PG 13.1 V7."""
    print("\n================ [QueryFormer / TPC-DS] Plan-Based Tree Transformer Eval ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    xt_dir = RUNTIME / "same-db-xtable-r1"
    stats = DatabaseStats.load(json.loads((xt_dir / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, _ = hh.load_role_db(xt_dir / "support/evidence.sqlite", stats)
    old_ho_stmts, _, _ = hh.load_role_db(xt_dir / "holdout_test/evidence.sqlite", stats)
    fresh_stmts, fresh_roots, _ = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(xt_dir / "golden/evidence.sqlite", stats)

    # Exact leak-free training pool (excludes old_ho, tpcds_fresh, golden, and catalog_sales w>=2)
    protected_sem = {_semantic_key(parse_sql(s)) for s in (*old_ho_stmts, *fresh_stmts, *gd_stmts)}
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

    combined: dict[str, tuple[str, float]] = {}
    for sql, _pg, truth, width in (*hist_pool, *sr_vocab):
        q = parse_sql(sql)
        if not (set(q.tables) <= known_tables) or (width >= 2 and "catalog_sales" in q.tables):
            continue
        sem = _semantic_key(q)
        if sem not in protected_sem and sem not in combined:
            combined[sem] = (sql, float(truth))
    for sql, _pg, truth, width in cs_vocab_rows:
        q = parse_sql(sql)
        if not (set(q.tables) <= known_tables):
            continue
        sem = _semantic_key(q)
        if sem not in protected_sem and sem not in combined:
            combined[sem] = (sql, float(truth))

    train_sqls = [s for s, _ in combined.values()]
    train_truths = [y for _, y in combined.values()]
    sup_w2_sqls = sorted(s for s, st in sup_stmts.items() if st.width >= 2)
    fresh_w2_sqls = sorted(s for s, st in fresh_stmts.items() if st.width >= 2)
    gd_w2_sqls = sorted(s for s, st in gd_stmts.items() if st.width >= 2)

    all_need_plans = list(dict.fromkeys([*train_sqls, *sup_w2_sqls, *fresh_w2_sqls, *gd_w2_sqls]))
    tables_and_cols = {t: sorted(cols.keys()) for t, cols in stats.columns.items()}
    sample_dir = out_dir / "table_samples"
    plan_cache_path = out_dir / "plan_cache.json"

    # Step 1: Extract read-only 1,000-row table samples + EXPLAIN (FORMAT JSON) plan trees
    need_pg_extract = (not (sample_dir / "table_samples_meta.json").exists()) or (not plan_cache_path.exists())
    if not need_pg_extract:
        try:
            sample_tables = extract_or_load_table_samples(tables_and_cols, sample_dir, None, sample_size=1000, seed=42)
            plans_map, plan_meta = extract_or_load_pg_plans(all_need_plans, plan_cache_path, None)
        except ValueError:
            need_pg_extract = True

    if need_pg_extract:
        started_ext = False
        try:
            rt = lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_extract.log"), "-w", "start")
            assert rt.returncode == 0, f"TPC-DS PG start failed: {rt.stderr}"
            started_ext = True
            with closing(_connect_tpcds_ro()) as pg_con:
                t_s = perf_counter()
                sample_tables = extract_or_load_table_samples(tables_and_cols, sample_dir, pg_con, sample_size=1000, seed=42)
                print(f"[TPC-DS Samples] Ready for {len(sample_tables)} tables in {perf_counter()-t_s:.2f}s", flush=True)
                t_p = perf_counter()
                plans_map, plan_meta = extract_or_load_pg_plans(all_need_plans, plan_cache_path, pg_con)
                print(
                    f"[TPC-DS EXPLAIN] total={int(plan_meta['total_unique'])} fetched={int(plan_meta['fetched_live'])} "
                    f"avg_explain_ms={plan_meta['avg_explain_ms']:.3f}ms in {perf_counter()-t_p:.2f}s",
                    flush=True,
                )
        finally:
            if started_ext:
                lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
            bbe._assert_all_pg_stopped()

    # Step 2: Build featurizer (strictly from DB schema + training SQL literals, ZERO test truth exposure)
    src_sha = sha256(f"tpcds-qf-v1-{len(train_sqls)}".encode()).hexdigest()
    feat = QueryFormerFeatures.from_schema(
        stats,
        database="tpcds",
        sql_corpus=train_sqls,
        max_nodes=30,
        max_filters=3,
        hist_bins=50,
        sample_size=1000,
        source_sha256=src_sha,
    )
    t_enc = perf_counter()
    train_ex = [feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in train_sqls]
    sup_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in sup_w2_sqls}
    fresh_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in fresh_w2_sqls}
    gd_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in gd_w2_sqls}
    print(f"[TPC-DS Encode] Encoded {len(train_ex)+len(sup_ex)+len(fresh_ex)+len(gd_ex)} physical plan trees in {perf_counter()-t_enc:.2f}s", flush=True)

    # Step 3: Train or reload frozen QueryFormer baseline
    adapter, train_info = _train_or_load_queryformer(
        train_ex, train_truths, feat, out_dir / "checkpoint", device=device, epochs=epochs
    )
    print(f"[QueryFormer/TPC-DS] Baseline ready: {json.dumps(train_info)}", flush=True)

    # Warmed steady-state baseline inference
    sup_bp, _ = _warmed_predict_all(adapter, sup_ex)
    fresh_bp, fresh_base_inf_ms = _warmed_predict_all(adapter, fresh_ex)
    gd_bp, _ = _warmed_predict_all(adapter, gd_ex)
    fresh_base_full = {s: fresh_bp.get(s, float(st.pg)) for s, st in fresh_stmts.items()}
    gd_base_full = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
    fresh_pg_full = {s: float(st.pg) for s, st in fresh_stmts.items()}

    # Build support rows with parent root IDs for source-grouped routing & auto-calibration
    sup_pmap = dj_mod._build_parent_map(sup_roots)
    sup_rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, stats.schema)
        sid = sha256(s.encode()).hexdigest()
        rec = make_subquery_record(
            sup_pmap.get(s, sid),
            sid[:12],
            q,
            true_cardinality=int(round(st.truth)),
            aligned_feat_vec=sup_ex[s].aligned_feat_vec,
            model_input=sup_ex[s],
            database="tpcds",
        )
        sup_rows.append(SupportRow(sid, "tpcds", rec, sup_ex[s], "queryformer", st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))

    gd_list = [gd_ex[k] for k in sorted(gd_ex)]
    gd_w = [1.0] * len(gd_list)

    # Step 4: UniversalCausalRouter check
    router = UniversalCausalRouter(RouterConfig(min_independent_parents=5, error_threshold=0.8))
    route_rep = router.route_workload(adapter, sup_rows, min_width=2)
    print(f"[Router/QueryFormer-TPCDS] tier={route_rep.capability_tier} counts={route_rep.as_dict()['counts']}", flush=True)

    # Step 5: Model-Agnostic Auto-Calibrated Zero-Backprop Track A (ZERO model-specific code!)
    t_cal = perf_counter()
    d_auto, cal_report = auto_calibrate_pre_fusion(
        adapter,
        sup_rows,
        gd_list,
        gd_w,
        config=AutoCalibrateConfig(
            max_pre_layers=2,
            lam_grid=(1e-5, 1e-4),
            mu_grid=(0.015, 0.06, 0.20),
            deadzone_grid=(0.5, 0.8),
            pure_golden_options=(True, False),
            max_golden_rms=0.020,
            max_golden_p99_diff=0.06,
            seed=42,
        ),
        batch_size=128,
        golden_extra_weights=3.0,
    )
    auto_fit_s = round(perf_counter() - t_cal, 2)
    print(
        f"[AutoCalibrate/TPC-DS] status={cal_report['status']} layers={cal_report.get('layer_stack')} "
        f"selected={cal_report.get('selected_trial')} in {auto_fit_s}s",
        flush=True,
    )
    assert d_auto, f"Auto-calibration abstained on TPC-DS QueryFormer: {cal_report}"
    r_auto = save_lowrank_patch(out_dir / "qf_tpcds_track_a_auto.pt", d_auto)

    _apply_deltas(adapter, d_auto)
    sup_ta_pred, _ = _warmed_predict_all(adapter, sup_ex)
    fresh_ta_pred, fresh_ta_inf_ms = _warmed_predict_all(adapter, fresh_ex)
    gd_ta_pred, _ = _warmed_predict_all(adapter, gd_ex)
    adapter.rollback()

    # Step 6: No-P ablation on the exact auto-selected stages
    nop_stages = tuple(
        PreFusionStageConfig(**{**st_d, "use_soft_nullspace": False})
        for st_d in cal_report["selected_stages"]
    )
    d_nop, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_list, gd_w, nop_stages, batch_size=128)
    r_nop = save_lowrank_patch(out_dir / "qf_tpcds_no_p.pt", d_nop)

    # Step 7: Pure Blackbox Factorized Track B & Track A+B (using the SAME locked universal config!)
    sup_qs = [parse_sql(s, stats.schema) for s in sup_w2_sqls]
    sup_srcs = [sup_pmap.get(s, s) for s in sup_w2_sqls]
    sup_tl = [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sup_w2_sqls]
    gd_qs = [parse_sql(s, stats.schema) for s in gd_w2_sqls]

    sk_b_only = fit_factorized_soft_nullspace_sketch(
        sup_qs,
        [float(np.log(max(1.0, sup_bp[s]))) for s in sup_w2_sqls],
        sup_tl,
        gd_qs,
        [float(np.log(max(1.0, gd_bp[s]))) for s in gd_w2_sqls],
        support_source_ids=sup_srcs,
        database="tpcds",
        config=LOCKED_FACTORIZED_CFG,
    )
    sk_b_meta = save_factorized_sketch(out_dir / "qf_tpcds_track_b_only.json", sk_b_only)
    fresh_tb_pred, tb_hits, tb_n, tb_ov_ms = _apply_factorized_map(fresh_stmts, fresh_bp, sk_b_only, stats)
    gd_tb_pred, gd_tb_hits, _, _ = _apply_factorized_map(gd_stmts, gd_bp, sk_b_only, stats)

    sk_ab = fit_factorized_soft_nullspace_sketch(
        sup_qs,
        [float(np.log(max(1.0, sup_ta_pred[s]))) for s in sup_w2_sqls],
        sup_tl,
        gd_qs,
        [float(np.log(max(1.0, gd_ta_pred[s]))) for s in gd_w2_sqls],
        support_source_ids=sup_srcs,
        database="tpcds",
        config=LOCKED_FACTORIZED_CFG,
    )
    sk_ab_meta = save_factorized_sketch(out_dir / "qf_tpcds_track_ab_sketch.json", sk_ab)
    fresh_tab_pred, tab_hits, tab_n, tab_ov_ms = _apply_factorized_map(fresh_stmts, fresh_ta_pred, sk_ab, stats)
    gd_tab_pred, gd_tab_hits, _, _ = _apply_factorized_map(gd_stmts, gd_ta_pred, sk_ab, stats)

    # Step 8: Six canonical gradient / CL baselines via generic forward_grad() bridge
    common_arms = bbe._fit_common_baselines(
        adapter,
        sup_rows,
        gd_list,
        gd_w,
        out_dir / "baselines",
        "qf_tpcds_fresh",
        include_adamw_lora=True,
        ewc_lambda=100.0,
        nscl_lam_rel=1e-4,
        alpha_svd_th=1e-2,
        alpha_err_th=0.5,
    )

    # Step 9: Live PG 13.1 V7 evaluation on brand-new tpcds_fresh (240) + 500 TPC-DS Golden + 240/240 3-col ABBA
    rows_summary: dict[str, dict] = {}
    timing: dict[str, dict] = {}
    started_t = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(out_dir / "pg_tpcds_eval.log"), "-w", "start").returncode == 0
        started_t = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            cache_ho = _ReplayCache(pg_digest(tpcds_client.deployment))

            ho_m0, _, _ = bbe._eval_pred_map_pg(tpcds_client, fresh_stmts, fresh_roots, "holdout_test", fresh_base_full, None, len(fresh_roots), cache_ho, record_cache=True)
            gd_m0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_base_full, None, len(gd_roots), cache_ho, record_cache=True)
            base_gd_p50 = float(gd_m0["root"]["q_error"]["baseline"]["p50"])
            rows_summary["queryformer_base"] = _summarize_arm(
                "queryformer_base", "Baseline (Tree-TF)", 0, ho_m0["root"], ho_m0["subquery"],
                gd_same=gd_m0["root"]["plan_regressions"], gd_same_total=500, gd_r50=1.0,
            )
            _print_row("QF/TPCDS-Fresh", rows_summary["queryformer_base"])

            pg_m, _, _ = bbe._eval_pred_map_pg(tpcds_client, fresh_stmts, fresh_roots, "holdout_test", fresh_base_full, fresh_pg_full, len(fresh_roots), cache_ho, record_cache=False)
            rows_summary["pg_native"] = _summarize_arm(
                "pg_native", "PG Native", 0, pg_m["root"], pg_m["subquery"],
                gd_same=None, gd_same_total=None, gd_r50=None,
            )
            _print_row("QF/TPCDS-Fresh", rows_summary["pg_native"])

            eval_arms = [
                ("no_p_ablation", "Ablation (No-P)", d_nop, r_nop["bytes"], None, None, None, {}),
                ("adamw_matched", "Gradient (AdamW)", common_arms["adamw_matched"]["payload"], common_arms["adamw_matched"]["bytes"], None, None, None, common_arms["adamw_matched"]["meta"]),
                ("lora_matched", "Gradient (LoRA)", common_arms["lora_matched"]["payload"], common_arms["lora_matched"]["bytes"], None, None, None, common_arms["lora_matched"]["meta"]),
                ("ewc_lwf", "CL (EWC+LwF)", common_arms["ewc_lwf"]["payload"], common_arms["ewc_lwf"]["bytes"], None, None, None, common_arms["ewc_lwf"]["meta"]),
                ("adam_nscl_ogd", "CL (Adam-NSCL)", common_arms["adam_nscl_ogd"]["payload"], common_arms["adam_nscl_ogd"]["bytes"], None, None, None, common_arms["adam_nscl_ogd"]["meta"]),
                ("alphaedit_style", "Closed (AlphaEdit)", common_arms["alphaedit_style"]["payload"], common_arms["alphaedit_style"]["bytes"], None, None, None, common_arms["alphaedit_style"]["meta"]),
                ("full_ft_lwf", "Gradient (Full-FT)", None, common_arms["full_ft_lwf"]["bytes"], common_arms["full_ft_lwf"]["payload"], None, None, common_arms["full_ft_lwf"]["meta"]),
                ("wsp_track_b_only", "Track B (Factorized)", sk_b_meta["bytes"], sk_b_meta["bytes"], None, fresh_tb_pred, gd_tb_pred, {"hits": tb_hits, "total_w2": tb_n, "gd_touched": gd_tb_hits, "sketch_ms": round(tb_ov_ms, 4)}),
                ("wsp_track_a_auto", "Track A (Auto-Cal dW)", d_auto, r_auto["bytes"], None, fresh_ta_pred, gd_ta_pred, {"fit_s": auto_fit_s, "added_latency_ms": 0.0, "layers": cal_report["layer_stack"]}),
                ("wsp_track_ab", "Track A+B (Auto+Fac)", int(r_auto["bytes"]) + int(sk_ab_meta["bytes"]), int(r_auto["bytes"]) + int(sk_ab_meta["bytes"]), None, fresh_tab_pred, gd_tab_pred, {"hits": tab_hits, "gd_touched": gd_tab_hits, "sketch_ms": round(tab_ov_ms, 4)}),
            ]

            for arm_name, track_lbl, deltas_or_b, pbytes, full_st, pre_ho, pre_gd, meta in eval_arms:
                if pre_ho is not None and pre_gd is not None:
                    ho_pm, gd_pm = pre_ho, pre_gd
                elif full_st is not None:
                    snap = base_lib.apply_full_state_delta(adapter.model, full_st)
                    try:
                        ho_pm = bbe._predict_all(adapter, fresh_ex)
                        gd_pm = bbe._predict_all(adapter, gd_ex)
                    finally:
                        base_lib._restore_state(adapter.model, snap)
                else:
                    _apply_deltas(adapter, deltas_or_b)
                    try:
                        ho_pm = bbe._predict_all(adapter, fresh_ex)
                        gd_pm = bbe._predict_all(adapter, gd_ex)
                    finally:
                        adapter.rollback()

                ho_m, ho_rows, ho_items = bbe._eval_pred_map_pg(tpcds_client, fresh_stmts, fresh_roots, "holdout_test", fresh_base_full, ho_pm, len(fresh_roots), cache_ho, record_cache=False)
                gd_m, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_base_full, gd_pm, len(gd_roots), cache_ho, record_cache=False)
                gr = gd_m["root"]
                r50 = float(gr["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                rows_summary[arm_name] = _summarize_arm(
                    arm_name, track_lbl, pbytes, ho_m["root"], ho_m["subquery"],
                    gd_same=gr["plan_regressions"], gd_same_total=500, gd_r50=r50, meta=meta,
                )
                _print_row("QF/TPCDS-Fresh", rows_summary[arm_name])

                if arm_name in ("wsp_track_a_auto", "wsp_track_ab") and ho_rows.get("root"):
                    print(f"[ABBA QF/TPCDS] Running full 240/240 3-col ABBA for {arm_name}...", flush=True)
                    sk_ov = 0.0 if arm_name == "wsp_track_a_auto" else tab_ov_ms
                    timing[arm_name] = f5.run_paired_wallclock_timing(
                        tpcds_client,
                        ho_items["root"],
                        ho_rows["root"],
                        audit_jsonl_path=out_dir / f"abba_qf_tpcds_{arm_name}.jsonl",
                        include_unchanged=True,
                        base_inference_ms=fresh_base_inf_ms,
                        cand_inference_ms=fresh_ta_inf_ms,
                        sketch_overhead_ms=sk_ov,
                    )
                    print(f"[ABBA QF/TPCDS] {arm_name} 3-col={json.dumps(timing[arm_name]['three_column_breakdown'])}", flush=True)
    finally:
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    rep = {
        "schema": 1,
        "database": "tpcds",
        "benchmark": "queryformer_tpcds_fresh_240",
        "plan_source": "pg_explain_read_only",
        "plan_extract_meta": plan_meta,
        "train_info": train_info,
        "router_report": route_rep.as_dict(),
        "auto_calibration": cal_report,
        "fresh_base_inf_ms": round(fresh_base_inf_ms, 3),
        "fresh_track_a_inf_ms": round(fresh_ta_inf_ms, 3),
        "arms": rows_summary,
        "paired_wallclock_timing": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "queryformer_tpcds_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\n[QF/TPC-DS DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def _build_imdb_leakfree_train_pool(
    protected_sem: set[str],
    imdb_stats: DatabaseStats,
    cache_path: Path,
    *,
    target_finetune_rows: int = 4500,
    seed: int = 42,
) -> list[tuple[str, float]]:
    """Build strictly leak-free regular IMDB training pool (0 overlap with support/val/holdout/fresh/golden)."""
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        # Re-verify zero overlap against current protected_sem
        clean = [(s, float(y)) for s, y in raw if _semantic_key(parse_sql(s, imdb_stats.schema)) not in protected_sem]
        if len(clean) >= 2000:
            return clean

    combined: dict[str, tuple[str, float]] = {}

    # 1. Include previously verified isolated IMDB queries from mscn-joint-baseline-r1
    for fn in ("train-complete.json", "validation.json"):
        p = RUNTIME / f"mscn-joint-baseline-r1/inputs/{fn}"
        if p.exists():
            for row in json.loads(p.read_text(encoding="utf-8")):
                if row.get("database") != "imdb":
                    continue
                sql = row["sql"]
                try:
                    q = parse_sql(sql, imdb_stats.schema)
                except Exception:
                    continue
                if not (set(q.tables) <= IMDB_ALLOWED_TABLES):
                    continue
                sem = _semantic_key(q)
                if sem not in protected_sem and sem not in combined:
                    combined[sem] = (sql, float(row["cardinality"]))

    # 2. Supplement with regular 2-4 table IMDB queries from finetune/imdb/workloads.sql counted via MovieJoinCounter
    counter = MovieJoinCounter.from_cache(
        IMDB_COUNTER_DIR, snapshot_id=FROZEN_SOURCE, projection_sha256=FROZEN_PROJECTION
    )
    rng = np.random.default_rng(seed)
    lines = [l.strip() for l in IMDB_FINETUNE_SQL.read_text(encoding="utf-8").splitlines() if l.strip()]
    order = rng.permutation(len(lines))
    added_ft = 0
    for idx in order:
        if added_ft >= target_finetune_rows:
            break
        parts = lines[int(idx)].split("||")
        if len(parts) < 2:
            continue
        raw_sql = parts[0].strip()
        try:
            q = parse_sql(raw_sql, imdb_stats.schema)
        except Exception:
            continue
        if not (2 <= len(q.tables) <= 4) or not (set(q.tables) <= IMDB_ALLOWED_TABLES):
            continue
        sem = _semantic_key(q)
        if sem in protected_sem or sem in combined:
            continue
        try:
            truth = int(counter.count(q))
        except Exception:
            continue
        if truth <= 0:
            continue
        combined[sem] = (render_count_sql(q), float(truth))
        added_ft += 1

    out = list(combined.values())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out), encoding="utf-8")
    return out


def run_imdb_queryformer(out_dir: Path, device: torch.device, *, epochs: int = 70) -> dict:
    """Full IMDB QueryFormer loop: read-only EXPLAIN/samples -> train -> auto-calibrate -> live PG 13.1 V7."""
    print("\n================ [QueryFormer / IMDB] Plan-Based Tree Transformer Eval ================", flush=True)
    t0 = perf_counter()
    bbe._assert_all_pg_stopped()
    out_dir.mkdir(parents=True, exist_ok=True)

    imdb_stats = DatabaseStats.load(IMDB_DIR / "imdb_stats.json")
    sup_stmts, sup_roots, _ = hh.load_role_db(IMDB_DIR / "support/evidence.sqlite", imdb_stats)
    val_stmts, val_roots, _ = hh.load_role_db(IMDB_DIR / "val_judge/evidence.sqlite", imdb_stats)
    ho1_stmts, ho1_roots, _ = hh.load_role_db(IMDB_DIR / "holdout_test/evidence.sqlite", imdb_stats)
    ho2_stmts, ho2_roots, _ = hh.load_role_db(FRESH_DIR / "imdb_fresh/evidence.sqlite", imdb_stats)
    d1_imdb, gd_ev, gd_sids, gd_sources = load_imdb_golden_context()

    gd_w2_sids = [
        sid for sid in gd_sids
        if gd_ev[sid].width >= 2 and set(parse_sql(gd_ev[sid].sql, d1_imdb.schema).tables) <= IMDB_ALLOWED_TABLES
    ]
    gd_sql_by_sid = {sid: gd_ev[sid].sql for sid in gd_w2_sids}

    # Strict anti-leakage protection across ALL evaluation, support, and golden splits
    protected_sem = {
        _semantic_key(parse_sql(s, imdb_stats.schema))
        for s in (*sup_stmts, *val_stmts, *ho1_stmts, *ho2_stmts, *gd_sql_by_sid.values())
    }
    train_pairs = _build_imdb_leakfree_train_pool(
        protected_sem, imdb_stats, out_dir / "imdb_train_pool.json", target_finetune_rows=4500, seed=42
    )
    train_sqls = [s for s, _ in train_pairs]
    train_truths = [y for _, y in train_pairs]
    print(f"[IMDB Train Pool] Leak-free rows={len(train_sqls)} (0 overlap with support/val/holdout/fresh/golden)", flush=True)

    sup_w2_sqls = sorted(s for s, st in sup_stmts.items() if st.width >= 2)
    ho1_w2_sqls = sorted(s for s, st in ho1_stmts.items() if st.width >= 2)
    ho2_w2_sqls = sorted(s for s, st in ho2_stmts.items() if st.width >= 2)

    all_need_plans = list(dict.fromkeys([*train_sqls, *sup_w2_sqls, *ho1_w2_sqls, *ho2_w2_sqls, *gd_sql_by_sid.values()]))
    tables_and_cols = {t: sorted(imdb_stats.columns[t].keys()) for t in sorted(IMDB_ALLOWED_TABLES) if t in imdb_stats.columns}
    sample_dir = out_dir / "table_samples"
    plan_cache_path = out_dir / "plan_cache.json"

    need_pg_extract = (not (sample_dir / "table_samples_meta.json").exists()) or (not plan_cache_path.exists())
    if not need_pg_extract:
        try:
            sample_tables = extract_or_load_table_samples(tables_and_cols, sample_dir, None, sample_size=1000, seed=42)
            plans_map, plan_meta = extract_or_load_pg_plans(all_need_plans, plan_cache_path, None)
        except ValueError:
            need_pg_extract = True

    if need_pg_extract:
        start_imdb_pg(out_dir / "pg_imdb_extract.log")
        try:
            with closing(_connect_imdb_ro()) as pg_con:
                t_s = perf_counter()
                sample_tables = extract_or_load_table_samples(tables_and_cols, sample_dir, pg_con, sample_size=1000, seed=42)
                print(f"[IMDB Samples] Ready for {len(sample_tables)} tables in {perf_counter()-t_s:.2f}s", flush=True)
                t_p = perf_counter()
                plans_map, plan_meta = extract_or_load_pg_plans(all_need_plans, plan_cache_path, pg_con)
                print(
                    f"[IMDB EXPLAIN] total={int(plan_meta['total_unique'])} fetched={int(plan_meta['fetched_live'])} "
                    f"avg_explain_ms={plan_meta['avg_explain_ms']:.3f}ms in {perf_counter()-t_p:.2f}s",
                    flush=True,
                )
        finally:
            stop_imdb_pg()
            bbe._assert_all_pg_stopped()

    src_sha = sha256(f"imdb-qf-v1-{len(train_sqls)}".encode()).hexdigest()
    feat = QueryFormerFeatures.from_schema(
        imdb_stats,
        database="imdb",
        sql_corpus=train_sqls,
        max_nodes=30,
        max_filters=3,
        hist_bins=50,
        sample_size=1000,
        source_sha256=src_sha,
    )
    t_enc = perf_counter()
    train_ex = [feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in train_sqls]
    sup_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in sup_w2_sqls}
    ho1_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in ho1_w2_sqls}
    ho2_ex = {s: feat.encode(s, plans_map[s], sample_tables=sample_tables, plan_source="pg_explain") for s in ho2_w2_sqls}
    gd_ex_by_sid = {sid: feat.encode(sql, plans_map[sql], sample_tables=sample_tables, plan_source="pg_explain") for sid, sql in gd_sql_by_sid.items()}
    print(f"[IMDB Encode] Encoded {len(train_ex)+len(sup_ex)+len(ho1_ex)+len(ho2_ex)+len(gd_ex_by_sid)} physical plan trees in {perf_counter()-t_enc:.2f}s", flush=True)

    adapter, train_info = _train_or_load_queryformer(
        train_ex, train_truths, feat, out_dir / "checkpoint", device=device, epochs=epochs
    )
    print(f"[QueryFormer/IMDB] Baseline ready: {json.dumps(train_info)}", flush=True)

    sup_bp, _ = _warmed_predict_all(adapter, sup_ex)
    ho1_bp, ho1_base_inf_ms = _warmed_predict_all(adapter, ho1_ex)
    ho2_bp, ho2_base_inf_ms = _warmed_predict_all(adapter, ho2_ex)
    gd_bp_sid, _ = _warmed_predict_all(adapter, gd_ex_by_sid)

    sup_pmap = dj_mod._build_parent_map(sup_roots)
    sup_rows = []
    for s in sorted(sup_ex):
        st = sup_stmts[s]
        q = parse_sql(s, imdb_stats.schema)
        sid = sha256(s.encode()).hexdigest()
        rec = make_subquery_record(
            sup_pmap.get(s, sid),
            sid[:12],
            q,
            true_cardinality=int(round(st.truth)),
            aligned_feat_vec=sup_ex[s].aligned_feat_vec,
            model_input=sup_ex[s],
            database="imdb",
        )
        sup_rows.append(SupportRow(sid, "imdb", rec, sup_ex[s], "queryformer", st.truth, sup_bp[s], sup_bp[s], st.upper, st.width))

    gd_list = [gd_ex_by_sid[sid] for sid in sorted(gd_ex_by_sid)]
    gd_w = [1.0] * len(gd_list)

    router = UniversalCausalRouter(RouterConfig(min_independent_parents=5, error_threshold=0.8))
    route_rep = router.route_workload(adapter, sup_rows, min_width=2)
    print(f"[Router/QueryFormer-IMDB] tier={route_rep.capability_tier} counts={route_rep.as_dict()['counts']}", flush=True)

    # Model-Agnostic Auto-Calibrated Track A (IDENTICAL call — zero model or DB hardcoding!)
    t_cal = perf_counter()
    d_auto, cal_report = auto_calibrate_pre_fusion(
        adapter,
        sup_rows,
        gd_list,
        gd_w,
        config=AutoCalibrateConfig(
            max_pre_layers=2,
            lam_grid=(1e-5, 1e-4),
            mu_grid=(0.015, 0.06, 0.20),
            deadzone_grid=(0.5, 0.8),
            pure_golden_options=(True, False),
            max_golden_rms=0.020,
            max_golden_p99_diff=0.06,
            seed=42,
        ),
        batch_size=128,
        golden_extra_weights=3.0,
    )
    auto_fit_s = round(perf_counter() - t_cal, 2)
    print(
        f"[AutoCalibrate/IMDB] status={cal_report['status']} layers={cal_report.get('layer_stack')} "
        f"selected={cal_report.get('selected_trial')} in {auto_fit_s}s",
        flush=True,
    )
    if d_auto:
        r_auto = save_lowrank_patch(out_dir / "qf_imdb_track_a_auto.pt", d_auto)
        _apply_deltas(adapter, d_auto)
        sup_ta_pred, _ = _warmed_predict_all(adapter, sup_ex)
        ho1_ta_pred, ho1_ta_inf_ms = _warmed_predict_all(adapter, ho1_ex)
        ho2_ta_pred, ho2_ta_inf_ms = _warmed_predict_all(adapter, ho2_ex)
        gd_ta_sid, _ = _warmed_predict_all(adapter, gd_ex_by_sid)
        adapter.rollback()
        nop_stages = tuple(
            PreFusionStageConfig(**{**st_d, "use_soft_nullspace": False})
            for st_d in cal_report["selected_stages"]
        )
        d_nop, _ = fit_pre_fusion_sequential(adapter, sup_rows, gd_list, gd_w, nop_stages, batch_size=128)
        r_nop = save_lowrank_patch(out_dir / "qf_imdb_no_p.pt", d_nop)
    else:
        r_auto = {"bytes": 0, "abstained": True}
        sup_ta_pred, ho1_ta_pred, ho2_ta_pred, gd_ta_sid = sup_bp, ho1_bp, ho2_bp, gd_bp_sid
        ho1_ta_inf_ms, ho2_ta_inf_ms = ho1_base_inf_ms, ho2_base_inf_ms
        d_nop, r_nop = {}, {"bytes": 0, "abstained": True}

    # Pure Blackbox Factorized Track B & Track A+B (IDENTICAL locked universal config!)
    sup_qs = [parse_sql(s, imdb_stats.schema) for s in sup_w2_sqls]
    sup_srcs = [sup_pmap.get(s, s) for s in sup_w2_sqls]
    sup_tl = [float(np.log(max(1.0, sup_stmts[s].truth))) for s in sup_w2_sqls]
    gd_fit_sids = sorted(gd_ex_by_sid)
    gd_fit_qs = [parse_sql(gd_sql_by_sid[sid], d1_imdb.schema) for sid in gd_fit_sids]

    sk_b = fit_factorized_soft_nullspace_sketch(
        sup_qs,
        [float(np.log(max(1.0, sup_bp[s]))) for s in sup_w2_sqls],
        sup_tl,
        gd_fit_qs,
        [float(np.log(max(1.0, gd_bp_sid[sid]))) for sid in gd_fit_sids],
        support_source_ids=sup_srcs,
        database="imdb",
        config=LOCKED_FACTORIZED_CFG,
    )
    sk_b_meta = save_factorized_sketch(out_dir / "qf_imdb_track_b_only.json", sk_b)

    sk_ab = fit_factorized_soft_nullspace_sketch(
        sup_qs,
        [float(np.log(max(1.0, sup_ta_pred[s]))) for s in sup_w2_sqls],
        sup_tl,
        gd_fit_qs,
        [float(np.log(max(1.0, gd_ta_sid[sid]))) for sid in gd_fit_sids],
        support_source_ids=sup_srcs,
        database="imdb",
        config=LOCKED_FACTORIZED_CFG,
    )
    sk_ab_meta = save_factorized_sketch(out_dir / "qf_imdb_track_ab_sketch.json", sk_ab)

    def _apply_gd_sketch(base_sid_map: dict[str, float], sk) -> tuple[dict[str, float], int]:
        sids = sorted(base_sid_map)
        qs = [parse_sql(gd_sql_by_sid[sid], d1_imdb.schema) for sid in sids]
        arr = np.array([base_sid_map[sid] for sid in sids], dtype=np.float64)
        adj, hits = apply_factorized_sketch_cards(arr, qs, sk)
        return dict(zip(sids, adj.tolist(), strict=True)), int(hits)

    gd_tb_sid, gd_tb_hits = _apply_gd_sketch(gd_bp_sid, sk_b)
    gd_tab_sid, gd_tab_hits = _apply_gd_sketch(gd_ta_sid, sk_ab)

    # Canonical CL / gradient baselines
    common_arms = bbe._fit_common_baselines(
        adapter,
        sup_rows,
        gd_list,
        gd_w,
        out_dir / "baselines",
        "qf_imdb",
        include_adamw_lora=False,
        ewc_lambda=100.0,
        nscl_lam_rel=1e-4,
        alpha_svd_th=1e-2,
        alpha_err_th=0.5,
    )

    # Precompute baseline predictions for all arms on ho1, ho2, golden
    arm_preds: dict[str, tuple[str, int, dict[str, float], dict[str, float], dict[str, float], dict]] = {}
    ho1_tb, tb1_hits, tb1_n, tb1_ms = _apply_factorized_map(ho1_stmts, ho1_bp, sk_b, imdb_stats)
    ho2_tb, tb2_hits, tb2_n, tb2_ms = _apply_factorized_map(ho2_stmts, ho2_bp, sk_b, imdb_stats)
    ho1_tab, tab1_hits, tab1_n, tab1_ms = _apply_factorized_map(ho1_stmts, ho1_ta_pred, sk_ab, imdb_stats)
    ho2_tab, tab2_hits, tab2_n, tab2_ms = _apply_factorized_map(ho2_stmts, ho2_ta_pred, sk_ab, imdb_stats)

    arm_preds["wsp_track_b_only"] = (
        "Track B (Factorized)", sk_b_meta["bytes"], ho1_tb, ho2_tb, gd_tb_sid,
        {"hits_ho1": tb1_hits, "hits_ho2": tb2_hits, "gd_touched": gd_tb_hits, "sketch_ms_ho2": round(tb2_ms, 4)},
    )
    arm_preds["wsp_track_a_auto"] = (
        "Track A (Auto-Cal dW)", r_auto["bytes"], ho1_ta_pred, ho2_ta_pred, gd_ta_sid,
        {"fit_s": auto_fit_s, "added_latency_ms": 0.0, "layers": cal_report["layer_stack"]},
    )
    arm_preds["wsp_track_ab"] = (
        "Track A+B (Auto+Fac)", int(r_auto["bytes"]) + int(sk_ab_meta["bytes"]), ho1_tab, ho2_tab, gd_tab_sid,
        {"hits_ho1": tab1_hits, "hits_ho2": tab2_hits, "gd_touched": gd_tab_hits, "sketch_ms_ho2": round(tab2_ms, 4)},
    )

    for aname, tlbl, payload, pbytes, is_full, ameta in [
        ("no_p_ablation", "Ablation (No-P)", d_nop, r_nop["bytes"], False, {}),
        ("ewc_lwf", "CL (EWC+LwF)", common_arms["ewc_lwf"]["payload"], common_arms["ewc_lwf"]["bytes"], False, common_arms["ewc_lwf"]["meta"]),
        ("adam_nscl_ogd", "CL (Adam-NSCL)", common_arms["adam_nscl_ogd"]["payload"], common_arms["adam_nscl_ogd"]["bytes"], False, common_arms["adam_nscl_ogd"]["meta"]),
        ("alphaedit_style", "Closed (AlphaEdit)", common_arms["alphaedit_style"]["payload"], common_arms["alphaedit_style"]["bytes"], False, common_arms["alphaedit_style"]["meta"]),
        ("full_ft_lwf", "Gradient (Full-FT)", common_arms["full_ft_lwf"]["payload"], common_arms["full_ft_lwf"]["bytes"], True, common_arms["full_ft_lwf"]["meta"]),
    ]:
        if is_full:
            snap = base_lib.apply_full_state_delta(adapter.model, payload)
            try:
                p1 = bbe._predict_all(adapter, ho1_ex)
                p2 = bbe._predict_all(adapter, ho2_ex)
                pgd = bbe._predict_all(adapter, gd_ex_by_sid)
            finally:
                base_lib._restore_state(adapter.model, snap)
        else:
            _apply_deltas(adapter, payload)
            try:
                p1 = bbe._predict_all(adapter, ho1_ex)
                p2 = bbe._predict_all(adapter, ho2_ex)
                pgd = bbe._predict_all(adapter, gd_ex_by_sid)
            finally:
                adapter.rollback()
        arm_preds[aname] = (tlbl, int(pbytes), p1, p2, pgd, ameta)

    # Live IMDB PG 13.1 V7 evaluation across BOTH holdouts + 200 IMDB Golden + 30s ABBA
    splits_out: dict[str, dict] = {}
    golden_out: dict[str, dict] = {}
    timing_out: dict[str, dict] = {}

    start_imdb_pg(out_dir / "pg_imdb_eval.log")
    try:
        gd0 = eval_imdb_golden_200(gd_sources, gd_ev, gd_bp_sid, None)
        golden_out["queryformer_base"] = gd0
        print(f"[QF/IMDB Golden 200] base verified={gd0['verified']}/200 Q50={gd0['q_p50_base']} Q99={gd0['q_p99_base']}", flush=True)

        arm_order = [
            "no_p_ablation", "ewc_lwf", "adam_nscl_ogd", "alphaedit_style", "full_ft_lwf",
            "wsp_track_b_only", "wsp_track_a_auto", "wsp_track_ab",
        ]
        for aname in arm_order:
            _, _, _, _, pgd, _ = arm_preds[aname]
            golden_out[aname] = eval_imdb_golden_200(gd_sources, gd_ev, gd_bp_sid, pgd)

        for split_name, stmts_raw, roots_s, base_pm, inf_b_ms, inf_ta_ms, pred_idx in [
            ("imdb_longtail_holdout", ho1_stmts, ho1_roots, ho1_bp, ho1_base_inf_ms, ho1_ta_inf_ms, 2),
            ("imdb_fresh_150", ho2_stmts, ho2_roots, ho2_bp, ho2_base_inf_ms, ho2_ta_inf_ms, 3),
        ]:
            stmts_re = rebase_stmts(stmts_raw, base_pm)
            base_full = {s: (base_pm[s] if (st.width >= 2 and s in base_pm) else float(st.pg)) for s, st in stmts_re.items()}
            pg_full = {s: float(st.pg) for s, st in stmts_re.items()}
            with closing(open_imdb_client_retry()) as _p:
                cache_im = _ReplayCache(pg_digest(_p.deployment))
            crash_uids: set[str] = set()
            s_res = {}

            m0, _, _ = eval_imdb_resilient(stmts_re, roots_s, base_full, None, len(roots_s), cache_im, record_cache=True, known_baseline_crash_uids=crash_uids)
            s_res["queryformer_base"] = _summarize_arm(
                "queryformer_base", "Baseline (Tree-TF)", 0, m0["root"], m0["subquery"],
                gd_same=gd0["plan_regressions"], gd_same_total=gd0["verified"], gd_r50=1.0,
            )
            _print_row(f"QF/{split_name[:12]}", s_res["queryformer_base"])

            mpg, _, _ = eval_imdb_resilient(stmts_re, roots_s, base_full, pg_full, len(roots_s), cache_im, record_cache=False, known_baseline_crash_uids=crash_uids)
            s_res["pg_native"] = _summarize_arm(
                "pg_native", "PG Native", 0, mpg["root"], mpg["subquery"],
                gd_same=None, gd_same_total=None, gd_r50=None,
            )
            _print_row(f"QF/{split_name[:12]}", s_res["pg_native"])

            for aname in arm_order:
                tlbl, pbytes, p1, p2, _, ameta = arm_preds[aname]
                pm_cand = p1 if pred_idx == 2 else p2
                cand_full = {s: (pm_cand[s] if (st.width >= 2 and s in pm_cand) else float(st.pg)) for s, st in stmts_re.items()}
                mc, rows_c, items_c = eval_imdb_resilient(
                    stmts_re, roots_s, base_full, cand_full, len(roots_s), cache_im,
                    record_cache=False, known_baseline_crash_uids=crash_uids,
                )
                gdc = golden_out[aname]
                s_res[aname] = _summarize_arm(
                    aname, tlbl, pbytes, mc["root"], mc["subquery"],
                    gd_same=gdc["plan_regressions"], gd_same_total=gdc["verified"], gd_r50=gdc["q_error_p50_ratio"],
                    meta=ameta,
                )
                _print_row(f"QF/{split_name[:12]}", s_res[aname])

                if split_name == "imdb_fresh_150" and aname in ("wsp_track_a_auto", "wsp_track_ab") and rows_c.get("root"):
                    print(f"[ABBA QF/IMDB-Fresh] Running 30s-timeout 3-col ABBA for {aname}...", flush=True)
                    sk_ov = 0.0 if aname == "wsp_track_a_auto" else tab2_ms
                    with closing(open_imdb_client_retry()) as abba_client:
                        timing_out[aname] = f5.run_paired_wallclock_timing(
                            abba_client,
                            items_c["root"],
                            rows_c["root"],
                            timeout_ms=30000,
                            audit_jsonl_path=out_dir / f"abba_qf_imdb_fresh_{aname}.jsonl",
                            include_unchanged=False,
                            base_inference_ms=inf_b_ms,
                            cand_inference_ms=inf_ta_ms,
                            sketch_overhead_ms=sk_ov,
                        )
                    print(f"[ABBA QF/IMDB-Fresh] {aname} 3-col={json.dumps(timing_out[aname]['three_column_breakdown'])}", flush=True)

            splits_out[split_name] = s_res
    finally:
        stop_imdb_pg()
        bbe._assert_all_pg_stopped()

    rep = {
        "schema": 1,
        "database": "imdb",
        "benchmark": "queryformer_imdb_dual_holdout",
        "plan_source": "pg_explain_read_only",
        "plan_extract_meta": plan_meta,
        "train_info": train_info,
        "router_report": route_rep.as_dict(),
        "auto_calibration": cal_report,
        "golden_200": golden_out,
        "splits": splits_out,
        "paired_wallclock_timing": timing_out,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "queryformer_imdb_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"\n[QF/IMDB DONE] Saved {dest} in {rep['elapsed_s']}s", flush=True)
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", choices=("tpcds", "imdb", "both"), default="both")
    p.add_argument("--epochs", type=int, default=70)
    args = p.parse_args()

    sha_before = _file_sha256(CKPT_PRICE)
    assert sha_before == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch before eval"
    bbe._assert_all_pg_stopped()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.db in ("tpcds", "both"):
        run_tpcds_queryformer(RUNTIME / "queryformer-tpcds-r1", device, epochs=args.epochs)
    if args.db in ("imdb", "both"):
        run_imdb_queryformer(RUNTIME / "queryformer-imdb-r1", device, epochs=args.epochs)

    sha_after = _file_sha256(CKPT_PRICE)
    assert sha_after == WEIGHT_SHA, "official PRICE checkpoint SHA changed!"
    bbe._assert_all_pg_stopped()


if __name__ == "__main__":
    main()
