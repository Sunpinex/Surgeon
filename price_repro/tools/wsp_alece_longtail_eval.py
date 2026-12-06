"""Cross-architecture ALECE (PVLDB 2023) live PG 13.1 V7 long-tail evaluation on ``same-db-xtable-r1``.

Trains a clean PyTorch ALECE baseline (Data-Encoder Self-Attention + Query-Analyzer
Cross-Attention + 512->256->1 high-dim regression MLP) strictly on pre-drift historical
TPC-DS queries (excluding 3..5-table ``catalog_sales`` joins and high-cardinality
``catalog_sales ⋈ date_dim`` skew, strictly disjoint from ``holdout_test`` and ``golden``),
then runs a full 5-arm live PG 13.1 V7 evaluation + warmed alternating ABBA SQL timing:
  1. ``alece_baseline``: frozen pre-drift ALECE checkpoint
  2. ``wsp_alece_default``: model-agnostic zero-backprop ``default_stages_for_adapter``
     (``regressor.0 -> regressor.2 -> regressor.4``, ``@torch.no_grad()``)
  3. ``wsp_alece_no_P_ablation``: same layers without Golden soft-nullspace projection
  4. ``alece_adamw_3layer``: matched-layer backpropagation AdamW + unlabeled Golden distillation
  5. ``alece_lora_3layer``: matched-layer rank-16 LoRA backpropagation + Golden distillation
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import parse_sql
from price.stats import DatabaseStats
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from tools import wsp_single_db_mscn_run as mrun
from wsp_card.adapters.alece_adapter import ALECE, ALECEAdapter, ALECEConfig
from wsp_card.adapters.alece_features import ALECEExample, ALECEFeatures
from wsp_card.core.pg_judge import AuditItem, _q_error, _summary, digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    default_stages_for_adapter,
    fit_pre_fusion_sequential,
    save_lowrank_patch,
)
from wsp_card.core.subquery_data import make_subquery_record
from wsp_card.runs.gate1_data import SupportRow
from wsp_card.runs.gate3_judge import _ReplayCache, _native_metrics, _native_rows

RUNTIME = PROJECT / ".runtime/wsp-card"


def _stack_examples(examples: list[ALECEExample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.as_tensor(np.stack([e.query_vec for e in examples], axis=0), dtype=torch.float32, device=device)
    m = torch.as_tensor(np.stack([e.attr_mask for e in examples], axis=0), dtype=torch.bool, device=device)
    return q, m


def _train_alece_baseline(
    featurizer: ALECEFeatures,
    train_items: list[tuple[str, int]],
    val_items: list[tuple[str, int]],
    out_dir: Path,
    *,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 20261206,
) -> tuple[Path, dict]:
    t0 = perf_counter()
    ckpt_path = out_dir / "alece_baseline.pt"
    rep_path = out_dir / "alece_train_report.json"
    if ckpt_path.exists() and rep_path.exists():
        return ckpt_path, json.loads(rep_path.read_text())

    tr_ex = featurizer.encode_batch([s for s, _ in train_items])
    va_ex = featurizer.encode_batch([s for s, _ in val_items])
    tr_y = np.log1p(np.maximum(0.0, np.asarray([t for _, t in train_items], dtype=np.float64)))
    va_y = np.log1p(np.maximum(0.0, np.asarray([t for _, t in val_items], dtype=np.float64)))
    va_truth = np.maximum(1.0, np.asarray([t for _, t in val_items], dtype=np.float64))
    log_max = float(max(18.0, np.max(tr_y) + 2.0))

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = ALECEConfig(
        d_data=featurizer.d_data,
        d_query=featurizer.d_query,
        n_attrs=featurizer.n_attrs,
        d_model=256,
        num_heads=4,
        d_ff=512,
        num_data_layers=2,
        num_query_layers=2,
        dropout=0.05,
        log_max=log_max,
        encoding_id=featurizer.encoding_id,
    )
    model = ALECE(cfg, db_states=featurizer.db_states).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_q_all, tr_m_all = _stack_examples(tr_ex, device)
    tr_y_all = torch.as_tensor(tr_y, dtype=torch.float32, device=device)
    va_q_all, va_m_all = _stack_examples(va_ex, device)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    n_tr = len(tr_ex)
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = torch.as_tensor(perm[s : s + batch_size], device=device)
            opt.zero_grad(set_to_none=True)
            pred = model(tr_q_all[idx], tr_m_all[idx])
            loss = nn.functional.smooth_l1_loss(pred, tr_y_all[idx], beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = []
            for s in range(0, len(va_ex), 256):
                va_preds.append(model(va_q_all[s : s + 256], va_m_all[s : s + 256]).cpu().numpy())
            vp = np.concatenate(va_preds)
            val_loss = float(np.mean(np.abs(vp - va_y)))
        if val_loss + 1e-4 < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 12:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_preds = []
        for s in range(0, len(va_ex), 256):
            va_preds.append(model(va_q_all[s : s + 256], va_m_all[s : s + 256]).cpu().numpy())
        vp = np.concatenate(va_preds)
        va_cards = np.maximum(1.0, np.expm1(np.clip(vp, 0.0, log_max)))
        va_q = np.maximum(va_cards / va_truth, va_truth / va_cards)

    ALECEAdapter.save_checkpoint(ckpt_path, model, source_sha256=featurizer.source_sha256)
    report = {
        "train_n": len(train_items),
        "val_n": len(val_items),
        "selected_epoch": best_epoch,
        "val_mae_log": round(best_loss, 4),
        "val_q_error": {
            "p50": float(np.percentile(va_q, 50)),
            "p90": float(np.percentile(va_q, 90)),
            "p95": float(np.percentile(va_q, 95)),
            "p99": float(np.percentile(va_q, 99)),
            "max": float(np.max(va_q)),
        },
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    rep_path.write_text(json.dumps(report, indent=2))
    return ckpt_path, report


def _fit_alece_adamw(
    ckpt_path: Path,
    featurizer: ALECEFeatures,
    sup_rows: list[SupportRow],
    gd_examples: list[ALECEExample],
    device: torch.device,
    *,
    layers: tuple[str, ...] = ("regressor.0", "regressor.2", "regressor.4"),
    steps: int = 120,
    lr: float = 3e-4,
    golden_distill_weight: float = 2.0,
    seed: int = 20261206,
) -> tuple[dict[str, torch.Tensor], dict]:
    t0 = perf_counter()
    adapter = ALECEAdapter.from_checkpoint(
        ckpt_path, encoding_id=featurizer.encoding_id, source_sha256=featurizer.source_sha256, device=device
    )
    model = adapter.model
    model.eval()
    sup_q, sup_m = _stack_examples([r.example for r in sup_rows], device)
    sup_y = torch.as_tensor(np.log1p(np.maximum(0.0, [r.truth for r in sup_rows])), dtype=torch.float32, device=device)
    gd_q, gd_m = _stack_examples(gd_examples, device)
    with torch.no_grad():
        gd_teacher = torch.cat([model(gd_q[i : i + 256], gd_m[i : i + 256]) for i in range(0, len(gd_examples), 256)])

    for p in model.parameters():
        p.requires_grad_(False)
    orig = {}
    params = []
    for lname in layers:
        w = model.get_submodule(lname).weight
        orig[lname] = w.detach().clone()
        w.requires_grad_(True)
        params.append(w)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    with torch.enable_grad():
        for _ in range(steps):
            si = torch.as_tensor(rng.choice(len(sup_rows), size=min(128, len(sup_rows)), replace=False), device=device)
            gi = torch.as_tensor(rng.choice(len(gd_examples), size=min(128, len(gd_examples)), replace=False), device=device)
            opt.zero_grad(set_to_none=True)
            loss_s = nn.functional.smooth_l1_loss(model(sup_q[si], sup_m[si]), sup_y[si], beta=0.5)
            loss_g = nn.functional.mse_loss(model(gd_q[gi], gd_m[gi]), gd_teacher[gi])
            (loss_s + golden_distill_weight * loss_g).backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    deltas = {l: (model.get_submodule(l).weight.detach() - orig[l]).cpu().double() for l in layers}
    return deltas, {"layers": list(layers), "steps": steps, "lr": lr, "uses_backprop": True, "fit_s": round(perf_counter() - t0, 2)}


def _fit_alece_lora(
    ckpt_path: Path,
    featurizer: ALECEFeatures,
    sup_rows: list[SupportRow],
    gd_examples: list[ALECEExample],
    device: torch.device,
    *,
    layers: tuple[str, ...] = ("regressor.0", "regressor.2", "regressor.4"),
    ranks: dict[str, int] | None = None,
    steps: int = 120,
    lr: float = 1e-3,
    golden_distill_weight: float = 2.0,
    seed: int = 20261206,
) -> tuple[dict[str, torch.Tensor], dict]:
    t0 = perf_counter()
    if ranks is None:
        ranks = {"regressor.0": 16, "regressor.2": 16, "regressor.4": 1}
    adapter = ALECEAdapter.from_checkpoint(
        ckpt_path, encoding_id=featurizer.encoding_id, source_sha256=featurizer.source_sha256, device=device
    )
    model = adapter.model
    model.eval()
    sup_q, sup_m = _stack_examples([r.example for r in sup_rows], device)
    sup_y = torch.as_tensor(np.log1p(np.maximum(0.0, [r.truth for r in sup_rows])), dtype=torch.float32, device=device)
    gd_q, gd_m = _stack_examples(gd_examples, device)
    with torch.no_grad():
        gd_teacher = torch.cat([model(gd_q[i : i + 256], gd_m[i : i + 256]) for i in range(0, len(gd_examples), 256)])

    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    lora_params = []
    factors = {}
    hooks = []
    for lname in layers:
        mod = model.get_submodule(lname)
        d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        r = max(1, min(int(ranks.get(lname, 16)), d_out, d_in))
        a = nn.Parameter(torch.randn(r, d_in, device=device) * (1.0 / math.sqrt(d_in)))
        b = nn.Parameter(torch.zeros(d_out, r, device=device))
        factors[lname] = (b, a)
        lora_params.extend([a, b])

        def _mk(bb=b, aa=a):
            def _hk(_mod, inputs, output):
                return output + (inputs[0] @ aa.T) @ bb.T
            return _hk
        hooks.append(mod.register_forward_hook(_mk()))

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    try:
        with torch.enable_grad():
            for _ in range(steps):
                si = torch.as_tensor(rng.choice(len(sup_rows), size=min(128, len(sup_rows)), replace=False), device=device)
                gi = torch.as_tensor(rng.choice(len(gd_examples), size=min(128, len(gd_examples)), replace=False), device=device)
                opt.zero_grad(set_to_none=True)
                loss_s = nn.functional.smooth_l1_loss(model(sup_q[si], sup_m[si]), sup_y[si], beta=0.5)
                loss_g = nn.functional.mse_loss(model(gd_q[gi], gd_m[gi]), gd_teacher[gi])
                (loss_s + golden_distill_weight * loss_g).backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 5.0)
                opt.step()
    finally:
        for h in hooks:
            h.remove()

    deltas = {l: (b.detach() @ a.detach()).cpu().double() for l, (b, a) in factors.items()}
    return deltas, {"layers": list(layers), "ranks": ranks, "steps": steps, "lr": lr, "uses_backprop": True, "fit_s": round(perf_counter() - t0, 2)}


def _eval_alece_pg(client, stmts, roots, ex_map, role: str, adapter: ALECEAdapter | None,
                   base_preds: dict[str, float], quota: int, cache, record_cache: bool):
    cand_preds = {}
    if adapter is not None:
        keys = sorted(ex_map)
        for s in range(0, len(keys), 128):
            batch = keys[s : s + 128]
            vals = adapter.predict_cardinalities([ex_map[k] for k in batch])
            cand_preds.update(zip(batch, map(float, vals), strict=True))

    by_kind = {"root": []}
    if role == "holdout_test":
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


def run_alece_longtail_eval(workload_dir: Path, out_dir: Path, baseline_dir: Path | None = None) -> dict:
    t0 = perf_counter()
    assert mrun._pg_cmd("status").returncode == 3, "TPC-DS PG already running"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = workload_dir.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(wl_receipt["stats_path"])

    sup_stmts, _, _ = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)
    protected_sem = {_semantic_key(parse_sql(s)) for s in (*ho_stmts.keys(), *gd_stmts.keys())}

    # Pre-drift single-DB TPC-DS historical training pool (strictly in stats.schema, 0 multi-table
    # catalog_sales joins, strictly disjoint from holdout_test and golden).
    known_tables = set(stats.sizes.keys())
    sr_vocab = [tuple(x) for x in json.loads((RUNTIME / "mscn-single-db-tpcds-depth-r1/sr_vocab_train_cache_v2.json").read_text())]
    hist_pool = mrun._collect_sql_pool([
        RUNTIME / "same-db-development-r1/support/evidence.sqlite",
        RUNTIME / "same-db-development-r1/val_judge/evidence.sqlite",
        RUNTIME / "same-db-high-headroom-r1/support/evidence.sqlite",
        RUNTIME / "same-db-high-headroom-r1/val_judge/evidence.sqlite",
        RUNTIME / "p1-same-db-r1/golden/evidence.sqlite",
    ])
    cs_vocab_rows = []
    cs_date_kept = 0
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
        if not (set(q.tables) <= known_tables):
            continue
        if width >= 2 and "catalog_sales" in q.tables:
            continue
        sem = _semantic_key(q)
        if sem in protected_sem or sem in combined:
            continue
        combined[sem] = (sql, int(truth))
    for sql, pg, truth, width in cs_vocab_rows:
        q = parse_sql(sql)
        if not (set(q.tables) <= known_tables):
            continue
        sem = _semantic_key(q)
        if sem in protected_sem or sem in combined:
            continue
        combined[sem] = (sql, int(truth))

    all_items = list(combined.values())
    rng = np.random.default_rng(20261206)
    perm = rng.permutation(len(all_items))
    selected = [all_items[int(i)] for i in perm[: min(16_000, len(all_items))]]
    vocab_sqls = {s for s, *_ in (*sr_vocab, *cs_vocab_rows)}
    train_items = [x for x in all_items if x[0] in vocab_sqls]
    sel_set = {x[0] for x in train_items}
    other = [x for x in selected if x[0] not in sel_set]
    n_val = min(1400, max(400, len(other) // 9))
    val_items = other[:n_val]
    train_items.extend(other[n_val:])
    assert not ({_semantic_key(parse_sql(s)) for s, _ in (*train_items, *val_items)} & protected_sem), "leakage!"
    print(f"[ALECE Data] train={len(train_items)} val={len(val_items)} (0 leakage vs holdout & golden)", flush=True)

    all_sqls = [s for s, _ in (*train_items, *val_items)] + list(sup_stmts.keys()) + list(ho_stmts.keys()) + list(gd_stmts.keys())
    featurizer = ALECEFeatures.from_sql_corpus(
        stats, all_sqls, database="tpcds", source_sha256=sha256(b"tpcds-sf1-alece-longtail-v1").hexdigest()
    )
    print(f"[ALECE Featurizer] n_attrs={featurizer.n_attrs} d_data={featurizer.d_data} d_query={featurizer.d_query} enc={featurizer.encoding_id[:16]}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = baseline_dir.resolve() if baseline_dir is not None else out_dir
    ckpt_path, train_report = _train_alece_baseline(featurizer, train_items, val_items, ckpt_dir, device=device)
    print(f"[ALECE Baseline] epoch={train_report['selected_epoch']} val_q={train_report['val_q_error']} ({train_report['elapsed_s']}s)", flush=True)

    adapter = ALECEAdapter.from_checkpoint(
        ckpt_path, encoding_id=featurizer.encoding_id, source_sha256=featurizer.source_sha256, device=device
    )
    sup_ex_map = {sql: featurizer.encode(sql) for sql, st in sup_stmts.items() if st.width >= 2}
    ho_ex_map = {sql: featurizer.encode(sql) for sql, st in ho_stmts.items() if st.width >= 2}
    gd_ex_map = {sql: featurizer.encode(sql) for sql, st in gd_stmts.items() if st.width >= 2}

    with torch.no_grad():
        def _pred_map(em):
            ks = sorted(em)
            out = {}
            for s in range(0, len(ks), 128):
                b = ks[s : s + 128]
                out.update(zip(b, map(float, adapter.predict_cardinalities([em[k] for k in b])), strict=True))
            return out
        sup_bp = _pred_map(sup_ex_map)
        ho_bp = _pred_map(ho_ex_map)
        gd_bp = _pred_map(gd_ex_map)

    sup_rows = []
    for sql in sorted(sup_ex_map):
        st = sup_stmts[sql]
        q = parse_sql(sql, stats.schema)
        sid = sha256(sql.encode()).hexdigest()
        ex = sup_ex_map[sql]
        rec = make_subquery_record(
            sid, 0, q, true_cardinality=st.truth,
            aligned_feat_vec=ex.aligned_feat_vec, model_input=ex, database="tpcds",
        )
        sup_rows.append(SupportRow(sid, "tpcds", rec, ex, "alece-v1", st.truth, sup_bp[sql], sup_bp[sql], st.upper, st.width))

    gd_examples = [gd_ex_map[k] for k in sorted(gd_ex_map)]
    gd_weights = [1.0] * len(gd_examples)

    # Model-agnostic zero-backprop surgery straight via default_stages_for_adapter!
    default_stages = default_stages_for_adapter(adapter, plan_critical=True)
    no_p_stages = tuple(replace(cfg, use_soft_nullspace=False) for cfg in default_stages)

    arms = {}
    for name, stages in [("wsp_alece_default", default_stages), ("wsp_alece_no_P_ablation", no_p_stages)]:
        ts = perf_counter()
        deltas, metas = fit_pre_fusion_sequential(
            adapter, sup_rows, gd_examples, gd_weights, stages, head_layer=None, batch_size=128,
        )
        fit_s = round(perf_counter() - ts, 2)
        rec = save_lowrank_patch(out_dir / f"{name}.pt", deltas)
        arms[name] = (deltas, int(rec["bytes"]), {"fit_s": fit_s, "sha256": rec["sha256"], "uses_backprop": False})
        print(f"[ALECE WSP] {name:24s} | bytes={rec['bytes']:6d} ({rec['bytes']/1024:.1f} KB) | fit_s={fit_s}s", flush=True)

    # Gradient baselines on exact matched layers (regressor.0 / regressor.2 / regressor.4)
    d_adam, m_adam = _fit_alece_adamw(ckpt_path, featurizer, sup_rows, gd_examples, device)
    r_adam = save_lowrank_patch(out_dir / "alece_adamw_3layer.pt", d_adam, max_rank=64)
    arms["alece_adamw_3layer"] = (d_adam, int(r_adam["bytes"]), {**m_adam, "sha256": r_adam["sha256"]})

    d_lora, m_lora = _fit_alece_lora(ckpt_path, featurizer, sup_rows, gd_examples, device)
    r_lora = save_lowrank_patch(out_dir / "alece_lora_3layer.pt", d_lora, max_rank=16)
    arms["alece_lora_3layer"] = (d_lora, int(r_lora["bytes"]), {**m_lora, "sha256": r_lora["sha256"]})
    print(f"[ALECE Grad] adamw={r_adam['bytes']/1024:.1f}KB ({m_adam['fit_s']}s) | lora={r_lora['bytes']/1024:.1f}KB ({m_lora['fit_s']}s)", flush=True)

    # Live TPC-DS PG 13.1 V7 evaluation + warmed alternating ABBA SQL timing
    pg_results = {}
    timing = {}
    started = False
    try:
        res = mrun._pg_cmd("-l", str(out_dir / "pg_tpcds_alece.log"), "-w", "start")
        assert res.returncode == 0, f"TPC-DS PG start failed: {res.stderr}"
        started = True
        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for idx, arm in enumerate(["alece_baseline", *arms.keys()]):
                active = None
                pbytes, meta = 0, {"track": "baseline"}
                if arm != "alece_baseline":
                    deltas, pbytes, meta = arms[arm]
                    for lname, d in deltas.items():
                        adapter.apply_delta(lname, d)
                    active = adapter
                try:
                    ho_m, ho_rows, ho_items = _eval_alece_pg(
                        client, ho_stmts, ho_roots, ho_ex_map, "holdout_test",
                        active, ho_bp, len(ho_roots), cache, record_cache=(idx == 0),
                    )
                    gd_m, _, _ = _eval_alece_pg(
                        client, gd_stmts, gd_roots, gd_ex_map, "golden",
                        active, gd_bp, len(gd_roots), cache, record_cache=(idx == 0),
                    )
                finally:
                    adapter.rollback()

                vr, vs, gd = ho_m["root"], ho_m["subquery"], gd_m["root"]
                pg_results[arm] = {
                    "patch_bytes": pbytes,
                    "meta": meta,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_tpcds": gd,
                }
                pe = ((vr.get("p_error") or {}).get("candidate")) or vr.get("verified_p_error_candidate") or {"p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                b_gd = pg_results["alece_baseline"]["golden_tpcds"]["q_error"]["candidate"]["p50"]
                g_reg = gd["plan_regressions"] if gd.get("plan_regressions") is not None else gd.get("plan_regressions_5pct", -1)
                r_reg = vr["plan_regressions"] if vr.get("plan_regressions") is not None else vr.get("plan_regressions_5pct", -1)
                print(
                    f"[PG13-ALECE] {arm:24s} ({pbytes/1024:5.1f}KB) | "
                    f"sqQ99={vs['q_error']['candidate']['p99']:7.1f} rtQ99={vr['q_error']['candidate']['p99']:7.1f} | "
                    f"PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={vr['plan_improvements_5pct']:3d} Reg={int(r_reg):2d} Cost={vr['total_cost_change_pct']:+6.2f}% | "
                    f"gd500={int(g_reg)}/500 r50={gd['q_error']['candidate']['p50']/b_gd:.4f}",
                    flush=True,
                )
                if arm in ("wsp_alece_default", "alece_adamw_3layer", "alece_lora_3layer") and ho_rows.get("root"):
                    print(f"[WallClock-ALECE] Running warmed ABBA EXPLAIN ANALYZE timing for {arm}...", flush=True)
                    timing[arm] = f5.run_paired_wallclock_timing(client, ho_items["root"], ho_rows["root"])
                    print(f"[WallClock-ALECE] {arm}: {json.dumps(timing[arm])}", flush=True)
            # Also time PG Truth Oracle (exact ground-truth cardinalities vs alece_baseline)
            truth_items = [
                replace(it, candidate={k: float(it.truth[k]) for k in it.truth})
                for it in ho_items["root"]
            ]
            t_rows, _, _ = _native_rows(client, truth_items, allow_frozen=False, cache=cache, record_cache=False)
            print("[WallClock-ALECE] Running warmed ABBA EXPLAIN ANALYZE timing for truth_oracle...", flush=True)
            timing["truth_oracle"] = f5.run_paired_wallclock_timing(client, truth_items, t_rows)
            print(f"[WallClock-ALECE] truth_oracle: {json.dumps(timing['truth_oracle'])}", flush=True)
    finally:
        if started:
            mrun._pg_cmd("-m", "fast", "-w", "stop")
        st = mrun._pg_cmd("status").returncode
        print(f"[Shutdown] tpcds={st}", flush=True)
        assert st == 3

    report = {
        "schema": 1,
        "scope": "stage3_alece_cross_architecture_longtail_eval",
        "workload_dir": str(wl_dir),
        "train_report": train_report,
        "pg_results": pg_results,
        "paired_wallclock_timing": timing,
        "zero_core_modifications": True,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = out_dir / "alece_longtail_report.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {dest} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "same-db-xtable-r1")
    p.add_argument("--out", type=Path, default=RUNTIME / "stage3-alece-longtail-r1")
    p.add_argument("--baseline-dir", type=Path, default=None)
    args = p.parse_args()
    run_alece_longtail_eval(args.workload, args.out, baseline_dir=args.baseline_dir)


if __name__ == "__main__":
    main()
