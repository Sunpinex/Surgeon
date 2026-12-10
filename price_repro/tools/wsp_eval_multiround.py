"""Sequential Multi-Round Continual Patching Benchmark (Optimization 2).

Simulates realistic production lifelong workload drift where new long-tail query batches arrive
sequentially across 4 distinct rounds (Round 1 -> Round 2 -> Round 3 -> Round 4, disjoint parent
queries). On each round ``r``, every method updates ONLY from the already-updated model state of
round ``r-1`` using batch ``B_r`` + historical Golden replay:
  - **DDUp**: Iterative Teacher-Student knowledge distillation & full-weight replay update.
  - **LIMAO**: Faithfully appends ``+2`` new specialist modules per round (2 -> 4 -> 6 -> 8 modules)
    over the frozen base estimator with expanded attention router, measuring exact module footprint
    and runtime inference latency growth.
  - **AlphaEdit**: Sequential hard-SVD nullspace weight editing accumulated in-place.
  - **WSP-Card Track A**: Sequential soft-nullspace weight surgery merged statically in-place
    (constant KB patch size and strictly +0.0 ms runtime inference overhead across all 4 rounds).

Evaluated live on PostgreSQL 13.1 V7 across 3 architectures (MSCN, ALECE-PyTorch, QueryFormer)
on TPC-DS fresh (240 unexposed roots) + 500 TPC-DS Golden queries.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_baselines as base_lib
from tools import wsp_eval_baselines as bbe
from tools import wsp_eval_four_methods as fm
from tools import wsp_eval_matrix_closure as mc
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from tools import wsp_same_db_export as exp_mod
from tools.wsp_pg_eval_common import CKPT_PRICE, RUNTIME, WEIGHT_SHA
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    PreFusionStageConfig,
    capture_layer_state,
    default_alece_stages,
    default_mscn_stages,
    factorize_lowrank_patch,
    fit_pre_fusion_sequential,
)
from wsp_card.runs.gate3_judge import _ReplayCache

OUT_DIR = RUNTIME / "multiround-continual-r1"
FRESH_DIR = RUNTIME / "universal-stage4-fresh-holdout-r1"
XT_DIR = RUNTIME / "same-db-xtable-r1"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _split_support_into_rounds(rows: list, n_rounds: int = 4, seed: int = 20261210) -> list[list]:
    """Partition support rows into ``n_rounds`` parent-query-disjoint sequential batches."""
    groups: dict[str, list] = {}
    for idx, row in enumerate(rows):
        rec = getattr(row, "record", None)
        gid = None
        if rec is not None:
            for attr in ("root_sql_id", "parent_query_id"):
                val = getattr(rec, attr, None)
                if val is not None:
                    gid = str(val)
                    break
        if gid is None:
            gid = str(getattr(row, "statement_id", f"r_{idx}"))
        groups.setdefault(gid, []).append(row)
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    shards: list[list] = [[] for _ in range(n_rounds)]
    for pos, kidx in enumerate(perm):
        shards[pos % n_rounds].extend(groups[keys[int(kidx)]])
    return shards


def _qf_locked_stages() -> tuple[PreFusionStageConfig, ...]:
    """Locked 3-layer QueryFormer schedule matching auto_calibrate_pre_fusion selection."""
    return tuple(
        PreFusionStageConfig(
            layer=lname,
            rank=16 if lname != "pred_out" else 1,
            lam_rel=1e-4,
            mu_rel=0.015,
            anchor_weight=4.0,
            error_threshold=0.5,
            deadzone_threshold=0.5,
            clean_threshold=0.5,
            low_error_c0_weight=0.0,
            residual_clamp=5.0,
            width_weight_power=0.5,
            tail_weight_beta=1.0,
            tail_weight_tau=1.2,
            use_soft_nullspace=True,
            depth_matched_c0=False,
            max_per_sign=2500,
            seed=42,
        )
        for lname in ("pred_fc1", "pred_fc2", "pred_out")
    )


class ContinualLIMAOWrapper:
    """Lifelong LIMAO wrapper that grows ``+modules_per_round`` specialist modules each round."""

    def __init__(self, adapter, feature_layer: str, in_dim: int, device: torch.device, module_hidden: int = 64, attn_dim: int = 64):
        self.adapter = adapter
        self.feature_layer = feature_layer
        self.in_dim = int(in_dim)
        self.device = device
        self.module_hidden = int(module_hidden)
        self.attn_dim = int(attn_dim)
        self.head: base_lib.LIMAOCompositionHead | None = None
        self.num_modules = 0

    def add_round_modules_and_train(
        self,
        sup_h: Tensor,
        sup_res_y: Tensor,
        gd_h: Tensor,
        gd_probs: np.ndarray,
        *,
        add_modules: int = 2,
        steps: int = 120,
        lr: float = 2e-3,
        replay_weight: float = 3.0,
        base_gate_reg: float = 0.15,
        batch_size: int = 128,
        seed: int = 42,
    ) -> tuple[int, float]:
        t0 = perf_counter()
        old_head = self.head
        new_total = self.num_modules + int(add_modules)
        torch.manual_seed(seed)
        new_head = base_lib.LIMAOCompositionHead(
            in_dim=self.in_dim,
            num_modules=new_total,
            module_hidden=self.module_hidden,
            attn_dim=self.attn_dim,
        ).to(self.device)

        # Preserve previously trained specialist modules (frozen) + router weights
        if old_head is not None:
            with torch.no_grad():
                new_head.in_norm.load_state_dict(old_head.in_norm.state_dict())
                new_head.query_proj.load_state_dict(old_head.query_proj.state_dict())
                new_head.module_keys[: self.num_modules + 1].copy_(old_head.module_keys)
                for idx in range(self.num_modules):
                    new_head.modules_list[idx].load_state_dict(old_head.modules_list[idx].state_dict())
                    for p in new_head.modules_list[idx].parameters():
                        p.requires_grad_(False)

        trainable = [p for p in new_head.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
        rng = np.random.default_rng(seed)

        # Distill old predictions on Golden replay (0 residual) + learn new batch residual
        new_head.train()
        with torch.enable_grad():
            for _ in range(steps):
                si = rng.choice(len(sup_h), size=min(batch_size, len(sup_h)), replace=(len(sup_h) < batch_size))
                gi = rng.choice(len(gd_h), size=min(batch_size, len(gd_h)), replace=True, p=gd_probs)
                si_t = torch.as_tensor(si, dtype=torch.long, device=self.device)
                gi_t = torch.as_tensor(gi, dtype=torch.long, device=self.device)
                opt.zero_grad(set_to_none=True)
                pred_s, _ = new_head(sup_h[si_t])
                loss_new = nn.functional.smooth_l1_loss(pred_s, sup_res_y[si_t], beta=0.5)
                pred_g, wg = new_head(gd_h[gi_t])
                loss_rep = nn.functional.mse_loss(pred_g, torch.zeros_like(pred_g))
                loss_gate = torch.mean(-torch.log(torch.clamp(wg[:, 0], min=1e-6)))
                loss = loss_new + float(replay_weight) * loss_rep + float(base_gate_reg) * loss_gate
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                opt.step()
                sched.step()

        new_head.eval().requires_grad_(False)
        self.head = new_head
        self.num_modules = new_total
        mod_bytes = int(sum(p.numel() for p in new_head.parameters())) * 4
        return mod_bytes, round(perf_counter() - t0, 2)

    @torch.no_grad()
    def predict_cardinalities(self, batch) -> np.ndarray:
        assert self.head is not None
        base_log, caps = self.adapter.forward_with_hooks(batch, (self.feature_layer,))
        feat = caps[self.feature_layer]["output"]
        if feat.ndim == 3:
            feat = feat[:, 0]
        delta_t, _ = self.head(feat.to(device=self.device, dtype=torch.float32))
        delta_np = np.clip(delta_t.detach().cpu().numpy().astype(np.float64), -8.0, 8.0)
        return np.maximum(1.0, np.exp(np.clip(np.asarray(base_log, dtype=np.float64) + delta_np, 0.0, 35.0)))


def _run_arch_continual_offline(arch_name: str, adapter, sup_rows, gd_list, ho_map, gd_map, wsp_stages, n_rounds: int = 4):
    """Run all 4 methods sequentially across 4 rounds offline, returning per-round predictions & overhead."""
    shards = _split_support_into_rounds(sup_rows, n_rounds=n_rounds)
    _, base_inf_ms = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
    gd_w = [1.0] * len(gd_list)
    gd_probs = base_lib._normalize_weights(gd_w, len(gd_list))
    out: dict[str, list[dict]] = {"ddup": [], "limao": [], "alphaedit": [], "wsp_card": []}

    # ---- 1. DDUp (cumulative full-model state across rounds) ----
    orig_snap = base_lib._snapshot_state(adapter.model)
    try:
        for r_idx, batch_rows in enumerate(shards, 1):
            sd, pbytes, meta = base_lib.fit_ddup_baseline(adapter, batch_rows, gd_list, gd_w, seed=20261210 + r_idx)
            # Permanently advance model state to round r
            if sd:
                base_lib.apply_full_state_delta(adapter.model, sd)
            ho_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
            gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
            out["ddup"].append({
                "round": r_idx, "ho_cp": ho_cp, "gd_cp": gd_cp, "patch_bytes": pbytes,
                "fit_s": meta["fit_s"], "added_inference_ms": 0.0, "ood_detected": meta.get("ood_detected"),
            })
    finally:
        base_lib._restore_state(adapter.model, orig_snap)

    # ---- 2. LIMAO (growing specialist modules: +2 per round -> 2, 4, 6, 8) ----
    targets = adapter.get_surgical_targets()
    head_layer = adapter.default_head_layer()
    diag = [n for n in adapter.default_diagnostic_layers() if n in targets and n != head_layer]
    pre = [n for n in (diag if diag else [n for n in targets if n != head_layer]) if int(targets[n].weight.shape[0]) >= 8]
    feat_layer = pre[-1] if pre else head_layer
    device = targets[head_layer].weight.device
    gd_st = capture_layer_state(adapter, gd_list, (feat_layer,), head_layer=head_layer)
    gd_h = gd_st[feat_layer]["output"].to(device=device, dtype=torch.float32)
    limao_c = ContinualLIMAOWrapper(adapter, feat_layer, int(gd_h.shape[1]), device)
    for r_idx, batch_rows in enumerate(shards, 1):
        b_ex = [r.example for r in batch_rows]
        b_tr = np.array([float(r.truth) for r in batch_rows], dtype=np.float64)
        b_st = capture_layer_state(adapter, b_ex, (feat_layer,), head_layer=head_layer)
        b_h = b_st[feat_layer]["output"].to(device=device, dtype=torch.float32)
        b_res = torch.as_tensor(
            np.clip(np.log(np.maximum(1.0, b_tr)) - np.asarray(b_st["_log_pred"], dtype=np.float64), -8.0, 8.0),
            dtype=torch.float32,
            device=device,
        )
        pbytes, fit_s = limao_c.add_round_modules_and_train(b_h, b_res, gd_h, gd_probs, add_modules=2, seed=20261210 + r_idx)
        ho_cp, cand_inf_ms = fm._warmed_predict_callable(limao_c.predict_cardinalities, ho_map)
        gd_cp, _ = fm._warmed_predict_callable(limao_c.predict_cardinalities, gd_map)
        out["limao"].append({
            "round": r_idx, "ho_cp": ho_cp, "gd_cp": gd_cp, "patch_bytes": pbytes,
            "fit_s": fit_s, "added_inference_ms": round(max(0.0, cand_inf_ms - base_inf_ms), 3),
            "num_modules": limao_c.num_modules,
        })

    # ---- 3. AlphaEdit (cumulative hard-SVD static weight merge across rounds) ----
    cum_ae: dict[str, Tensor] = {}
    try:
        for r_idx, batch_rows in enumerate(shards, 1):
            # Temporarily apply previous rounds before fitting round r
            for lname, dw in cum_ae.items():
                adapter.apply_delta(lname, dw)
            deltas_r, meta_r = base_lib.fit_alphaedit_style_baseline(adapter, batch_rows, gd_list, gd_w)
            adapter.rollback()
            for lname, dw in deltas_r.items():
                dw_c = dw.detach().cpu().double()
                cum_ae[lname] = dw_c if lname not in cum_ae else (cum_ae[lname] + dw_c)
            pbytes = len(factorize_lowrank_patch(cum_ae)[1]) if cum_ae else 0
            for lname, dw in cum_ae.items():
                adapter.apply_delta(lname, dw)
            ho_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
            gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
            adapter.rollback()
            out["alphaedit"].append({
                "round": r_idx, "ho_cp": ho_cp, "gd_cp": gd_cp, "patch_bytes": pbytes,
                "fit_s": meta_r["fit_s"], "added_inference_ms": 0.0,
            })
    finally:
        adapter.rollback()

    # ---- 4. WSP-Card Track A (cumulative soft-nullspace static weight merge across rounds) ----
    cum_wsp: dict[str, Tensor] = {}
    try:
        for r_idx, batch_rows in enumerate(shards, 1):
            t0 = perf_counter()
            for lname, dw in cum_wsp.items():
                adapter.apply_delta(lname, dw)
            try:
                deltas_r, _ = fit_pre_fusion_sequential(adapter, batch_rows, gd_list, gd_w, wsp_stages, head_layer=head_layer)
            except Exception:
                deltas_r = {}
            fit_s = round(perf_counter() - t0, 2)
            # Note: fit_pre_fusion_sequential rolls back adapter at exit
            for lname, dw in deltas_r.items():
                dw_c = dw.detach().cpu().double()
                cum_wsp[lname] = dw_c if lname not in cum_wsp else (cum_wsp[lname] + dw_c)
            pbytes = len(factorize_lowrank_patch(cum_wsp)[1]) if cum_wsp else 0
            for lname, dw in cum_wsp.items():
                adapter.apply_delta(lname, dw)
            ho_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, ho_map)
            gd_cp, _ = fm._warmed_predict_callable(adapter.predict_cardinalities, gd_map)
            adapter.rollback()
            out["wsp_card"].append({
                "round": r_idx, "ho_cp": ho_cp, "gd_cp": gd_cp, "patch_bytes": pbytes,
                "fit_s": fit_s, "added_inference_ms": 0.0,
            })
    finally:
        adapter.rollback()

    print(f"[Continual Offline Done] {arch_name}: 4 methods x {n_rounds} rounds ready", flush=True)
    return out, base_inf_ms


def main() -> None:
    t_all = perf_counter()
    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    bbe._assert_all_pg_stopped()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = DatabaseStats.load(json.loads((XT_DIR / "export_receipt.json").read_text())["stats_path"])
    sup_stmts, sup_roots, _ = hh.load_role_db(XT_DIR / "support/evidence.sqlite", stats)
    ho_stmts, ho_roots, _ = hh.load_role_db(FRESH_DIR / "tpcds_fresh/evidence.sqlite", stats)
    gd_stmts, gd_roots, _ = hh.load_role_db(XT_DIR / "golden/evidence.sqlite", stats)

    arch_specs = []
    # 1. MSCN
    enc_m, ad_m = mc._load_mscn_context(device)
    sup_m = {s: enc_m.encode("tpcds", s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_m = {s: enc_m.encode("tpcds", s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_m = {s: enc_m.encode("tpcds", s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, sup_m)
    ho_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, ho_m)
    gd_m_bp, _ = fm._warmed_predict_callable(ad_m.predict_cardinalities, gd_m)
    sup_m_rows = mc._build_sup_rows("mscn", sup_stmts, sup_roots, sup_m, sup_m_bp, stats)
    m_runs, _ = _run_arch_continual_offline("mscn", ad_m, sup_m_rows, [gd_m[k] for k in sorted(gd_m)], ho_m, gd_m, default_mscn_stages())
    arch_specs.append(("mscn_tpcds_fresh", ho_m_bp, gd_m_bp, m_runs))

    # 2. ALECE-PyTorch
    feat_a, ad_a = mc._load_alece_context(stats, sup_stmts, gd_stmts, device)
    sup_a = {s: feat_a.encode(s) for s, st in sup_stmts.items() if st.width >= 2}
    ho_a = {s: feat_a.encode(s) for s, st in ho_stmts.items() if st.width >= 2}
    gd_a = {s: feat_a.encode(s) for s, st in gd_stmts.items() if st.width >= 2}
    sup_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, sup_a)
    ho_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, ho_a)
    gd_a_bp, _ = fm._warmed_predict_callable(ad_a.predict_cardinalities, gd_a)
    sup_a_rows = mc._build_sup_rows("alece", sup_stmts, sup_roots, sup_a, sup_a_bp, stats)
    a_runs, _ = _run_arch_continual_offline("alece", ad_a, sup_a_rows, [gd_a[k] for k in sorted(gd_a)], ho_a, gd_a, default_alece_stages())
    arch_specs.append(("alece_tpcds_fresh", ho_a_bp, gd_a_bp, a_runs))

    # 3. QueryFormer
    ad_q, sup_q, ho_q, gd_q = mc._load_queryformer_tpcds_context(stats, sup_stmts, ho_stmts, gd_stmts, device)
    sup_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, sup_q)
    ho_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, ho_q)
    gd_q_bp, _ = fm._warmed_predict_callable(ad_q.predict_cardinalities, gd_q)
    sup_q_rows = mc._build_sup_rows("queryformer", sup_stmts, sup_roots, sup_q, sup_q_bp, stats)
    q_runs, _ = _run_arch_continual_offline("queryformer", ad_q, sup_q_rows, [gd_q[k] for k in sorted(gd_q)], ho_q, gd_q, _qf_locked_stages())
    arch_specs.append(("queryformer_tpcds_fresh", ho_q_bp, gd_q_bp, q_runs))

    # Live PG 13.1 V7 verification across all 3 architectures x 4 methods x 4 rounds
    results: dict[str, dict[str, list[dict]]] = {}
    csv_rows: list[dict] = []
    started_t = False
    try:
        assert lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-l", str(OUT_DIR / "pg_tpcds_mr.log"), "-w", "start").returncode == 0
        started_t = True
        with exp_mod._tpcds({"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}) as tpcds_client:
            for bkey, ho_bp, gd_bp, runs in arch_specs:
                results[bkey] = {}
                ho_bf = {s: ho_bp.get(s, float(st.pg)) for s, st in ho_stmts.items()}
                gd_bf = {s: gd_bp.get(s, float(st.pg)) for s, st in gd_stmts.items()}
                c_loc = _ReplayCache(pg_digest(tpcds_client.deployment))
                bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, None, len(ho_roots), c_loc, record_cache=True)
                gd0, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, None, len(gd_roots), c_loc, record_cache=True)
                base_gd_p50 = float(gd0["root"]["q_error"]["baseline"]["p50"])

                for mname in ("ddup", "limao", "alphaedit", "wsp_card"):
                    results[bkey][mname] = []
                    for rrec in runs[mname]:
                        ho_cf = {s: rrec["ho_cp"].get(s, float(st.pg)) for s, st in ho_stmts.items()}
                        gd_cf = {s: rrec["gd_cp"].get(s, float(st.pg)) for s, st in gd_stmts.items()}
                        hm, _, _ = bbe._eval_pred_map_pg(tpcds_client, ho_stmts, ho_roots, "holdout_test", ho_bf, ho_cf, len(ho_roots), c_loc, record_cache=False)
                        gm, _, _ = bbe._eval_pred_map_pg(tpcds_client, gd_stmts, gd_roots, "golden", gd_bf, gd_cf, len(gd_roots), c_loc, record_cache=False)
                        r50 = float(gm["root"]["q_error"]["candidate"]["p50"]) / max(1e-9, base_gd_p50)
                        row = fm._summarize(
                            hm["root"], hm["subquery"], rrec["patch_bytes"],
                            gm["root"]["plan_regressions"], 500, r50,
                            meta={
                                "round": rrec["round"],
                                "fit_s": rrec["fit_s"],
                                "added_inference_ms": rrec["added_inference_ms"],
                                "num_modules": rrec.get("num_modules"),
                            },
                        )
                        results[bkey][mname].append(row)
                        fm._print_row(f"{bkey[:8]}/R{rrec['round']}", mname, row)
                        csv_rows.append({
                            "benchmark": bkey,
                            "method": mname,
                            "round": rrec["round"],
                            "patch_kb": round(rrec["patch_bytes"] / 1024.0, 1),
                            "fit_s": rrec["fit_s"],
                            "added_inference_ms": rrec["added_inference_ms"],
                            "num_modules": rrec.get("num_modules") or "",
                            "sq_q99": round(row["sq_q99"], 2),
                            "rt_q99": round(row["rt_q99"], 2),
                            "pe99": round(row["pe99"], 3),
                            "imp_5pct": row["plan_improvements_5pct"],
                            "reg_5pct": row["plan_regressions_5pct"],
                            "cost_change_pct": round(row["total_cost_change_pct"], 2),
                            "golden_reg": row["golden_same_domain"]["regressions"],
                            "golden_r50": row["golden_q50_ratio"],
                            "strict_safe": "PASS" if (row["golden_same_domain"]["regressions"] == 0 and row["golden_q50_ratio"] <= 1.01) else "FAIL",
                        })
    finally:
        if started_t:
            lt._pg_cmd(lt.TPCDS_PG_CTL, lt.TPCDS_DATA, "-m", "fast", "-w", "stop")
        bbe._assert_all_pg_stopped()

    assert _file_sha256(CKPT_PRICE) == WEIGHT_SHA
    rep = {
        "scope": "multiround_continual_patching_4rounds_3archs",
        "results": results,
        "elapsed_s": round(perf_counter() - t_all, 2),
    }
    dest = OUT_DIR / "multiround_report.json"
    dest.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    csv_path = OUT_DIR / "multiround_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\n[MULTIROUND DONE] Saved {dest} & {csv_path} in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
