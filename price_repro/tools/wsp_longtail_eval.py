"""Stage 3 (M3) Locked One-Shot Track-A Evaluation: TPC-DS & IMDB holdout_test + LoRA + Pareto + ABBA SQL Timing.

Strictly Track A (pure in-model static weight delta ΔW, 0.0 ms extra inference overhead, <500 KB):
  - ``price``: unmodified official PRICE checkpoint
  - ``old_fixed_wsp``: legacy equal-weight pre-fusion baseline (linear -> output, clamp=3.5)
  - ``wsp_route_unfold``: Stage-1 locked deterministic Route-and-Unfold champion (zero backprop)
  - ``wsp_neuro_symbolic_agent``: Stage-2 live macro-free DeepSeek agent patch (when supplied)
  - ``adamw``: matched-layer full-rank AdamW (linear + output + final_linear2 + unlabeled Golden self-distillation)
  - ``lora``: matched-layer matched-rank LoRA (rank=16 on linear, rank=1 on output & final_linear2 + Golden distill)
  - ``pareto_lam_*``: λ Pareto frontier sweep (0.25x, 0.5x, 2x, 4x) around locked Route-and-Unfold
  - Warmed alternating ABBA ``EXPLAIN (ANALYZE, FORMAT JSON)`` real SQL execution latency on plan-changed queries.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from cardest_doctor.framework.pilot_client import PilotClient
from price.data import collate
from price.stats import DatabaseStats
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_same_db_export as exp_mod
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import (
    RouteAndUnfoldConfig,
    default_price_route_and_unfold_config,
    default_price_stages,
    fit_pre_fusion_sequential,
    fit_route_and_unfold,
    load_lowrank_patch,
    save_lowrank_patch,
)
from wsp_card.runs.gate3_judge import _ReplayCache

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"
TPCDS_PG_CTL = RUNTIME / "pg13-sports-v7/pg13-replay/bin/pg_ctl"
TPCDS_DATA = RUNTIME / "same-db-tpcds-v7-r1/data"
IMDB_PG_CTL = RUNTIME / "day2/imdb-replay-r2/pg13-replay/bin/pg_ctl"
IMDB_DATA = RUNTIME / "day2/imdb-replay-r2/data"


def _pg_cmd(pg_ctl: Path, data: Path, *args: str):
    return subprocess.run([str(pg_ctl), "-D", str(data), *args], capture_output=True, text=True)


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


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


def fit_lora_baseline(
    ckpt_path: Path,
    sup_rows,
    gd_all_ex,
    device: torch.device,
    *,
    layers: tuple[str, ...] = ("linear", "output", "final_linear2"),
    ranks: dict[str, int] | None = None,
    alpha_scale: float = 1.0,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    steps: int = 120,
    batch_size: int = 128,
    golden_distill_weight: float = 2.0,
    seed: int = 20261206,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Matched-layer, matched-rank LoRA baseline trained with backpropagation + unlabeled Golden distillation."""
    t0 = perf_counter()
    adapter = PRICEAdapter.from_checkpoint(ckpt_path, device=device, include_pre_fusion_targets=True)
    model = adapter.model
    bins = model.config.bins
    if ranks is None:
        ranks = {"linear": 16, "output": 1, "final_linear2": 1}

    model.eval()
    with torch.no_grad():
        gd_teacher = []
        for s in range(0, len(gd_all_ex), 256):
            inp = tuple(t.to(device) for t in collate(gd_all_ex[s : s + 256], bins))
            gd_teacher.append(model(*inp).detach())
        gd_teacher_all = torch.cat(gd_teacher, 0)

    for p in model.parameters():
        p.requires_grad_(False)

    # Install differentiable forward-hook LoRA adapters (W_eff = W_0 + (alpha/r) B @ A)
    torch.manual_seed(seed)
    lora_params: list[torch.nn.Parameter] = []
    lora_factors: dict[str, tuple[nn.Parameter, nn.Parameter, float]] = {}
    hooks = []
    for lname in layers:
        mod = model.get_submodule(lname)
        d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        r = max(1, min(int(ranks.get(lname, 16)), d_out, d_in))
        a_mat = nn.Parameter(torch.randn(r, d_in, device=device, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
        b_mat = nn.Parameter(torch.zeros(d_out, r, device=device, dtype=torch.float32))
        scale = float(alpha_scale)
        lora_factors[lname] = (b_mat, a_mat, scale)
        lora_params.extend([a_mat, b_mat])

        def _make_hook(b=b_mat, a=a_mat, sc=scale):
            def _hook(_mod, inputs, output):
                x = inputs[0]
                delta_out = (x @ a.T) @ b.T * sc
                return output + delta_out
            return _hook

        hooks.append(mod.register_forward_hook(_make_hook()))

    sup_ex = [r.example for r in sup_rows]
    sup_y = torch.tensor([1.0 + math.log1p(r.truth) for r in sup_rows], dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=weight_decay)

    try:
        model.eval()
        with torch.enable_grad():
            for _ in range(steps):
                s_idx = rng.choice(len(sup_ex), size=min(batch_size, len(sup_ex)), replace=False)
                g_idx = rng.choice(len(gd_all_ex), size=min(batch_size, len(gd_all_ex)), replace=False)
                opt.zero_grad(set_to_none=True)
                s_inp = tuple(t.to(device) for t in collate([sup_ex[int(i)] for i in s_idx], bins))
                s_pred = model(*s_inp)
                loss_sup = nn.functional.smooth_l1_loss(s_pred, sup_y[torch.as_tensor(s_idx, device=device)], beta=0.5)
                g_inp = tuple(t.to(device) for t in collate([gd_all_ex[int(i)] for i in g_idx], bins))
                g_pred = model(*g_inp)
                loss_gd = nn.functional.mse_loss(g_pred, gd_teacher_all[torch.as_tensor(g_idx, device=device)])
                loss = loss_sup + golden_distill_weight * loss_gd
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 5.0)
                opt.step()
    finally:
        for h in hooks:
            h.remove()

    deltas = {}
    for lname, (b_mat, a_mat, scale) in lora_factors.items():
        deltas[lname] = ((b_mat.detach() @ a_mat.detach()) * scale).cpu().double()
    meta = {
        "layers": list(layers),
        "ranks": {l: int(lora_factors[l][1].shape[0]) for l in layers},
        "lr": lr,
        "weight_decay": weight_decay,
        "steps": steps,
        "golden_distill_weight": golden_distill_weight,
        "elapsed_s": round(perf_counter() - t0, 2),
        "uses_backprop": True,
    }
    return deltas, meta


@torch.no_grad()
def run_tpcds_locked_eval(
    workload_dir: Path,
    out_dir: Path,
    *,
    agent_patch: Path | None = None,
    include_pareto: bool = True,
    tpcds_golden_weight: int = 2,
    imdb_golden_mult: int = 4,
    golden_extra_weights: float = 3.0,
) -> dict:
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    ckpt_sha = _file_sha256(CKPT)
    assert ckpt_sha == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = workload_dir.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(wl_receipt["stats_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    sup_stmts, _, sup_map = hh.load_role_db(wl_dir / "support/evidence.sqlite", stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", stats)
    gd_stmts, gd_roots, gd_map = hh.load_role_db(wl_dir / "golden/evidence.sqlite", stats)
    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_w_old = [1] * len(gd_tpcds_multi) + [int(4 * w) for w in imdb_weights]
    gd_w_bal = [int(tpcds_golden_weight)] * len(gd_tpcds_multi) + [int(imdb_golden_mult * w) for w in imdb_weights]

    # Seal all Track-A arms BEFORE opening holdout_test!
    arm_deltas: dict[str, tuple[dict[str, torch.Tensor] | None, int, dict]] = {"price": (None, 0, {"track": "baseline"})}

    # 1. Old fixed_wsp (legacy equal-weight linear -> output)
    t_old = perf_counter()
    d_old, m_old = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_w_old, default_price_stages(), batch_size=128)
    r_old = save_lowrank_patch(out_dir / "old_fixed_wsp.pt", d_old)
    arm_deltas["old_fixed_wsp"] = (d_old, int(r_old["bytes"]), {
        "track": "Track A (legacy)", "fit_s": round(perf_counter() - t_old, 2),
        "uses_backprop": False, "sha256": r_old["sha256"], "stages": m_old,
    })

    # 2. Locked Stage-1 Route-and-Unfold Champion
    ru_cfg = default_price_route_and_unfold_config()
    t_ru = perf_counter()
    d_ru, m_ru = fit_route_and_unfold(
        adapter, sup_rows, gd_all_ex, gd_w_bal, ru_cfg,
        batch_size=128, golden_extra_weights=golden_extra_weights,
    )
    r_ru = save_lowrank_patch(out_dir / "wsp_route_unfold.pt", d_ru)
    arm_deltas["wsp_route_unfold"] = (d_ru, int(r_ru["bytes"]), {
        "track": "Track A (Route-and-Unfold)", "fit_s": round(perf_counter() - t_ru, 2),
        "uses_backprop": False, "sha256": r_ru["sha256"], **m_ru,
    })

    # 3. Stage-2 Live Neuro-Symbolic Agent Patch (if supplied)
    if agent_patch is not None and agent_patch.exists():
        d_ag = load_lowrank_patch(agent_patch)
        arm_deltas["wsp_neuro_sym_agent"] = (d_ag, agent_patch.stat().st_size, {
            "track": "Track A (Neuro-Symbolic WSP Agent)",
            "uses_backprop": False,
            "patch_path": str(agent_patch),
            "sha256": _file_sha256(agent_patch),
        })

    # 4. Matched 3-layer AdamW baseline (linear + output + final_linear2 + Golden self-distillation)
    d_adam, m_adam = f5.fit_adamw_baseline(
        CKPT, sup_rows, gd_all_ex, device,
        layers=("linear", "output", "final_linear2"), steps=120, lr=3e-4, golden_distill_weight=2.0,
    )
    r_adam = save_lowrank_patch(out_dir / "adamw_3layer.pt", d_adam, max_rank=64)
    arm_deltas["adamw_3layer"] = (d_adam, int(r_adam["bytes"]), {"track": "Gradient baseline (AdamW)", **m_adam, "sha256": r_adam["sha256"]})

    # 5. Matched 3-layer rank-16 LoRA baseline (exact same rank & layer budget as WSP Route-and-Unfold!)
    d_lora, m_lora = fit_lora_baseline(
        CKPT, sup_rows, gd_all_ex, device,
        layers=("linear", "output", "final_linear2"), ranks={"linear": 16, "output": 1, "final_linear2": 1},
        steps=120, lr=1e-3, golden_distill_weight=2.0,
    )
    r_lora = save_lowrank_patch(out_dir / "lora_3layer.pt", d_lora, max_rank=16)
    arm_deltas["lora_3layer"] = (d_lora, int(r_lora["bytes"]), {"track": "Gradient baseline (LoRA)", **m_lora, "sha256": r_lora["sha256"]})

    # 6. λ Pareto sweep around locked Route-and-Unfold
    if include_pareto:
        for mult_tag, mult in (("0.25x", 0.25), ("0.5x", 0.5), ("2x", 2.0), ("4x", 4.0)):
            p_cfg = replace(ru_cfg, lam_pre=ru_cfg.lam_pre * mult, lam_unfold=ru_cfg.lam_unfold * mult)
            d_p, m_p = fit_route_and_unfold(
                adapter, sup_rows, gd_all_ex, gd_w_bal, p_cfg,
                batch_size=128, golden_extra_weights=golden_extra_weights,
            )
            r_p = save_lowrank_patch(out_dir / f"pareto_lam_{mult_tag}.pt", d_p)
            arm_deltas[f"pareto_lam_{mult_tag}"] = (d_p, int(r_p["bytes"]), {
                "track": "Track A (Pareto sweep)", "lam_mult": mult, "uses_backprop": False, "sha256": r_p["sha256"],
            })

    lock_manifest = {
        "schema": 1,
        "scope": "stage3_m3_tpcds_locked_one_shot_holdout",
        "holdout_sqlite_sha256": wl_receipt["roles"]["holdout_test"]["sqlite_sha256"],
        "checkpoint_sha256": ckpt_sha,
        "arms": {k: {"bytes": v[1], "sha256": v[2].get("sha256")} for k, v in arm_deltas.items()},
    }
    (out_dir / "locked_arms.json").write_text(json.dumps(lock_manifest, indent=2))
    print(f"[Locked] {len(arm_deltas)} arms sealed to {out_dir / 'locked_arms.json'}", flush=True)

    results = {}
    timing_reports = {}
    started_t = started_i = False
    try:
        rt = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-l", str(out_dir / "pg_tpcds.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started_t = True
        imdb_opts = (
            f"-k {IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-l", str(out_dir / "pg_imdb.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started_i = True

        plan = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan) as client:
            cache = _ReplayCache(pg_digest(client.deployment))
            for idx, (arm, (deltas, pbytes, meta)) in enumerate(arm_deltas.items()):
                ta = perf_counter()
                predict = None
                if deltas is not None:
                    for lname, delta in deltas.items():
                        adapter.apply_delta(lname, delta)
                    predict = adapter.predict_cardinalities
                try:
                    ho_m, _, ho_rows, ho_items = f5.eval_holdout_with_rows(
                        client, ho_stmts, ho_roots, ho_map, "holdout_test",
                        predict, len(ho_roots), cache, record_cache=(idx == 0),
                    )
                    gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(
                        client, gd_stmts, gd_roots, gd_map, "golden",
                        predict, len(gd_roots), cache, record_cache=(idx == 0),
                    )
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                finally:
                    adapter.rollback()

                gold = gd_m["root"]
                g700_reg = int(gold["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                vr, vs = ho_m["root"], ho_m["subquery"]
                results[arm] = {
                    "patch_bytes": pbytes,
                    "meta": meta,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_tpcds": gold,
                    "golden_imdb": imdb_m,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gold["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                    "elapsed_s": round(perf_counter() - ta, 2),
                }
                pe = (vr.get("p_error") or {}).get("candidate") or {"p50": float("nan"), "p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                imp_v = vr.get("plan_improvements_5pct")
                reg_v = vr.get("plan_regressions")
                cost_v = vr.get("total_cost_change_pct")
                print(
                    f"[TPCDS-HO] {arm:20s} ({pbytes/1024:5.1f}KB) | "
                    f"sqQ99={vs['q_error']['candidate']['p99']:6.1f} rtQ99={vr['q_error']['candidate']['p99']:5.1f} | "
                    f"PE50={pe['p50']:.3f} PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={0 if imp_v is None else int(imp_v):3d} Reg={-1 if reg_v is None else int(reg_v):2d} Cost={0.0 if cost_v is None else float(cost_v):+6.2f}% | "
                    f"gd700={g700_reg:2d}/700 r50={g700_r50:.4f}",
                    flush=True,
                )
                if arm in ("wsp_route_unfold", "wsp_neuro_sym_agent", "old_fixed_wsp", "adamw_3layer", "lora_3layer"):
                    print(f"[WallClock] Running warmed ABBA EXPLAIN ANALYZE timing for {arm} vs PRICE...", flush=True)
                    t_rep = f5.run_paired_wallclock_timing(client, ho_items["root"], ho_rows["root"])
                    timing_reports[arm] = t_rep
                    print(f"[WallClock] {arm}: {json.dumps(t_rep)}", flush=True)
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3

    ckpt_sha_after = _file_sha256(CKPT)
    assert ckpt_sha_after == WEIGHT_SHA
    report = {
        "schema": 1,
        "scope": "stage3_m3_tpcds_holdout_track_a_final",
        "workload_dir": str(wl_dir),
        "checkpoint_sha256_before": ckpt_sha,
        "checkpoint_sha256_after": ckpt_sha_after,
        "arms": results,
        "paired_wallclock_timing": timing_reports,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "longtail_tpcds_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_dir / 'longtail_tpcds_report.json'} in {report['elapsed_s']}s", flush=True)
    return report


@torch.no_grad()
def run_imdb_locked_eval(
    imdb_workload_dir: Path,
    out_dir: Path,
    *,
    tpcds_golden_dir: Path = RUNTIME / "same-db-xtable-r1",
) -> dict:
    """Locked one-shot Track-A evaluation on the second real skewed database: IMDB (day2/imdb-replay-r2)."""
    t0 = perf_counter()
    assert _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode == 3, "TPC-DS PG already running"
    assert _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    ckpt_sha = _file_sha256(CKPT)
    assert ckpt_sha == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_dir = imdb_workload_dir.resolve()
    wl_receipt = json.loads((wl_dir / "export_receipt.json").read_text())
    imdb_stats = DatabaseStats.load(wl_receipt["stats_path"])
    tpcds_receipt = json.loads((tpcds_golden_dir / "export_receipt.json").read_text())
    tpcds_stats = DatabaseStats.load(tpcds_receipt["stats_path"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    sup_stmts, _, sup_map = hh.load_role_db(wl_dir / "support/evidence.sqlite", imdb_stats)
    sup_rows = hh.build_support_rows(sup_stmts, sup_map, imdb_stats)
    ho_stmts, ho_roots, ho_map = hh.load_role_db(wl_dir / "holdout_test/evidence.sqlite", imdb_stats)

    # 700 Golden protection pool: 200 signed IMDB normal Golden + 500 TPC-DS normal Golden!
    gd_stmts, gd_roots, gd_map = hh.load_role_db(tpcds_golden_dir / "golden/evidence.sqlite", tpcds_stats)
    gd_tpcds_multi = [gd_map[k] for k in sorted(gd_map)]
    imdb_multi, imdb_weights, imdb_evaluate = exp_mod.imdb_development_golden(
        RUNTIME / "day1", CKPT, RUNTIME / "day2/imdb-replay-r2"
    )
    gd_all_ex = gd_tpcds_multi + list(imdb_multi)
    gd_w_bal = [2] * len(gd_tpcds_multi) + [int(6 * w) for w in imdb_weights]

    arm_deltas: dict[str, tuple[dict[str, torch.Tensor] | None, int, dict]] = {"price": (None, 0, {"track": "baseline"})}

    # 1. Pre-fusion WSP (linear -> output)
    t1 = perf_counter()
    d_pre, m_pre = fit_pre_fusion_sequential(adapter, sup_rows, gd_all_ex, gd_w_bal, default_price_stages(), batch_size=128)
    r_pre = save_lowrank_patch(out_dir / "imdb_wsp_prefusion.pt", d_pre)
    arm_deltas["wsp_prefusion"] = (d_pre, int(r_pre["bytes"]), {
        "track": "Track A (Pre-Fusion WSP)", "fit_s": round(perf_counter() - t1, 2),
        "uses_backprop": False, "sha256": r_pre["sha256"], "stages": m_pre,
    })

    # 2. Route-and-Unfold WSP (same default architecture, zero per-DB tuning!)
    t2 = perf_counter()
    ru_cfg = default_price_route_and_unfold_config()
    d_ru, m_ru = fit_route_and_unfold(
        adapter, sup_rows, gd_all_ex, gd_w_bal, ru_cfg, batch_size=128, golden_extra_weights=3.0
    )
    r_ru = save_lowrank_patch(out_dir / "imdb_wsp_route_unfold.pt", d_ru)
    arm_deltas["wsp_route_unfold"] = (d_ru, int(r_ru["bytes"]), {
        "track": "Track A (Route-and-Unfold)", "fit_s": round(perf_counter() - t2, 2),
        "uses_backprop": False, "sha256": r_ru["sha256"], **m_ru,
    })

    # 3. Matched 3-layer AdamW
    d_adam, m_adam = f5.fit_adamw_baseline(
        CKPT, sup_rows, gd_all_ex, device,
        layers=("linear", "output", "final_linear2"), steps=120, lr=3e-4, golden_distill_weight=2.0,
    )
    r_adam = save_lowrank_patch(out_dir / "imdb_adamw_3layer.pt", d_adam, max_rank=64)
    arm_deltas["adamw_3layer"] = (d_adam, int(r_adam["bytes"]), {"track": "Gradient baseline (AdamW)", **m_adam, "sha256": r_adam["sha256"]})

    # 4. Matched 3-layer rank-16 LoRA
    d_lora, m_lora = fit_lora_baseline(
        CKPT, sup_rows, gd_all_ex, device,
        layers=("linear", "output", "final_linear2"), ranks={"linear": 16, "output": 1, "final_linear2": 1},
        steps=120, lr=1e-3, golden_distill_weight=2.0,
    )
    r_lora = save_lowrank_patch(out_dir / "imdb_lora_3layer.pt", d_lora, max_rank=16)
    arm_deltas["lora_3layer"] = (d_lora, int(r_lora["bytes"]), {"track": "Gradient baseline (LoRA)", **m_lora, "sha256": r_lora["sha256"]})

    results = {}
    timing_reports = {}
    started_t = started_i = False
    try:
        rt = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-l", str(out_dir / "pg_tpcds.log"), "-w", "start")
        assert rt.returncode == 0, f"TPC-DS start failed: {rt.stderr}"
        started_t = True
        imdb_opts = (
            f"-k {IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-l", str(out_dir / "pg_imdb.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started_i = True

        plan_t = {"runtime": str(RUNTIME / "same-db-tpcds-v7-r1")}
        with exp_mod._tpcds(plan_t) as tpcds_client, closing(_open_imdb_client()) as imdb_client:
            cache_i = _ReplayCache(pg_digest(imdb_client.deployment))
            cache_t = _ReplayCache(pg_digest(tpcds_client.deployment))
            for idx, (arm, (deltas, pbytes, meta)) in enumerate(arm_deltas.items()):
                ta = perf_counter()
                predict = None
                if deltas is not None:
                    for lname, delta in deltas.items():
                        adapter.apply_delta(lname, delta)
                    predict = adapter.predict_cardinalities
                try:
                    ho_m, _, ho_rows, ho_items = f5.eval_holdout_with_rows(
                        imdb_client, ho_stmts, ho_roots, ho_map, "holdout_test",
                        predict, len(ho_roots), cache_i, record_cache=(idx == 0),
                    )
                    gd_m, gd_q, _, _ = f5.eval_holdout_with_rows(
                        tpcds_client, gd_stmts, gd_roots, gd_map, "golden",
                        predict, len(gd_roots), cache_t, record_cache=(idx == 0),
                    )
                    imdb_m = imdb_evaluate(predict, pool_root_q_errors=gd_q)
                finally:
                    adapter.rollback()

                gold = gd_m["root"]
                g700_reg = int(gold["plan_regressions"]) + int(imdb_m["plan_regressions"])
                g700_r50 = float(imdb_m["pooled_700_q_error_p50_ratio"])
                vr, vs = ho_m["root"], ho_m["subquery"]
                results[arm] = {
                    "patch_bytes": pbytes,
                    "meta": meta,
                    "holdout_root": vr,
                    "holdout_subquery": vs,
                    "golden_tpcds": gold,
                    "golden_imdb": imdb_m,
                    "golden_700": {
                        "plan_regressions": g700_reg,
                        "tpcds_regressions": int(gold["plan_regressions"]),
                        "imdb_regressions": int(imdb_m["plan_regressions"]),
                        "q_error_p50_ratio": g700_r50,
                    },
                    "elapsed_s": round(perf_counter() - ta, 2),
                }
                pe = (vr.get("p_error") or {}).get("candidate") or {"p50": float("nan"), "p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
                imp_v = vr.get("plan_improvements_5pct")
                reg_v = vr.get("plan_regressions")
                cost_v = vr.get("total_cost_change_pct")
                print(
                    f"[IMDB-HO]  {arm:20s} ({pbytes/1024:5.1f}KB) | "
                    f"sqQ99={vs['q_error']['candidate']['p99']:7.1f} rtQ99={vr['q_error']['candidate']['p99']:7.1f} | "
                    f"PE50={pe['p50']:.3f} PE90={pe['p90']:.3f} PE95={pe['p95']:.3f} PE99={pe['p99']:.3f} | "
                    f"Imp={0 if imp_v is None else int(imp_v):3d} Reg={-1 if reg_v is None else int(reg_v):2d} Cost={0.0 if cost_v is None else float(cost_v):+6.2f}% | "
                    f"gd700={g700_reg:2d}/700 r50={g700_r50:.4f}",
                    flush=True,
                )
                if arm in ("wsp_prefusion", "wsp_route_unfold", "adamw_3layer", "lora_3layer"):
                    print(f"[WallClock-IMDB] Running warmed ABBA EXPLAIN ANALYZE timing for {arm} vs PRICE...", flush=True)
                    t_rep = f5.run_paired_wallclock_timing(imdb_client, ho_items["root"], ho_rows["root"])
                    timing_reports[arm] = t_rep
                    print(f"[WallClock-IMDB] {arm}: {json.dumps(t_rep)}", flush=True)
    finally:
        if started_i:
            _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "-m", "fast", "-w", "stop")
        if started_t:
            _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "-m", "fast", "-w", "stop")
        st_t = _pg_cmd(TPCDS_PG_CTL, TPCDS_DATA, "status").returncode
        st_i = _pg_cmd(IMDB_PG_CTL, IMDB_DATA, "status").returncode
        print(f"[Shutdown] tpcds={st_t} imdb={st_i}", flush=True)
        assert st_t == 3 and st_i == 3

    ckpt_sha_after = _file_sha256(CKPT)
    assert ckpt_sha_after == WEIGHT_SHA
    report = {
        "schema": 1,
        "scope": "stage3_m3_imdb_holdout_track_a_final",
        "workload_dir": str(wl_dir),
        "checkpoint_sha256_before": ckpt_sha,
        "checkpoint_sha256_after": ckpt_sha_after,
        "arms": results,
        "paired_wallclock_timing": timing_reports,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "longtail_imdb_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {out_dir / 'longtail_imdb_report.json'} in {report['elapsed_s']}s", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", choices=("tpcds", "imdb"), required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--agent-patch", type=Path, default=None)
    p.add_argument("--no-pareto", action="store_true")
    p.add_argument("--tpcds-golden-weight", type=int, default=2)
    p.add_argument("--imdb-golden-mult", type=int, default=4)
    p.add_argument("--golden-extra-weights", type=float, default=3.0)
    args = p.parse_args()
    if args.db == "tpcds":
        run_tpcds_locked_eval(
            args.workload,
            args.out,
            agent_patch=args.agent_patch,
            include_pareto=not args.no_pareto,
            tpcds_golden_weight=args.tpcds_golden_weight,
            imdb_golden_mult=args.imdb_golden_mult,
            golden_extra_weights=args.golden_extra_weights,
        )
    else:
        run_imdb_locked_eval(args.workload, args.out)


if __name__ == "__main__":
    main()
