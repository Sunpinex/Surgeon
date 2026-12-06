"""Step 4: Re-run warmed alternating ABBA EXPLAIN (ANALYZE, FORMAT JSON) timing on the already-locked
IMDB holdout patches from ``stage3-m3-imdb-holdout-r1`` with ``timeout_ms=30000`` (30s) to recover
the slow multi-billion-row IMDB queries skipped under the earlier 10s cap.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "price_repro"))

from price.stats import DatabaseStats
from tools import wsp_final_five_arm_eval as f5
from tools import wsp_high_headroom_step2_eval as hh
from tools import wsp_longtail_eval as lt
from wsp_card.adapters import PRICEAdapter
from wsp_card.core.pg_judge import digest as pg_digest
from wsp_card.core.pre_fusion_surgery import load_lowrank_patch
from wsp_card.runs.gate3_judge import _ReplayCache

RUNTIME = PROJECT / ".runtime/wsp-card"
CKPT = PROJECT / "price_repro/artifacts/official/results/model_params.pth"
WEIGHT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"


def run_imdb_abba_30s(
    workload_dir: Path,
    run_dir: Path,
    *,
    timeout_ms: int = 30_000,
) -> dict:
    t0 = perf_counter()
    assert lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "status").returncode == 3, "IMDB PG already running"
    assert sha256(CKPT.read_bytes()).hexdigest() == WEIGHT_SHA, "official PRICE checkpoint SHA mismatch"

    prior_report = json.loads((run_dir / "longtail_imdb_report.json").read_text())
    reg = json.loads((workload_dir / "export_receipt.json").read_text())
    stats = DatabaseStats.load(reg["stats_path"])
    ho_stmts, ho_roots, ho_map = hh.load_role_db(workload_dir / "holdout_test/evidence.sqlite", stats)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = PRICEAdapter.from_checkpoint(CKPT, device=device, include_pre_fusion_targets=True)

    arm_files = [
        ("wsp_route_unfold", run_dir / "imdb_wsp_route_unfold.pt"),
        ("wsp_prefusion", run_dir / "imdb_wsp_prefusion.pt"),
        ("adamw_3layer", run_dir / "imdb_adamw_3layer.pt"),
        ("lora_3layer", run_dir / "imdb_lora_3layer.pt"),
    ]
    loaded_arms = {}
    for arm, ppath in arm_files:
        actual_sha = sha256(ppath.read_bytes()).hexdigest()
        expected_sha = prior_report["arms"][arm]["meta"]["sha256"]
        assert actual_sha == expected_sha, f"Locked patch SHA mismatch for {arm}: {actual_sha} != {expected_sha}"
        loaded_arms[arm] = (load_lowrank_patch(ppath), actual_sha, int(ppath.stat().st_size))
        print(f"[Verified Sealed Patch] {arm:18s} sha256={actual_sha[:16]} bytes={ppath.stat().st_size}", flush=True)

    timing = {}
    started_i = False
    try:
        imdb_opts = (
            f"-k {lt.IMDB_DATA.parent / 'socket'} -p 55448 "
            "-c listen_addresses= -c default_transaction_read_only=on -c autovacuum=off"
        )
        ri = lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-l", str(run_dir / "pg_imdb_abba30s.log"), "-o", imdb_opts, "-w", "start")
        assert ri.returncode == 0, f"IMDB start failed: {ri.stderr}"
        started_i = True

        with closing(lt._open_imdb_client()) as imdb_client:
            cache_i = _ReplayCache(pg_digest(imdb_client.deployment))
            # Populate baseline cache once
            f5.eval_holdout_with_rows(
                imdb_client, ho_stmts, ho_roots, ho_map, "holdout_test",
                None, len(ho_roots), cache_i, record_cache=True,
            )
            for arm, (deltas, actual_sha, pbytes) in loaded_arms.items():
                ta = perf_counter()
                for lname, delta in deltas.items():
                    adapter.apply_delta(lname, delta)
                try:
                    _, _, ho_rows, ho_items = f5.eval_holdout_with_rows(
                        imdb_client, ho_stmts, ho_roots, ho_map, "holdout_test",
                        adapter.predict_cardinalities, len(ho_roots), cache_i, record_cache=False,
                    )
                finally:
                    adapter.rollback()
                print(f"[ABBA-{timeout_ms}ms] Timing {arm} (verified_rows={len(ho_rows['root'])})...", flush=True)
                t_rep = f5.run_paired_wallclock_timing(
                    imdb_client, ho_items["root"], ho_rows["root"], timeout_ms=timeout_ms
                )
                t_rep["timeout_ms"] = int(timeout_ms)
                t_rep["patch_sha256"] = actual_sha
                t_rep["patch_bytes"] = pbytes
                t_rep["elapsed_s"] = round(perf_counter() - ta, 2)
                timing[arm] = t_rep
                print(f"[ABBA-{timeout_ms}ms] {arm:18s}: {json.dumps(t_rep)}", flush=True)
    finally:
        if started_i:
            lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "-m", "fast", "-w", "stop")
        st_i = lt._pg_cmd(lt.IMDB_PG_CTL, lt.IMDB_DATA, "status").returncode
        print(f"[Shutdown] imdb={st_i}", flush=True)
        assert st_i == 3

    out = {
        "schema": 1,
        "scope": "stage3_imdb_holdout_abba_wallclock_30s",
        "workload_dir": str(workload_dir),
        "run_dir": str(run_dir),
        "checkpoint_sha256": sha256(CKPT.read_bytes()).hexdigest(),
        "timeout_ms": int(timeout_ms),
        "prior_10s_timing": prior_report.get("paired_wallclock_timing", {}),
        "timing_30s": timing,
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    dest = run_dir / "abba_30s_report.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[DONE] Saved {dest} in {out['elapsed_s']}s", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workload", type=Path, default=RUNTIME / "imdb-longtail-r1")
    p.add_argument("--run-dir", type=Path, default=RUNTIME / "stage3-m3-imdb-holdout-r1")
    p.add_argument("--timeout-ms", type=int, default=30_000)
    args = p.parse_args()
    run_imdb_abba_30s(args.workload, args.run_dir, timeout_ms=args.timeout_ms)


if __name__ == "__main__":
    main()
