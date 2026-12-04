"""Run a development experiment. Final workload access belongs to the release command."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from price.data import true_cards
from price.engine import save_checkpoint


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    max_steps: int = 30
    candidate_seconds: float = 120.0
    adamw_batch_size: int = 32
    adamw_lr: float = 1e-5
    adamw_weight_decay: float = 5e-5
    adamw_epochs: int = 1
    latency_rows: int = 8
    latency_repeats: int = 5

    def __post_init__(self):
        for key in ("max_steps", "adamw_batch_size", "adamw_epochs", "latency_rows", "latency_repeats"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.max_steps > 30 or self.candidate_seconds > 120:
            raise ValueError("session limits are 30 tool steps and 120 seconds per candidate")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("expected a nonnegative seed below 2**63")
        for name in ("candidate_seconds", "adamw_lr", "adamw_weight_decay"):
            v = getattr(self, name)
            if not math.isfinite(v) or (v < 0 if name == "adamw_weight_decay" else v <= 0):
                raise ValueError(f"invalid {name}")


@dataclass
class ExperimentResult:
    report: dict
    comparator: object
    committed: bool


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def freeze_id(adapter):
    """SHA-256 binding for reproducible PG audit evidence and final release.

    Includes the estimator class/config, its complete current backbone state and
    all active patch specifications, including guards that have no parameters.
    """
    h = hashlib.sha256()
    def update(data):
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    model = adapter.model
    update(b"cardest-doctor/estimator-v1")
    update(_bytes([type(adapter).__module__, type(adapter).__qualname__,
                   type(model).__module__, type(model).__qualname__, asdict(model.config)]))
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous()
        update(_bytes([name, str(array.dtype), list(array.shape)]))
        update(memoryview(array.reshape(-1).view(torch.uint8).numpy()))
    update(_bytes(adapter.export_patches()))
    return h.hexdigest()


def _write_json(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _clone_original(adapter):
    if adapter.export_patches():
        raise ValueError("experiment requires an unpatched starting checkpoint")
    return type(adapter)(deepcopy(adapter.model), device=adapter.device, batch_size=adapter.batch_size)


def _sync(adapter):
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)


def _latency(original, candidate, rows, repeats):
    """Paired, alternating warm batches. Report wall clock per query, including encoding."""
    for a in (original, candidate):
        a.predict(rows)
        _sync(a)
    base_ms, candidate_ms = [], []
    for i in range(repeats):
        ordered = ((original, base_ms), (candidate, candidate_ms))
        for a, values in ordered if i % 2 == 0 else reversed(ordered):
            _sync(a)
            start = time.perf_counter_ns()
            a.predict(rows)
            _sync(a)
            values.append((time.perf_counter_ns() - start) / (1e6 * len(rows)))
    return {"baseline_ms_per_query": statistics.median(base_ms),
            "candidate_ms_per_query": statistics.median(candidate_ms),
            "latency_delta_ms": statistics.median(b - a for a, b in zip(base_ms, candidate_ms)),
            "batch_rows": len(rows), "repeats": repeats, "method": "alternating_warm_batch_median"}


def _support_metrics(adapter, rows):
    estimated = np.asarray(adapter.predict(rows), dtype=np.float64)
    target = np.log1p(np.asarray(true_cards(rows), dtype=np.float64))
    residual = estimated - target
    with np.errstate(over="raise", invalid="raise"):
        q = np.exp(np.abs(residual))
    return {"n": len(rows), **{f"p{p}": float(np.percentile(q, p)) for p in (50, 90, 95, 99)},
            "max": float(q.max()), "mse_log1p": float(np.mean(residual ** 2)),
            "over_10x": int((residual > np.log(10)).sum()), "under_10x": int((residual < -np.log(10)).sum())}


def _adamw(original, rows, config, output):
    """Train a separate full model with AdamW and *only* support labels."""
    model_adapter = _clone_original(original)
    net = model_adapter.model
    for param in net.parameters():
        param.requires_grad_(True)
    device = model_adapter.device
    generator = torch.Generator().manual_seed(config.seed)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    epoch_losses = []
    _sync(model_adapter)
    start = time.perf_counter()
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(config.seed)
        optimizer = torch.optim.AdamW(net.parameters(), lr=config.adamw_lr, weight_decay=config.adamw_weight_decay)
        net.train()
        for epoch in range(config.adamw_epochs):
            indices = torch.randperm(len(rows), generator=generator).tolist()
            weighted_sum = 0.
            for offset in range(0, len(indices), config.adamw_batch_size):
                batch = [rows[i] for i in indices[offset:offset + config.adamw_batch_size]]
                z = model_adapter.forward_tensor(batch).reshape(-1)
                y = z.new_tensor(true_cards(batch)).log1p()
                loss = F.mse_loss(z, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite AdamW support loss at epoch {epoch + 1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                weighted_sum += loss.detach().item() * len(batch)
            epoch_losses.append(weighted_sum / len(rows))
    net.eval()
    _sync(model_adapter)
    seconds = time.perf_counter() - start
    save_checkpoint(net, output)
    return model_adapter, {
        "level": "AdamW", "repair_seconds": seconds, "extra_bytes": output.stat().st_size,
        "parameters_trainable": sum(param.numel() for param in net.parameters()),
        "optimizer": "AdamW", "steps": math.ceil(len(rows) / config.adamw_batch_size) * config.adamw_epochs,
        "data": "support", "seen_queries_per_epoch": len(rows), "mse_by_epoch": epoch_losses,
    }


def run_experiment(adapter, support, golden, judge, output_dir, *, config=None, controller="local",
                   workload_profile=None):
    """Run PRICE, full-parameter AdamW, and a transactionally judged agent session.

    All blind inference is delegated to the judge. No interface here accepts a
    final workload, and the comparator never trains on Golden or blind rows.
    """
    from .framework.orchestrator import DoctorSession

    config = config or ExperimentConfig()
    if controller not in {"local", "stdio"}:
        raise ValueError("expected controller local or stdio")
    if not len(support) or not len(golden):
        raise ValueError("nonempty support and Golden examples required")
    support_map = dict(support) if isinstance(support, dict) else {str(i): v for i, v in enumerate(support)}
    golden_map = dict(golden) if isinstance(golden, dict) else {str(i): v for i, v in enumerate(golden)}
    rows = list(support_map.values())
    true_cards(rows)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    products = ("trace.jsonl", "report.json", "adamw.pt", "accepted_patches.json")
    if any((out / name).exists() for name in products):
        raise FileExistsError(f"{out} already contains experiment outputs; choose a new run directory")

    original = _clone_original(adapter)
    base_id = freeze_id(original)
    baseline = judge.evaluate(original, candidate_id=base_id, ledger={"level": "baseline", "repair_seconds": 0.,
                                                                     "latency_delta_ms": 0., "extra_bytes": 0})
    baseline["support"] = _support_metrics(original, rows)
    # Keep the latency workload constant and outside all reserved partitions.
    ids = np.random.default_rng(config.seed).choice(len(rows), min(config.latency_rows, len(rows)), replace=False)
    latency_rows = [rows[i] for i in ids]
    comparator, adamw_budget = _adamw(original, rows, config, out / "adamw.pt")
    adamw_id = freeze_id(comparator)
    adamw_latency = _latency(original, comparator, latency_rows, config.latency_repeats)
    adamw_budget["latency_delta_ms"] = adamw_latency["latency_delta_ms"]
    adamw = judge.evaluate(comparator, candidate_id=adamw_id, ledger=adamw_budget)
    adamw.update(support=_support_metrics(comparator, rows), latency=adamw_latency, training=adamw_budget)
    candidates = []

    def judge_staged(ledger):
        cid = freeze_id(adapter)
        # Preserve a replayable *candidate* while the live transaction can still
        # roll back. An operator can collect plan evidence for this exact model.
        stage = out / "candidates" / cid
        stage.mkdir(parents=True, exist_ok=True)
        _write_json(stage / "patches.json", adapter.export_patches())
        timing = _latency(original, adapter, latency_rows, config.latency_repeats)
        cost = dict(ledger, latency_delta_ms=timing["latency_delta_ms"])
        result = judge.evaluate(adapter, candidate_id=cid, ledger=cost)
        candidates.append({"candidate_id": cid, "result": deepcopy(result),
                           "latency": timing, "support": _support_metrics(adapter, rows)})
        return result

    session = DoctorSession(adapter, support_map, golden_map, judge_staged, log_path=out / "trace.jsonl",
                            max_steps=config.max_steps, candidate_seconds=config.candidate_seconds,
                            workload_profile=workload_profile)
    try:
        if controller == "stdio":
            session.run_stdio(sys.stdin, sys.stdout)
        else:
            session.run_demo()
    finally:
        # This also discards unjudged or uncommitted candidates on EOF/interrupt.
        adapter.rollback()
    selected_id = freeze_id(adapter)
    accepted = session.last_commit is not None
    if accepted:
        verified = any(c["candidate_id"] == selected_id and c["result"]["passed"] is True
                       and c["result"]["audit"]["status"] == "verified" for c in candidates)
        if not verified or selected_id == base_id:
            raise RuntimeError("committed estimator does not match a distinct audited candidate")
        _write_json(out / "accepted_patches.json", adapter.export_patches())
    elif selected_id != base_id:
        raise RuntimeError("rollback did not restore the initial estimator")
    report = {"schema_version": 1, "controller": controller, "config": asdict(config),
              "device": str(adapter.device), "diagnostic_trace": "trace.jsonl",
              "partitions": {"support_n": len(rows), "golden_n": len(golden_map)},
              "baseline_id": base_id, "baseline": baseline, "adamw_id": adamw_id,
              "adamw_checkpoint": "adamw.pt", "adamw": adamw, "candidates": candidates,
              "committed": accepted, "commit_tag": session.last_commit, "selected_id": selected_id,
              "accepted_patches": "accepted_patches.json" if accepted else None, "final_evaluated": False}
    _write_json(out / "report.json", report)
    return ExperimentResult(report, comparator, accepted)
