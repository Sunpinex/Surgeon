"""Budgeted local CardEst-Doctor tool session."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

import numpy as np

from .analysis_script import run_analysis_script
from .store import TensorStore, analyze
from .tool_registry import schemas, validate


PRECISION = (50, 90, 95, 99)


@contextmanager
def _deadline(seconds):
    """Reject late work and interrupt Python work on main-thread POSIX runners."""
    end = time.monotonic() + seconds
    # Avoid replacing a caller's active alarm or installing a handler off the main thread.
    alarm = (hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
             and signal.getitimer(signal.ITIMER_REAL)[0] == 0)
    if alarm:
        previous = signal.getsignal(signal.SIGALRM)
        def expired(_signum, _frame):
            raise TimeoutError("tool deadline exceeded")
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
        if time.monotonic() >= end:
            raise TimeoutError("tool deadline exceeded")
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def _text(value, limit):
    return value[:limit] if isinstance(value, str) else ""


def _wire(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _numeric(value):
    if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(value):
        return int(value) if isinstance(value, (int, np.integer)) else float(value)
    return None


def _support_summary(values):
    """Trusted local adapter can publish named scalar diagnostic summaries; never tensor payloads."""
    if not isinstance(values, Mapping):
        return {}
    out = {}
    for key, value in list(values.items())[:40]:
        if not isinstance(key, str) or len(key) > 110:
            continue
        if isinstance(value, Mapping):
            nested = {}
            for k, v in list(value.items())[:12]:
                if isinstance(k, str) and len(k) <= 110 and _numeric(v) is not None:
                    nested[k] = _numeric(v)
            out[key] = nested
        elif _numeric(value) is not None:
            out[key] = _numeric(value)
    return out


def _gate_evidence(raw):
    # Explicit aggregate-only projection. No query identifiers, exceptions, SQL, plans,
    # unrecognized fields, arbitrary text or vectors from the private judge cross here.
    def select(source, names):
        source = source if isinstance(source, Mapping) else {}
        return {k: _numeric(source[k]) for k in names if k in source and _numeric(source[k]) is not None}

    metrics = ("count", "n", "p50", "p90", "p95", "p99", "max", "mean", "over_count", "under_count",
               "over_p95", "under_p95")
    status = raw.get("status")
    out = {"passed": False, "status": status if status in ("passed", "rejected", "blocked") else "blocked"}
    for part in ("blind", "golden"):
        block = raw.get(part, {})
        out[part] = {k: select(block.get(k), metrics) for k in ("baseline", "candidate")}
        for side in ("baseline", "candidate"):
            source = block.get(side, {})
            for direction in ("over", "under"):
                if isinstance(source.get(direction), Mapping):
                    out[part][side][direction] = select(source[direction], metrics)
            out[part][side].update(select(source, ("equal",)))
        out[part].update(select(block, ("p50_change_rate",)))
    audit = raw.get("audit", {})
    state = audit.get("status")
    out["audit"] = {"status": state if state in ("verified", "unavailable", "blocked", "invalid") else "unavailable"}
    out["audit"].update(select(audit, ("golden_plan_change_rate", "golden_plan_regression_rate",
                                        "golden_count", "blind_count", "server_version_num",
                                        "golden_plan_changes", "golden_plan_regressions")))
    if isinstance(audit.get("blind_p_error"), Mapping):
        out["audit"]["blind_p_error"] = {k: select(audit["blind_p_error"].get(k), metrics)
                                         for k in ("baseline", "candidate")}
    reasons = {"blind objective did not improve by the preregistered margin",
               "golden median q-error increased by more than 2%",
               "golden plan regression rate reached or exceeded 1%",
               "repair cost ledger is missing or invalid", "invalid or unavailable candidate predictions"}
    out["reasons"] = [reason for reason in raw.get("reasons", []) if isinstance(reason, str) and reason in reasons]
    if state != "verified":
        out["reasons"].append("PG 13.1 plan audit was not verified")
    out["passed"] = raw.get("passed") is True and out["status"] == "passed" and state == "verified"
    objective = raw.get("objective") or {}
    out["objective"] = select(objective, ("min_relative_improvement", "observed_relative_improvement"))
    if objective.get("key") in metrics:
        out["objective"]["key"] = objective["key"]
    ledger = raw.get("ledger") or {}
    out["ledger"] = select(ledger, ("repair_seconds", "extra_bytes", "latency_delta_ms"))
    if ledger.get("level") in ("L1", "L2", "L3"):
        out["ledger"]["level"] = ledger["level"]
    return out


def _digest(adapter, rows):
    score = np.asarray(adapter.predict(rows), dtype=np.float64).reshape(-1)
    actual = np.array([r.cardinality for r in rows], dtype=np.float64)
    if score.shape != actual.shape or not np.isfinite(score).all() or not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("invalid diagnostic outputs or labels")
    # Adapters decode raw cardinality predictions with a zero floor for the judge.
    delta = np.maximum(score, 0.) - np.log1p(actual)
    error = np.exp(np.abs(delta))
    if not np.isfinite(error).all():
        raise ValueError("nonfinite diagnostic Q-error")
    digest = {f"p{p}": float(np.percentile(error, p)) for p in PRECISION}
    digest.update(count=len(rows), max=float(error.max()))
    return digest, delta, error


class DoctorSession:
    def __init__(self, adapter, support, golden, judge_candidate, *, log_path,
                 max_steps=30, candidate_seconds=120, repair_builder=None, workload_profile=None):
        if type(max_steps) is not int or not 1 <= max_steps <= 30:
            raise ValueError("max_steps must be between 1 and 30")
        if not math.isfinite(candidate_seconds) or not 0 < candidate_seconds <= 120:
            raise ValueError("candidate_seconds must be in (0,120]")
        self.adapter = adapter
        self.rows = {k: list(v.values() if isinstance(v, Mapping) else v)
                     for k, v in (("support", support), ("golden", golden))}
        if not all(self.rows.values()):
            raise ValueError("support and golden are required")
        self.registry = schemas(adapter.describe_model())
        self.store = TensorStore()
        self.judge_candidate = judge_candidate
        self.repair_builder = repair_builder
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex
        self.steps = 0
        self.max_steps = max_steps
        self.candidate_seconds = candidate_seconds
        self.workload_profile = dict(workload_profile or {})
        self.pending = None
        self.last_commit = None
        self._l1_cache = None
        self._committed_objective = None
        self.stopped = False
        self._dossier = None

    def dossier(self):
        if self._dossier is None:
            profile = self.adapter.describe_model()
            s, signed, err = _digest(self.adapter, self.rows["support"])
            g, _, _ = _digest(self.adapter, self.rows["golden"])
            ids = np.argsort(-err, kind="stable")[:8].tolist()
            over = signed > math.log(10)
            under = signed < -math.log(10)
            bad = over | under
            corr = None
            if bad.sum() > 1 and all(hasattr(row, "pg_estimate") for row in self.rows["support"]):
                pg = np.array([r.pg_estimate for r in self.rows["support"]], dtype=float)
                actual = np.array([r.cardinality for r in self.rows["support"]], dtype=float)
                pg_error = (np.log1p(pg) - np.log1p(actual))[bad]
                if np.isfinite(pg_error).all() and pg_error.std() and signed[bad].std():
                    corr = float(np.corrcoef(signed[bad], pg_error)[0, 1])
            good_ids = np.argsort(err, kind="stable")[:8].tolist()
            describe = getattr(self.adapter, "describe_example", None)
            metadata = []
            over_by_joins, under_by_joins = {}, {}
            for i, row in enumerate(self.rows["support"]):
                fields = describe(row) if describe is not None else {}
                brief = {k: int(fields[k]) for k in ("joins", "filters", "tables") if k in fields}
                metadata.append(brief)
                if "joins" in brief and bad[i]:
                    key = str(brief["joins"])
                    by_joins = over_by_joins if over[i] else under_by_joins
                    by_joins[key] = by_joins.get(key, 0) + 1
            samples = []
            for i in dict.fromkeys([*ids[:3], *good_ids[:2]]):
                row = self.rows["support"][i]
                actual = float(row.cardinality)
                item = {"id": i, "true": actual, "pred": max(0., math.expm1(signed[i] + math.log1p(actual))),
                        "q_error": float(err[i]), **metadata[i]}
                item["tag"] = "over_est" if signed[i] > 0 else "under_est" if signed[i] < 0 else "equal"
                if hasattr(row, "pg_estimate"):
                    item["pg_est"] = float(row.pg_estimate)
                samples.append(item)
            self._dossier = {
                "model_profile": {k: profile[k] for k in ("name", "paradigm", "differentiable", "size_mb", "size_mib", "parameter_count", "probe_types",
                                  "output_space", "key_modules", "diagnostic_layers", "capabilities")
                                  if k in profile},
                "enabled_tools": list(self.registry), "workload_profile": {**self.workload_profile, "support_count": len(err),
                    "golden_count": len(self.rows["golden"]), "ids": "zero-based within each visible split"},
                "failure_digest": {"baseline_metrics": {"support": s, "golden": g},
                    "over_10x": int(over.sum()), "under_10x": int(under.sum()),
                    "pg_error_correlation_on_bad": corr, "support_tail_ids": ids,
                    "support_good_ids": good_ids, "by_join_count_over_10x": over_by_joins,
                    "by_join_count_under_10x": under_by_joins,
                    "support_examples": samples},
                "constraints": {"max_tool_calls": self.max_steps, "candidate_seconds": self.candidate_seconds,
                    "golden_p50_degradation_limit": 0.02, "golden_plan_regression_limit_exclusive": 0.01}}
        return self._dossier

    def _journal(self, action, arguments, hypothesis, expected, evidence, decision):
        event = {"run_id": self.run_id, "step": self.steps,
                 "time": datetime.now(timezone.utc).isoformat(), "hypothesis": _text(hypothesis, 500),
                 "action": {"tool": _text(action, 60), "arguments": arguments, "expected": _text(expected, 500)},
                 "evidence": evidence, "decision": decision}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(_wire(event) + "\n")

    def _rollback(self):
        try:
            self.adapter.rollback()
        except BaseException:
            self._l1_cache = None
            raise
        self.pending = None

    def _select(self, split, ids):
        rows = self.rows[split]
        if len(set(ids)) != len(ids) or max(ids) >= len(rows):
            raise ValueError("invalid or repeated row ID")
        return [rows[i] for i in ids]

    def _candidate(self, args):
        if self.pending is not None:
            raise ValueError("commit or discard the staged candidate first")
        from .repairs import REPAIR_CONFIG, build_candidate
        kind = args["level"]
        config = args["config"].copy()
        if set(config) - set(REPAIR_CONFIG[kind]):
            raise ValueError("unsupported repair configuration")
        if "seconds" in config and not 0 < config["seconds"] <= self.candidate_seconds:
            raise ValueError("repair seconds outside session budget")
        if kind.startswith("L2"):
            config.setdefault("seconds", self.candidate_seconds)
        builder = self.repair_builder or build_candidate
        options = {}
        if self.repair_builder is None and kind in {"L1_ablate", "L1_kv_inject"}:
            from .adapter_base import TorchAdapter
            if isinstance(self.adapter, TorchAdapter):
                if self.adapter.has_staged_patches:
                    self._l1_cache = None
                else:
                    from .repairs.l1_weight_surgery import L1CaptureCache
                    if self._l1_cache is None:
                        self._l1_cache = L1CaptureCache(self.adapter, self.rows["support"], self.rows["golden"])
                    options["l1_cache"] = self._l1_cache
        try:
            start = time.monotonic()
            with _deadline(self.candidate_seconds):
                patch, cost = builder(self.adapter, self.rows["support"], self.rows["golden"],
                                      kind, layer=args.get("layer_name"), config=config, **options)
                self.adapter.apply_patch(patch)
                ledger = {"level": kind[:2], "repair_seconds": time.monotonic() - start,
                          "extra_bytes": cost["spec_bytes"]}
            # Database validation uses its independent PostgreSQL statement timeouts.
            raw = self.judge_candidate(ledger)
            evidence = _gate_evidence(raw)
            key = evidence["objective"].get("key")
            score = evidence["blind"]["candidate"].get(key)
            # The judge compares to the frozen original baseline. Preserve the best
            # *verified* incumbent across multiple successful, stacked patches.
            if evidence["passed"] and self._committed_objective is not None:
                best_key, best = self._committed_objective
                if key != best_key or score is None or score >= best:
                    evidence["passed"] = False
                    evidence["status"] = "rejected"
                    evidence["reasons"].append("candidate did not improve on the best verified commit")
            if evidence["passed"]:
                self.pending = {"tag": f"verified-{self.steps:02}", "kind": kind, "evidence": evidence}
                return evidence, "await_commit"
            self._rollback()
            return evidence, "rollback"
        except BaseException:
            self._rollback()
            raise

    def _dispatch(self, name, a):
        if name == "run_analysis_script":
            if ("code" in a) == ("operation" in a):
                raise ValueError("choose either an analysis script or a named operation")
            if "code" in a:
                return run_analysis_script(self.store, a["code"], a["input_handles"]), "inspect"
            with _deadline(30):
                return analyze(self.store, a["operation"], a["input_handles"]), "inspect"
        if name == "apply_repair_and_judge":
            return self._candidate(a)
        if name == "checkpoint_op":
            if a["action"] == "rollback":
                self._rollback()
                return {"staged": False}, "rollback"
            if self.pending is None:
                raise ValueError("no verified candidate is staged")
            tag = self.pending["tag"]
            self._l1_cache = None
            self.adapter.commit(tag)
            evidence = self.pending["evidence"]
            key = evidence["objective"].get("key")
            if key in evidence["blind"]["candidate"]:
                self._committed_objective = (key, evidence["blind"]["candidate"][key])
            self.last_commit = tag
            self.pending = None
            return {"tag": tag}, "commit"
        rows = self._select(a.get("split", "support"), a["query_ids"])
        if name == "run_counterfactual_probe":
            probe = self.adapter.counterfactual_probe(rows, a["probe_type"], delta=a.get("delta", 0.15))
            return {"probe_type": a["probe_type"], **_support_summary(probe)}, "inspect"
        if name == "run_grad_attribution":
            summary, tensors = self.adapter.grad_attribution(rows)
        else:
            tensors = self.adapter.hook_activations(rows, a["layers"])
            summary = {"count": len(rows)}
        handles = self.store.put(a["save_handle"], tensors)
        return {"handles": dict(list(handles.items())[:20]), "total_handles": len(handles),
                "summary": _support_summary(summary)}, "inspect"

    def call(self, name, arguments, *, hypothesis="", expected=""):
        if self.stopped or self.steps >= self.max_steps:
            return {"status": "stopped", "decision": "stop", "steps_remaining": 0}
        self.steps += 1
        record_args = {}
        try:
            if not isinstance(name, str) or name not in self.registry:
                raise ValueError("tool is not available for this adapter")
            validate(self.registry[name]["function"]["parameters"], arguments)
            arguments = arguments.copy()
            hypothesis = arguments.pop("hypothesis", hypothesis)
            expected = arguments.pop("expected", expected)
            record_args = arguments
            evidence, decision = self._dispatch(name, arguments)
            status = "ok"
        except Exception as exc:
            # Never serialize back-end exception messages (a DB error may quote SQL/labels).
            status = "error"
            evidence = {"error": type(exc).__name__}
            known = {"invalid or repeated row ID", "tool is not available for this adapter",
                     "no verified candidate is staged", "commit or discard the staged candidate first",
                     "invalid tool argument object or unknown argument", "unsupported repair configuration",
                     "missing required argument", "unsupported tool argument choice", "unknown tensor handle",
                     "handle already exists", "invalid operation or number of handles",
                     "choose either an analysis script or a named operation", "analysis script rejected"}
            if isinstance(exc, ValueError) and str(exc) in known:
                evidence["reason"] = str(exc)
            decision = "rollback" if name == "apply_repair_and_judge" and self.pending is None else "revise"
        remaining = self.max_steps - self.steps
        if remaining == 0 and self.pending is not None:
            self._rollback()
            decision = "rollback_budget"
        self._journal(name, record_args, hypothesis, expected, evidence, decision)
        if not remaining:
            self.stopped = True
            self._l1_cache = None
        return {"status": status, "evidence": evidence, "decision": decision, "steps_remaining": remaining}

    def finish(self, reason="controller stopped"):
        if not self.stopped or self.pending is not None:
            if self.pending is not None:
                self._rollback()
            self._journal("stop", {}, "", "", {"reason": _text(reason, 200)}, "stop")
        self.stopped = True
        self._l1_cache = None
        return {"status": "stopped", "steps": self.steps, "last_commit": self.last_commit}

    def run_stdio(self, input_stream=None, output_stream=None):
        src = sys.stdin if input_stream is None else input_stream
        dst = sys.stdout if output_stream is None else output_stream
        def emit(payload):
            print(_wire(payload), file=dst, flush=True)
        reason = "end of input"
        try:
            emit({"dossier": self.dossier(), "tools": list(self.registry.values()), "protocol": "jsonl-v1"})
            while not self.stopped:
                line = src.readline(16385)
                if not line:
                    break
                try:
                    if len(line) > 16384:
                        reason = "request too long"
                        break
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise ValueError("invalid request")
                except (ValueError, RecursionError):
                    emit(self.call("", {}, hypothesis="invalid tool request"))
                    continue
                if "stop" in request:
                    reason = _text(request["stop"], 200)
                    break
                emit(self.call(request.get("tool"), request.get("arguments"), hypothesis=request.get("hypothesis"),
                               expected=request.get("expected")))
        finally:
            result = self.finish(reason)
        emit(result)
        return result

    def run_demo(self):
        """Offline terminal-controller smoke path; decisions use the same gated tools."""
        ids = self.dossier()["failure_digest"]["support_tail_ids"]
        try:
            if "run_grad_attribution" in self.registry:
                self.call("run_grad_attribution", {"query_ids": ids, "save_handle": "tail"},
                          hypothesis="A small number of channels dominate tail loss.", expected="Gradient ranking")
            if "run_counterfactual_probe" in self.registry:
                self.call("run_counterfactual_probe", {"query_ids": ids, "probe_type": "pg_sensitivity"},
                          hypothesis="Tail predictions respond to PG perturbation.", expected="Directional sensitivity")
            if "apply_repair_and_judge" in self.registry:
                kinds = self.registry["apply_repair_and_judge"]["function"]["parameters"]["properties"]["level"]["enum"]
                for kind in ("L1_ablate", "L2_residual", "L3_guard"):
                    if self.stopped or kind not in kinds:
                        continue
                    cfg = {"steps": 8, "seconds": min(15, self.candidate_seconds)} if kind == "L2_residual" else {}
                    report = self.call("apply_repair_and_judge", {"level": kind, "config": cfg},
                                       hypothesis=f"{kind} improves blind tail while preserving Golden.",
                                       expected="Verified plan and Q-error gates")
                    if report["decision"] == "await_commit":
                        self.call("checkpoint_op", {"action": "commit", "reason": "verified gate"})
                        break
        finally:
            result = self.finish("offline controller finished")
        return result
