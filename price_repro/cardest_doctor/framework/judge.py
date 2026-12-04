"""Estimator-independent metrics and fail-closed candidate acceptance on fixed splits."""
from __future__ import annotations

from collections.abc import Mapping
import math
from types import MappingProxyType

import numpy as np

from .pg_audit import AuditError, digest, review
from pathlib import Path


def _vector(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 2 and result.shape[1] == 1:
        result = result[:, 0]
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError("expected a nonempty vector of finite, nonnegative cardinalities")
    return result


def _quantiles(x):
    if not len(x):
        return {"n": 0, **dict.fromkeys(("p50", "p90", "p95", "p99", "max"))}
    p = np.percentile(x, (50, 90, 95, 99))
    return {"n": len(x), **dict(zip(("p50", "p90", "p95", "p99"), map(float, p))), "max": float(max(x))}


def q_metrics(predictions, labels, offset=1.0):
    """PRICE's official +1 q-error, in the decoded cardinality domain."""
    if isinstance(offset, bool) or not math.isfinite(offset) or offset <= 0:
        raise ValueError("offset must be finite and positive")
    pred, truth = _vector(predictions), _vector(labels)
    if len(pred) != len(truth):
        raise ValueError("predictions and labels have different lengths")
    q = np.maximum((pred + offset) / (truth + offset), (truth + offset) / (pred + offset))
    if not np.isfinite(q).all():
        raise ValueError("nonfinite q-error")
    return {**_quantiles(q), "over": _quantiles(q[pred > truth]), "under": _quantiles(q[pred < truth]),
            "equal": int(np.sum(truth == pred))}


def _predict(source, inputs, batch_size):
    prediction = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        values = source.predict(batch, return_raw_log=False) if hasattr(source, "predict") else source(batch)
        vector = _vector(values)
        if len(vector) != len(batch):
            raise ValueError("wrong prediction count")
        prediction.extend(vector.tolist())
    return prediction


def _measurement(ledger):
    if not isinstance(ledger, Mapping):
        return None
    keys = ("repair_seconds", "extra_bytes", "latency_delta_ms")
    level = ledger.get("level")
    if not isinstance(level, str) or level.split("_", 1)[0] not in ("L1", "L2", "L3", "AdamW", "baseline"):
        return None
    for key in keys:
        val = ledger.get(key)
        if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val):
            return None
        if key != "latency_delta_ms" and val < 0:
            return None
    return {"level": level, **{k: ledger[k] for k in keys}}


class Judge:
    """A frozen baseline and splits. Only aggregate reports may enter the tool loop."""

    def __init__(self, *, golden, blind, baseline_predictor, audit_dir=None, baseline_id=None,
                 objective="p95", min_relative_improvement=0.0, offset=1.0, batch_size=64,
                 audit_provider=None, local_snapshot_id=None):
        if objective not in ("p50", "p90", "p95", "p99", "max"):
            raise ValueError("unsupported preregistered objective")
        if not 0 <= min_relative_improvement < 1 or not math.isfinite(min_relative_improvement):
            raise ValueError("min_relative_improvement must be in [0,1)")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch size must be positive")
        self.offset, self.batch_size, self.audit_dir = offset, batch_size, audit_dir
        if audit_provider is not None and (audit_dir is None or not callable(audit_provider)):
            raise ValueError("a live plan provider needs a trusted operator receipt directory")
        self.local_snapshot_id = local_snapshot_id
        self.audit_provider = audit_provider
        self.baseline_id = baseline_id
        self._objective = (objective, min_relative_improvement)
        self._splits = {}
        self._baseline = {}
        seen_sql = set()
        for name, records in (("golden", golden), ("blind", blind)):
            if not records or not isinstance(records, Mapping):
                raise ValueError("both judge splits must be nonempty mappings")
            rows = {str(k): (v[0], v[1], v[2]) for k, v in records.items()}
            if len(rows) != len(records):
                raise ValueError("nonunique query IDs")
            texts = {v[0].strip() for v in rows.values() if isinstance(v[0], str) and v[0].strip()}
            if len(texts) != len(rows) or seen_sql.intersection(texts):
                raise ValueError("empty, duplicated or overlapping SQL in judge splits")
            seen_sql.update(texts)
            self._splits[name] = MappingProxyType(rows)
            baseline = _predict(baseline_predictor, [v[2] for v in rows.values()], batch_size)
            q_metrics(baseline, [v[1] for v in rows.values()], offset)
            self._baseline[name] = tuple(baseline)

    def audit_request(self, candidate, *, candidate_id=None):
        """Operator-only local artifact for physical-plan recording; contains private rows."""
        rows = {}
        for split, records in self._splits.items():
            estimates = _predict(candidate, [v[2] for v in records.values()], self.batch_size)
            rows[split] = {key: {"sql": sql, "truth": float(y),
                                 "baseline": self._baseline[split][i], "candidate": estimates[i]}
                           for i, (key, (sql, y, _)) in enumerate(records.items())}
        request = {"schema": 1, "baseline_id": self.baseline_id, "candidate_id": candidate_id, "rows": rows}
        if self.local_snapshot_id is not None:
            request["local_plan_snapshot_id"] = self.local_snapshot_id
        return request

    def evaluate(self, candidate, *, ledger=None, candidate_id=None):
        objective, minimum = self._objective
        costs = _measurement(ledger)
        report = {"passed": False, "status": "blocked", "reasons": [], "blind": {}, "golden": {},
                  "audit": {"status": "blocked", "reason": "candidate metrics not available"},
                  "objective": {"key": objective, "min_relative_improvement": minimum}, "ledger": costs}
        try:
            request = self.audit_request(candidate, candidate_id=candidate_id)
            for split in request["rows"]:
                rows = list(request["rows"][split].values())
                truth = [row["truth"] for row in rows]
                report[split] = {s: q_metrics([row[s] for row in rows], truth, self.offset)
                                 for s in ("baseline", "candidate")}
        except (ValueError, TypeError, OverflowError, RuntimeError):
            report["reasons"].append("invalid or unavailable candidate predictions")
            return report
        blind, golden = report["blind"], report["golden"]
        baseline, new = blind["baseline"][objective], blind["candidate"][objective]
        gain = (baseline - new) / baseline
        report["objective"]["observed_relative_improvement"] = gain
        golden["p50_change_rate"] = golden["candidate"]["p50"] / golden["baseline"]["p50"] - 1
        if new >= baseline or gain + 1e-14 < minimum:
            report["reasons"].append("blind objective did not improve by the preregistered margin")
        if golden["candidate"]["p50"] > golden["baseline"]["p50"] * 1.02:
            report["reasons"].append("golden median q-error increased by more than 2%")
        audit = review(request, self.audit_dir, local_snapshot_id=self.local_snapshot_id)
        repair = costs is not None and costs["level"].split("_", 1)[0] in {"L1", "L2", "L3"}
        if repair and self.audit_provider is not None and audit["status"] != "verified":
            # Never overwrite an existing rejected receipt to force a pass. A provider
            # may only create evidence on an exact cache miss. Ignore its return value.
            pin = Path(self.audit_dir) / f"{digest(request)}.sha256"
            if not pin.exists() and audit.get("reason", "").startswith("no operator-pinned"):
                try:
                    self.audit_provider(request, candidate)
                    audit = review(request, self.audit_dir, local_snapshot_id=self.local_snapshot_id)
                except Exception as exc:
                    # Keep SQL, bind values and private IDs out of the public tool log.
                    reason = ("PG13 audit acquisition failed: " + str(exc)
                              if type(exc) is AuditError else "PG13 audit provider could not complete collection")
                    audit = {"status": "blocked", "reason": reason}
        report["audit"] = audit
        if audit["status"] != "verified":
            report["reasons"].append(audit["reason"])
        elif audit["golden_plan_regression_rate"] >= 0.01:
            report["reasons"].append("golden plan regression rate reached or exceeded 1%")
        if costs is None:
            report["reasons"].append("repair cost ledger is missing or invalid")
        elif costs["level"].split("_", 1)[0] == "L2" and costs["repair_seconds"] > 120:
            report["reasons"].append("L2 repair exceeded its 120-second training budget")
        report["passed"] = not report["reasons"]
        if report["passed"]:
            report["status"] = "passed"
        elif audit["status"] == "verified" and costs is not None:
            report["status"] = "rejected"
        return report
