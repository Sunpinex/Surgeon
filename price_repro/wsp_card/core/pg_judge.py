"""Measure PostgreSQL plan cost with precomputed cardinalities and EXPLAIN only."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from cardest_doctor.framework.pg_audit import _audit_row, digest, native_replay_method
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from price.sql import parse_sql


_ARMS = ("baseline", "candidate", "truth")
_KINDS = {"root", "subquery"}
_SPLITS = {"support", "val_judge", "golden"}


@dataclass(frozen=True)
class AuditItem:
    uid: str
    split: str
    kind: str
    sql: str
    root_key: str
    truth: Mapping[str, int]
    baseline: Mapping[str, float]
    candidate: Mapping[str, float]
    upper_bounds: Mapping[str, int]


@dataclass(frozen=True)
class AuditResult:
    public: dict
    private_rows: tuple


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _prepare(item, *, allow_frozen=False):
    valid_split = item.split in _SPLITS or (allow_frozen is True and item.split == "frozen_test")
    if not isinstance(item.uid, str) or not item.uid or item.kind not in _KINDS or not valid_split:
        raise ValueError("invalid Day 1 audit identity, split or query kind")
    sql = item.sql
    if not isinstance(sql, str) or not sql.strip() or "/*+" in sql or "/*pilotscope" in sql.lower():
        raise ValueError("the audit requires an unhinted COUNT or SELECT query")
    query_key = _semantic_key(parse_sql(sql))
    maps = (item.truth, item.baseline, item.candidate, item.upper_bounds)
    if any(not isinstance(values, Mapping) for values in maps):
        raise ValueError("precomputed truth, estimates and bounds are required")
    keys = set(item.truth)
    if (not keys or not all(isinstance(key, str) and key for key in keys)
            or any(set(values) != keys for values in maps[1:]) or item.root_key not in keys):
        raise ValueError("incomplete precomputed truth, estimate or bound vector")
    roots = {key for key in keys if _semantic_key(parse_subquery(key, None)) == query_key}
    if roots != {item.root_key}:
        raise ValueError("precomputed root key does not identify the audited query")
    cards = {"root_key": item.root_key, **{arm: {} for arm in _ARMS}}
    for key in sorted(keys):
        truth, baseline, candidate, bound = (values[key] for values in maps)
        if not _integer(truth) or not _integer(bound) or not _number(baseline) or not _number(candidate):
            raise ValueError("nonfinite, negative or nonintegral cardinality or bound")
        if max(truth, baseline, candidate) > bound:
            raise ValueError("cardinality exceeds its certified row-count bound")
        cards["truth"][key] = int(truth)
        cards["baseline"][key] = float(baseline)
        cards["candidate"][key] = float(candidate)
    row = {arm: cards[arm][item.root_key] for arm in _ARMS}
    return item, row, cards


def _q_error(estimate, truth):
    ratio = max(1, estimate) / max(1, truth)
    return max(ratio, 1 / ratio)


def _summary(values):
    quants = np.percentile(values, [50, 90, 95, 99])
    return {"n": len(values), **{f"p{p}": float(v) for p, v in zip((50, 90, 95, 99), quants)},
            "max": float(max(values))}


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["kind"])].append(row)
    totals = {}
    for (split, kind), members in groups.items():
        entry = {"queries": len(members), "plan_changes": sum(r["plan_changed"] for r in members),
                 "plan_regressions": sum(r["plan_regressed"] for r in members)}
        for metric in ("q_error", "p_error"):
            entry[metric] = {arm: _summary([row[metric][arm] for row in members]) for arm in _ARMS[:2]}
        totals.setdefault(split, {})[kind] = entry
    return totals


def audit_workload(client, items: Sequence[AuditItem], *, patch_bytes=None, static_inference=None, allow_frozen=False):
    """Audit prepared roots and standalone subqueries in one trusted native session.

    Candidate construction and eventual commit/rollback are the caller's responsibility.
    A static-inference declaration is metadata, not an empirical latency measurement.
    """
    workload = [_prepare(item, allow_frozen=allow_frozen) for item in items]
    if not workload or len({item.uid for item, _, _ in workload}) != len(workload):
        raise ValueError("audit workload must be nonempty with unique item IDs")
    method = native_replay_method(client.deployment)
    if method is None or client.deployment.get("preserve_hash_mem") is not True:
        raise ValueError("audit requires pinned native PostgreSQL replay with preserved hash memory")
    if patch_bytes is not None and not _integer(patch_bytes):
        raise ValueError("patch byte count must be a nonnegative integer")
    if static_inference is not None and type(static_inference) is not bool:
        raise ValueError("static inference declaration must be boolean")

    private = []
    for item, row, cards in workload:
        # All three cardinality maps were already checked before any SQL reached the client.
        keys = client.discover(item.sql)
        if set(keys) != set(cards["truth"]) or len(set(keys)) != len(keys):
            raise ValueError("live planner keys differ from the precomputed cardinality vectors")
        by_vector, plans = {}, {}
        for arm in _ARMS:
            fingerprint = digest(cards[arm])
            if fingerprint not in by_vector:
                by_vector[fingerprint] = client.measure(item.sql, cards[arm], cards["truth"])
            plans[arm] = by_vector[fingerprint]
        plan_ids, costs = _audit_row(row, {"subqueries": keys, "cards": cards, "plans": plans}, method=method)
        private.append({
            "uid": item.uid, "split": item.split, "kind": item.kind,
            "plan_digests": plan_ids, "true_costs": costs,
            "q_error": {arm: _q_error(row[arm], row["truth"]) for arm in _ARMS[:2]},
            "p_error": {arm: costs[arm] / costs["truth"] for arm in _ARMS[:2]},
            "plan_changed": plan_ids["baseline"] != plan_ids["candidate"],
            "plan_regressed": costs["candidate"] > 1.05 * costs["baseline"],
        })
    totals = _groups(private)
    golden = totals.get("golden", {}).get("root")
    safety = None
    if golden is not None:
        q = golden["q_error"]
        safety = {"p50_ratio": q["candidate"]["p50"] / q["baseline"]["p50"],
                  "plan_regression_rate": golden["plan_regressions"] / golden["queries"]}
        safety["passed"] = (q["candidate"]["p50"] <= 1.01 * q["baseline"]["p50"]
                            and 100 * golden["plan_regressions"] < golden["queries"])
    return AuditResult(public={
        "status": "verified", "method": method, "server_version_num": 130001,
        "groups": totals, "golden_root_safety": safety,
        "patch": {"bytes": int(patch_bytes) if patch_bytes is not None else None,
                  "below_budget": patch_bytes < 500_000 if patch_bytes is not None else None,
                  "static_inference_declared": static_inference},
    }, private_rows=tuple(private))
