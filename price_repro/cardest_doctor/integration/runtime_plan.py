"""Measure the original estimator-selected PG plans on an immutable, audited database.

RuntimePlan executes a SELECT under its own estimator vector, including the original
Plan Rows used by the executor for hash sizing. Validation checks the ANALYZE plan
against the saved selected plan. Request and receipt verification belong to the
caller. Never pass the true-card recost vector or use the fixed-plan replay hints
in this path. Server execution and client round-trip times exclude model inference.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
import math
import os
from pathlib import Path
import time

from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_SETTING
from cardest_doctor.framework.pg_audit import digest, native_replay_method
from cardest_doctor.framework.pilot_client import PilotClient, _comment
from price.sql import parse_sql


class RuntimeIntegrityError(ValueError):
    """The observed execution cannot be attributed to the specified receipt."""


class _OnlineEstimateMismatch(RuntimeIntegrityError):
    """The entire physical plan matched, but an online numeric estimate did not."""

    def __init__(self, comparison, differences):
        self.comparison = {**comparison, "over_limit": differences}
        first = differences[0]
        super().__init__("live plan estimate materially differs at {path} ({node_type}), "
                         "{field}: audited={audited!r}, online={online!r}, delta={delta:.9g}, "
                         "limit={limit:.9g}".format(**first))


class VerifiedEstimateDrift(RuntimeIntegrityError):
    """The online numeric gate failed and an exact replay of the receipt succeeded."""


def _require(ok, message):
    if not ok:
        raise RuntimeIntegrityError(message)


_BUFFER_KEYS = tuple(f"{scope} {action} Blocks" for scope in ("Shared", "Local")
                     for action in ("Hit", "Read", "Dirtied", "Written")) + ("Temp Read Blocks", "Temp Written Blocks")
_IO_TIMES = ("I/O Read Time", "I/O Write Time")
# Additional ANALYZE fields emitted by the PG13 explain.c instrumentation.
# All planner fields, including estimated rows, expression text, child order,
# physical target lists, costs, inner uniqueness and index names must match.
_RUNTIME_FIELDS = frozenset((
    "Actual Rows", "Actual Loops", "Workers", "Workers Launched",
    "Rows Removed by Filter", "Rows Removed by Join Filter", "Rows Removed by Index Recheck",
    "Heap Fetches", "Exact Heap Blocks", "Lossy Heap Blocks",
    "Hash Batches", "Original Hash Batches", "Hash Buckets", "Original Hash Buckets",
    "Peak Memory Usage", "Disk Usage", "HashAgg Batches", "Sort Method", "Sort Space Type",
    "Sort Space Used", "Full-sort Groups", "Pre-sorted Groups",
) + _BUFFER_KEYS + _IO_TIMES)


def _check_plan(expected, actual, *, analyzed):
    _require(isinstance(expected, Mapping) and isinstance(actual, Mapping), "invalid plan node")
    # TIMING OFF deliberately omits all per-node actual time counters.
    allowed = _RUNTIME_FIELDS if analyzed else frozenset()
    expected_fields = expected.keys() - {"Plans"}
    fields = actual.keys() - {"Plans"} - allowed
    _require(fields == expected_fields, "physical or estimated plan field set changed")
    _require(all(actual[k] == expected[k] for k in fields), "physical plan or cost/cardinality estimates changed")
    left, right = expected.get("Plans", []), actual.get("Plans", [])
    _require(len(left) == len(right), "plan arity changed")
    if analyzed:
        for key in ("Actual Rows", "Actual Loops"):
            _integer(actual.get(key), key)
    for a, b in zip(left, right):
        _check_plan(a, b, analyzed=analyzed)


def _integer(value, key):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0 and int(value) == value,
             f"invalid {key} counter")
    return int(value)


def _ms(value, key):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid {key} time")
    return float(value)


def _compare_preflight(reference, observed, *, online):
    """Compare online estimates and physical fields against the audited arm."""
    summary = {"exact": True, "changed_fields": 0, "max_plan_rows_delta": 0,
               "max_startup_cost_delta": 0.0, "max_total_cost_delta": 0.0}
    if not online:
        _check_plan(reference, observed, analyzed=False)
        return summary
    numeric = {"Plan Rows": "max_plan_rows_delta", "Startup Cost": "max_startup_cost_delta",
               "Total Cost": "max_total_cost_delta"}
    differences = []
    pending = [(reference, observed, "0")]
    while pending:
        left, right, path = pending.pop()
        _require(left.keys() == right.keys(), f"online inference changed planner fields at {path}: "
                 f"missing={sorted(left.keys() - right.keys())}, added={sorted(right.keys() - left.keys())}")
        for k in left:
            if k == "Plans":
                _require(len(left[k]) == len(right[k]), f"online inference changed plan arity at {path}")
                pending.extend((a, b, f"{path}.{i}") for i, (a, b) in enumerate(zip(left[k], right[k])))
                continue
            if left[k] == right[k]:
                continue
            _require(k in numeric, f"online inference changed the selected physical plan at {path} "
                     f"({left['Node Type']}): {k}")
            ref, obs = _ms(left[k], k), _ms(right[k], k)
            delta = abs(ref - obs)
            # Plan Rows is displayed as an integer and costs to hundredths.
            limit = max(1 if k == "Plan Rows" else .02, 2e-5 * max(ref, obs))
            if delta > limit + 1e-9:
                differences.append(dict(path=path, node_type=left["Node Type"], field=k,
                                        audited=ref, online=obs, delta=delta, limit=limit))
            key = numeric[k]
            summary[key] = max(summary[key], delta)
            summary["exact"] = False
            summary["changed_fields"] += 1
    # Check every physical field before classifying a purely numeric mismatch.
    if differences:
        raise _OnlineEstimateMismatch(summary, differences)
    return summary


def _rows_witness(root, truth):
    """The aggregate emits one row; its input supplies the actual joined tuple count.

    For parallel partial aggregates, the child Actual Rows is printed to zero
    decimal places after division by Actual Loops. Report the conservative integer
    interval (and tighten with launched worker details when present). A reference
    count inside a non-degenerate interval is an interval check, not an exact count.
    """
    if truth is not None:
        truth = _integer(truth, "reference truth")
    if root.get("Node Type") != "Aggregate" or root.get("Strategy") != "Plain":
        return {"status": "unavailable", "reason": "not a plain COUNT aggregate"}
    if root.get("Actual Loops") != 1 or root.get("Actual Rows") != 1:
        raise RuntimeIntegrityError("top-level COUNT did not emit exactly one row")
    children = root.get("Plans", [])
    _require(len(children) == 1, "COUNT has an unexpected plan")
    source = children[0]
    mode = root.get("Partial Mode")
    if mode == "Finalize":
        if source.get("Node Type") not in ("Gather", "Gather Merge") or len(source.get("Plans", [])) != 1:
            return {"status": "unavailable", "reason": "unsupported parallel aggregate layout"}
        partial = source["Plans"][0]
        if partial.get("Node Type") != "Aggregate" or partial.get("Partial Mode") != "Partial" or len(partial.get("Plans", [])) != 1:
            return {"status": "unavailable", "reason": "unsupported partial aggregate layout"}
        source = partial["Plans"][0]
    elif mode != "Simple":
        return {"status": "unavailable", "reason": "unknown aggregate mode"}
    loops = _integer(source["Actual Loops"], "actual loops")
    rows = _integer(source["Actual Rows"], "actual rows")
    if loops <= 1:
        low = high = rows * loops
    else:
        # Use integer arithmetic to avoid rounding error on very large counts.
        low = max(0, ((2 * rows - 1) * loops + 1) // 2)
        high = ((2 * rows + 1) * loops) // 2
        workers = source.get("Workers", [])
        if workers and all(w.get("Actual Loops") in (0, 1) for w in workers):
            participant_rows = sum(_integer(w["Actual Rows"], "worker rows") * int(w["Actual Loops"])
                                   for w in workers)
            participant_loops = sum(int(w["Actual Loops"]) for w in workers)
            _require(participant_loops <= loops, "worker loops exceed complete plan loops")
            low = max(low, participant_rows)
            if participant_loops == loops:
                high = min(high, participant_rows)
    _require(low <= high, "inconsistent actual row counters")
    if truth is not None:
        _require(low <= truth <= high, "executed join count differs from the frozen local truth")
    return {"status": "exact" if low == high else "rounded_interval", "lower": low, "upper": high,
            "actual_loops": loops, "truth_checked": truth is not None}


def _execution_summary(doc, expected, truth):
    plan = doc["Plan"]
    _check_plan(expected["Plan"], plan, analyzed=True)
    buffers = {k: _integer(plan[k], k) for k in _BUFFER_KEYS}
    io = {k: _ms(plan[k], k) for k in _IO_TIMES if k in plan}
    pending = [(plan, "0")]
    nodes = []
    while pending:
        node, path = pending.pop()
        ops = {"path": path, "type": node["Node Type"], "rows_per_loop": int(node["Actual Rows"]),
               "loops": int(node["Actual Loops"])}
        if "Workers Planned" in node:
            count = _integer(node.get("Workers Launched"), "workers launched")
            _require(count <= node["Workers Planned"], "launched workers exceed the plan")
            ops.update(workers_planned=node["Workers Planned"], workers_launched=count)
        for key in ("Hash Batches", "Original Hash Batches", "Hash Buckets", "Original Hash Buckets",
                    "Peak Memory Usage", "HashAgg Batches", "Disk Usage", "Sort Space Used", "Heap Fetches"):
            if key in node:
                ops[key] = _integer(node[key], key)
        for key in ("Sort Method", "Sort Space Type"):
            if key in node:
                ops[key] = node[key]
        if "Workers" in node:
            worker_details = []
            for item in node["Workers"]:
                detail = {k: item[k] for k in ("Worker Number", "Actual Loops", "Actual Rows",
                          "Sort Method", "Sort Space Type", "Sort Space Used", "Temp Read Blocks", "Temp Written Blocks") if k in item}
                worker_details.append(detail)
            ops["workers"] = worker_details
        nodes.append(ops)
        pending.extend((child, f"{path}.{i}") for i, child in reversed(list(enumerate(node.get("Plans", [])))))
    return {"execution_ms": _ms(doc["Execution Time"], "execution"),
            "planning_ms": _ms(doc["Planning Time"], "planning"),
            "buffers": buffers, "io_ms": io, "nodes": nodes, "count_witness": _rows_witness(plan, truth)}


_SETTINGS = ("server_version_num", "work_mem", "hash_mem_multiplier", "pg_hint_plan.cardest_preserve_hash_mem",
             "pg_hint_plan.enable_hint", "transaction_read_only", "transaction_isolation", "plan_cache_mode",
             "max_parallel_workers_per_gather", "max_parallel_workers", "parallel_leader_participation",
             "jit", "track_io_timing", "shared_buffers", "effective_cache_size", "random_page_cost",
             "seq_page_cost", "cpu_tuple_cost", "cpu_operator_cost", "effective_io_concurrency")


@dataclass(frozen=True)
class _Prepared:
    owner: object
    sql: str
    cards: Mapping
    plan: dict
    live_plan: dict
    comparison: dict


class RuntimePlan:
    def __init__(self, config, *, deployment, snapshot_id, snapshot_manifest=None):
        path = snapshot_manifest or os.environ.get("DOCTOR_RAW_MANIFEST")
        _require(path is not None and isinstance(snapshot_id, str)
                 and sha256(Path(path).read_bytes()).hexdigest() == snapshot_id,
                 "raw data manifest differs from the audit snapshot")
        method = native_replay_method(deployment)
        _require(method is not None
                 and deployment.get("preserve_hash_mem") is True, "invalid authoritative deployment")
        self.timeout_ms = getattr(config, "timeout_ms", 120000)
        self.pilot = PilotClient(config)
        try:
            _require(native_replay_method(self.pilot.deployment) == method, "live backend uses a different replay protocol")
            for key, value in deployment.items():
                _require(self.pilot.deployment.get(key) == value, "live backend differs from audited build or memory budget")
            cur = self.pilot.cursor
            if hasattr(self.pilot.connection, "prepare_threshold"):
                self.pilot.connection.prepare_threshold = None
            cur.execute("SELECT name, current_setting(name) FROM unnest(%s::text[]) n(name)", (list(_SETTINGS),))
            self.settings = dict(cur.fetchall())
            _require(self.settings["server_version_num"] == "130001" and self.settings["transaction_read_only"] == "on"
                     and self.settings["transaction_isolation"] == "repeatable read", "unexpected runtime transaction")
            _require(self.settings["work_mem"] == deployment["work_mem"]
                     and self.settings["hash_mem_multiplier"] == deployment["hash_mem_multiplier"]
                     and self.settings["pg_hint_plan.cardest_preserve_hash_mem"] == "on", "runtime memory settings differ")
            cur.execute("""SELECT coalesce(current_setting('cardest_doctor.replay_small_tlist', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_physical_tlist', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_merge_material_inner', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_merge_bare_inner', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_index_outer', true),''),
                                  coalesce(current_setting(%s, true),''),
                                  coalesce(current_setting('cardest_doctor.replay_plain_aggregate', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_finalize_workers', true),''),
                                  coalesce(current_setting('cardest_doctor.replay_finalize_keep_top_hash', true),'')""",
                        (OUTER_GATHER_REPLAY_SETTING,))
            *inactive, plain, finalize, top_hash = cur.fetchone()
            _require(all(v == "" for v in inactive) and plain in ("", "off") and finalize in ("", "0")
                     and top_hash in ("", "off"),
                     "unexpected true-card replay override in runtime session")
            self._validated = {}
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.pilot is not None:
            self.pilot.close()
            self.pilot = None

    def prepare(self, sql, cards, expected_plan, *, reference_cards=None, supplemental=False):
        """Verify the exact selected arm outside the timed online inference/DB path."""
        _require(isinstance(cards, Mapping) and cards and all(isinstance(k, str) and k
                 and type(v) in (float, int) and math.isfinite(v) and v >= 0 for k, v in cards.items()),
                 "invalid estimator injection vector")
        if reference_cards is not None:
            _require(cards.keys() == reference_cards.keys() and all(
                math.isclose(cards[k], reference_cards[k], rel_tol=1e-5, abs_tol=1e-5)
                for k in cards), "online cardinalities differ from audited inputs")
        _require(not supplemental or reference_cards is not None, "supplemental timing requires audited inputs")
        fingerprint = digest([sql, cards, expected_plan, reference_cards, supplemental])
        if fingerprint in self._validated:
            return self._validated[fingerprint]
        parse_sql(sql)
        _require("/*+" not in sql and "/*pilotscope" not in sql.lower(), "unexpected preexisting hint or anchor")
        preflight = self.pilot.explain(sql, cards)
        mismatch = None
        try:
            comparison = _compare_preflight(expected_plan["Plan"], preflight["Plan"], online=reference_cards is not None)
        except _OnlineEstimateMismatch as exc:
            if reference_cards is None or reference_cards == cards:
                raise
            mismatch = exc
            comparison = exc.comparison
        if mismatch is not None or supplemental:
            try:
                original = preflight if reference_cards == cards else self.pilot.explain(sql, reference_cards)
                _check_plan(expected_plan["Plan"], original["Plan"], analyzed=False)
            except Exception as replay_error:
                prefix = f"{mismatch}; " if mismatch is not None else ""
                raise RuntimeIntegrityError(f"{prefix}audit-vector replay failed: {replay_error}") from replay_error
            if not supplemental:
                raise VerifiedEstimateDrift(f"{mismatch}; audit-vector replay exactly matches the receipt") from mismatch
            comparison = {**comparison, "frozen_replay_exact": True}
        token = _Prepared(self, sql, MappingProxyType(dict(cards)), deepcopy(expected_plan), preflight, comparison)
        self._validated[fingerprint] = token
        return token

    def run(self, sql, cards, expected_plan, *, timeout_ms=None, true_cardinality=None, prepared=None):
        """Execute the receipt's selected arm once; a genuine statement timeout is censored.

        wall_ms includes execute + fetch + client JSON decoding. It excludes the
        read-only transaction/savepoint setup, the once-per-arm preflight, probes,
        inference, and post-execution integrity checks. result_received_perf_ns
        is the local monotonic response boundary for an enclosing end-to-end timer.
        """
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        _require(type(timeout) is int and 0 < timeout <= 2147483647, "invalid runtime statement timeout")
        if prepared is None:
            prepared = self.prepare(sql, cards, expected_plan)
        else:
            _require(isinstance(prepared, _Prepared) and prepared.owner is self and prepared.sql == sql
                     and prepared.cards == cards and prepared.plan == expected_plan,
                     "online estimates, SQL, or selected plan differ from the verified arm")
        cur = self.pilot.cursor
        cur.execute("SAVEPOINT doctor_runtime")
        started = None
        elapsed = None
        try:
            cur.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout),))
            anchor = _comment("CARD_PUSH_ANCHOR", {"subquery": list(cards), "card": list(cards.values())})
            stmt = anchor + " EXPLAIN (ANALYZE, VERBOSE, BUFFERS, TIMING OFF, SUMMARY, FORMAT JSON) " + sql
            started = time.perf_counter_ns()
            cur.execute(stmt)
            doc = cur.fetchone()[0][0]
            received = time.perf_counter_ns()
            elapsed = (received - started) / 1e6
            summary = _execution_summary(doc, prepared.live_plan, true_cardinality)
        except Exception as exc:
            if started is not None and elapsed is None:
                received = time.perf_counter_ns()
                elapsed = (received - started) / 1e6
            cur.execute("ROLLBACK TO SAVEPOINT doctor_runtime")
            cur.execute("RELEASE SAVEPOINT doctor_runtime")
            state = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
            diagnostic = getattr(getattr(exc, "diag", None), "message_primary", "") or ""
            if started is not None and state == "57014" and "statement timeout" in diagnostic.lower():
                return {"status": "timeout", "wall_ms": elapsed, "planning_ms": None, "execution_ms": None,
                        "receipt_plan_comparison": dict(prepared.comparison),
                        "timeout_ms": timeout, "result_received_perf_ns": received}
            raise
        cur.execute("RELEASE SAVEPOINT doctor_runtime")
        return {"status": "ok", "timeout_ms": timeout, "wall_ms": elapsed, "result_received_perf_ns": received,
                "receipt_plan_comparison": dict(prepared.comparison), **summary}
