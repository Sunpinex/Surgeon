#!/usr/bin/env python3
"""Run the WSP Day 1 EXPLAIN-only judge on private, precomputed audit items."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import perf_counter
from types import SimpleNamespace

from cardest_doctor.framework.parallel_finalize_replay import FINALIZE_REPLAY_WITNESS, MERGE_MATERIAL_WITNESS
from cardest_doctor.framework.parallel_outer_gather_replay import OUTER_GATHER_REPLAY_WITNESS
from cardest_doctor.framework.parameterized_replay import INDEX_REPLAY_WITNESS
from cardest_doctor.framework.pg_audit import (
    AuditError, METHOD_V4, METHOD_V5, METHOD_V6, METHOD_V7, _atomic_json, _physical, _plan,
    _validate_outer_gather_replay, native_replay_method,
)
from cardest_doctor.framework.pilot_client import PilotClient
from wsp_card.core.pg_judge import AuditItem, _groups, _prepare, audit_workload


@dataclass
class PlanCalls:
    discoveries: int = 0
    explain_calls: int = 0
    explanation_seconds: float = 0.0
    fixed_plan_sets_verified: int = 0
    parameterized_index_replays_verified: int = 0
    parallel_finalize_replays_verified: int = 0
    parallel_finalize_materialize_replays_verified: int = 0
    nested_outer_gather_replays_verified: int = 0
    cancelled_sql_statements: int = 0
    sql_statement_timeouts: int = 0
    discovery_callback_timeouts: int = 0


class BatchPilot(PilotClient):
    def __init__(self, config):
        super().__init__(config)
        self.calls = PlanCalls()

    def _timed(self, run, *args):
        started = perf_counter()
        try:
            return run(*args)
        except Exception as error:
            if (getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)) == "57014":
                self.calls.cancelled_sql_statements += 1
                diag = getattr(error, "diag", None)
                if "statement timeout" in (getattr(diag, "message_primary", None) or ""):
                    self.calls.sql_statement_timeouts += 1
            if isinstance(error.__cause__, Empty):
                self.calls.discovery_callback_timeouts += 1
            raise
        finally:
            self.calls.explanation_seconds += perf_counter() - started

    def discover(self, sql):
        self.calls.discoveries += 1
        return self._timed(super().discover, sql)

    def explain(self, sql, cards, hint=""):
        self.calls.explain_calls += 1
        return self._timed(super().explain, sql, cards, hint)

    def measure(self, sql, estimates, truth):
        evidence = super().measure(sql, estimates, truth)
        if OUTER_GATHER_REPLAY_WITNESS in evidence:
            _validate_outer_gather_replay(evidence, _physical(_plan(evidence["selected"])),
                                          native_replay_method(self.deployment))
            self.calls.nested_outer_gather_replays_verified += 1
        self.calls.fixed_plan_sets_verified += 1
        if INDEX_REPLAY_WITNESS in evidence:
            self.calls.parameterized_index_replays_verified += 1
        if FINALIZE_REPLAY_WITNESS in evidence:
            self.calls.parallel_finalize_replays_verified += 1
            if MERGE_MATERIAL_WITNESS in evidence:
                self.calls.parallel_finalize_materialize_replays_verified += 1
        return evidence


def _strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _load_items(path, *, expected_calls, engineering):
    raw = path.read_bytes()
    arguments = {field.name for field in fields(AuditItem)}
    splits = {"support", "val_judge"} if engineering else {"val_judge"}
    items = []
    for line in raw.splitlines():
        value = json.loads(line, object_pairs_hook=_strict_object)
        if type(value) is not dict or set(value) != arguments or value["split"] not in splits:
            raise ValueError("invalid private audit item fields or split")
        item = AuditItem(**value)
        _prepare(item)
        items.append(item)
    if len(items) != expected_calls or len({item.uid for item in items}) != len(items):
        raise ValueError("unexpected audit item count or duplicate item identity")
    return items, sha256(raw).hexdigest()


def _worker(client, items, ready=None, go=None):
    if ready is not None:
        ready.put(None)
        go.wait()
    try:
        result = audit_workload(client, items)
    except Exception as error:
        # Native failures may contain private SQL, cardinalities or planner keys.
        index = client.calls.discoveries - 1
        uid = items[index].uid if 0 <= index < len(items) else None
        return (), _safe_failure(error, uid)
    return result.private_rows, None


def _safe_failure(error, uid):
    failure = {"type": type(error).__name__}
    if uid is not None:
        failure["uid"] = uid
    detail = getattr(error, "private_detail", None)
    if isinstance(detail, dict) and isinstance(detail.get("differences"), list):
        failure["plan_differences"] = detail["differences"]
    return failure


def _diagnose_replays(client, items):
    """Count development replay refusals without publishing partial P-error as results."""
    started = perf_counter()
    rows, cases = [], []
    for item in items:
        try:
            rows.extend(audit_workload(client, [item]).private_rows)
        except AuditError as error:
            cases.append(_safe_failure(error, item.uid))
        except Exception as error:
            cases.append(_safe_failure(error, item.uid))
            break
    result = (rows, {"type": "diagnostic_failures", "cases": cases} if cases else None)
    return [result], perf_counter() - started, 0.0


def _single(client, items):
    started = perf_counter()
    result = _worker(client, items)
    return [result], perf_counter() - started, 0.0


def _parallel(clients, items):
    started_readiness = perf_counter()
    count = len(clients)
    ready, go = Queue(), Event()
    with ThreadPoolExecutor(max_workers=count) as pool:
        try:
            futures = [pool.submit(_worker, client, items[index::count], ready, go)
                       for index, client in enumerate(clients)]
            for _ in clients:
                ready.get()
            started = perf_counter()
        finally:
            go.set()
        results = [future.result() for future in futures]
        seconds = perf_counter() - started
    return results, seconds, started - started_readiness


def _run(config, items, count, *, diagnose_replays=False):
    run_started = perf_counter()
    summary = {"status": "failed", "sessions": count, "expected_calls": len(items)}
    rows = ()
    failures = []
    with ExitStack() as stack:
        try:
            clients = [stack.enter_context(closing(BatchPilot(config))) for _ in range(count)]
            deployment = clients[0].deployment
            if (native_replay_method(deployment) not in (METHOD_V4, METHOD_V5, METHOD_V6, METHOD_V7)
                    or any(client.deployment != deployment for client in clients)):
                raise ValueError("batch requires identical pinned v4 or newer deployments")
        except Exception as error:
            summary["failure_type"] = type(error).__name__
            summary["failure_stage"] = "client_readiness"
            summary["readiness_seconds"] = perf_counter() - run_started
            return summary, (), None, ()
        readiness = perf_counter() - run_started
        execute = _diagnose_replays if diagnose_replays else (_single if count == 1 else _parallel)
        try:
            results, elapsed, thread_readiness = execute(clients[0] if count == 1 else clients, items)
            failures = [error for _, error in results if error is not None]
        except Exception as error:
            summary.update(failure_type=type(error).__name__, failure_stage="worker_scheduling",
                           client_readiness_seconds=readiness)
            return summary, (), deployment, ()
        result_started = perf_counter()
        statistics = [asdict(client.calls) for client in clients]
        summary.update(readiness_seconds=readiness + thread_readiness,
                       **{name: sum(s[name] for s in statistics) for name in statistics[0]})
        if failures:
            summary.update(failure_stage="audit", worker_failure_types=sorted(error["type"] for error in failures))
            if diagnose_replays:
                cases = [case for failure in failures for case in failure["cases"]]
                finished = sum(len(verified) for verified, _ in results)
                summary.update(verified_items=finished, rejected_items=len(cases),
                               unattempted_items=len(items) - finished - len(cases),
                               replay_refusals=sum(case["type"] == "AuditError" for case in cases))
        else:
            verified_rows = [row for verified, _ in results for row in verified]
            by_uid = {row["uid"]: row for row in verified_rows}
            if len(verified_rows) != len(items) or set(by_uid) != {item.uid for item in items}:
                summary["failure_stage"] = "result_merge"
            else:
                rows = tuple(by_uid[item.uid] for item in items)
                summary.update(status="verified", verified_items=len(rows), groups=_groups(rows))
        result_seconds = perf_counter() - result_started
        summary.update(audit_wall_seconds=elapsed, result_processing_seconds=result_seconds,
                       ready_to_results_seconds=elapsed + result_seconds)
    summary["total_seconds_including_cleanup"] = perf_counter() - run_started
    return summary, rows, deployment, failures


def _connection(timeout_ms):
    return SimpleNamespace(db_host=os.environ.get("PGHOST", "127.0.0.1"),
                           db_port=int(os.environ.get("PGPORT", "5432")), db_user=os.environ["PGUSER"],
                           db_user_pwd=os.environ.get("PGPASSWORD"), db=os.environ["PGDATABASE"],
                           timeout_ms=timeout_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="aggregate audit receipt")
    parser.add_argument("--private-output", type=Path, help="optional private per-item plans and costs")
    parser.add_argument("--workers", type=int, default=1, help="also repeat with this many parallel sessions")
    parser.add_argument("--expected-calls", type=int, default=600)
    parser.add_argument("--statement-timeout-ms", type=int, default=120_000)
    parser.add_argument("--engineering", action="store_true", help="permit support items for smoke work")
    parser.add_argument('--diagnose-replays', action='store_true', help='count failed fixed-plan development replays')
    args = parser.parse_args()
    if not (1 <= args.workers <= args.expected_calls and args.statement_timeout_ms > 0):
        parser.error("require 1 <= workers <= expected calls and a positive statement timeout")
    if args.diagnose_replays and (not args.engineering or args.workers != 1):
        parser.error('replay diagnostics require one engineering session')
    paths = [path.resolve() for path in (args.input, args.output, args.private_output) if path is not None]
    if len(set(paths)) != len(paths):
        parser.error("input and output paths must be distinct")

    started = perf_counter()
    os.umask(0o077)
    receipt = {"schema": 1, "status": "failed", "scope": (
        "engineering_replay_diagnostics" if args.diagnose_replays else
        ("engineering" if args.engineering else "val_judge")), "required_server_version_num": 130001,
        "expected_calls": args.expected_calls, "statement_timeout_ms": args.statement_timeout_ms}
    try:
        items, fingerprint = _load_items(args.input, expected_calls=args.expected_calls, engineering=args.engineering)
        config = _connection(args.statement_timeout_ms)
    except (OSError, TypeError, ValueError, KeyError) as error:
        receipt.update(failure_stage="input_readiness", failure_type=type(error).__name__)
    else:
        receipt.update(input_sha256=fingerprint, database=config.db, input_readiness_seconds=perf_counter() - started)
        single, rows, deployment, failures = _run(config, items, 1, diagnose_replays=args.diagnose_replays)
        receipt["single_session"] = single
        if deployment is not None:
            receipt.update(deployment=deployment, server_version_num=130001, method=native_replay_method(deployment))
        if single["status"] == "verified":
            if args.workers > 1:
                parallel, repeated, parallel_deployment, failures = _run(config, items, args.workers)
                receipt["parallel_sessions"] = parallel
                if parallel["status"] == "verified":
                    identical = repeated == rows and parallel_deployment == deployment
                    receipt["parallel_matches_single"] = identical
                    if identical:
                        receipt["status"] = "verified"
                    else:
                        receipt["failure_stage"] = "parallel_consistency"
            else:
                receipt["status"] = "verified"
        if args.private_output and (receipt["status"] == "verified" or failures):
            private = {"input_sha256": fingerprint, "database": config.db, "status": receipt["status"]}
            if receipt["status"] == "verified":
                private["rows"] = rows
            else:
                private["failures"] = failures
            _atomic_json(args.private_output, private)
    receipt["total_wall_seconds"] = perf_counter() - started
    _atomic_json(args.output, receipt)
    print(json.dumps({"status": receipt["status"], "receipts": str(args.output)}, ensure_ascii=False))
    if receipt["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
