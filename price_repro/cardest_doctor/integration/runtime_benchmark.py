"""Counterbalanced, resumable execution-time experiment over a pinned PG plan audit."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import time
from types import SimpleNamespace

from ..framework import pg_audit
from .runtime_plan import VerifiedEstimateDrift

STAGES = ("target", "changed", "remaining")
ARMS = ("baseline", "candidate")


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write_atomic(path, lines):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        out.writelines(line + "\n" for line in lines)
    os.replace(temp, path)


def load_inputs(audit_dir, request_path):
    if request_path is None:
        candidates = sorted((audit_dir / "requests").glob("*.json"))
        if len(candidates) != 1:
            raise ValueError("specify --request when the audit directory does not contain exactly one request")
        request_path = candidates[0]
    request = pg_audit._read(request_path)
    review = pg_audit.review(request, audit_dir, local_snapshot_id=request.get("local_plan_snapshot_id"))
    if review["status"] != "verified":
        raise ValueError("plan receipt failed validation: " + review["reason"])
    receipt_path = audit_dir / (pg_audit.digest(request) + ".json")
    receipt = pg_audit._read(receipt_path)
    if pg_audit.digest(receipt) != review["receipt_sha256"]:
        raise ValueError("reviewed receipt changed during input loading")
    return request_path, receipt_path, request, receipt, review


def make_cohort(receipt, target, counts, seed):
    cohorts = {stage: [] for stage in STAGES}
    for split, rows in receipt["rows"].items():
        for identifier, row in rows.items():
            plans = row["plans"]
            shapes = {arm: pg_audit.digest(pg_audit._physical(pg_audit._plan(plans[arm]["selected"]))) for arm in ARMS}
            changed = shapes["baseline"] != shapes["candidate"]
            stage = "target" if identifier == target and split == "golden" else "changed" if changed else "remaining"
            cohorts[stage].append(dict(split=split, id=identifier, stage=stage, changed=changed,
                                       measured_pairs=counts[stage], **{k + "_shape": v for k, v in shapes.items()}))
    if len(cohorts["target"]) != 1:
        raise ValueError("target identifier must occur in the golden split")
    result = []
    for stage in STAGES:
        def sort_key(row):
            return hashlib.sha256(encode([seed, row["split"], row["id"]]).encode()).digest()
        for index, row in enumerate(sorted(cohorts[stage], key=sort_key)):
            row["first_arm"] = ARMS[index % 2]
            result.append(row)
    return result


def scheduled_pairs(row):
    for pair in range(row["measured_pairs"] + 1):
        # The first measured order reverses the warmup. The next measured pair reverses again.
        first = ARMS.index(row["first_arm"]) ^ (pair % 2)
        yield pair, (ARMS[first], ARMS[1 - first])


class Journal:
    def __init__(self, directory, protocol, cohort, public_progress=None):
        self.directory = directory
        self.public_progress = public_progress
        self.active_stage = None
        self.deferred_queries = 0
        self.db = sqlite3.connect(directory / "observations.sqlite")
        self.db.executescript("""
            PRAGMA synchronous = FULL;
            CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pairs (
                attempt INTEGER PRIMARY KEY, split TEXT NOT NULL, query_id TEXT NOT NULL, pair INTEGER NOT NULL,
                state TEXT NOT NULL, started_utc TEXT NOT NULL, finished_utc TEXT, reason TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS finished_pair ON pairs(split,query_id,pair) WHERE state='complete';
            CREATE TABLE IF NOT EXISTS observations (
                attempt INTEGER NOT NULL REFERENCES pairs(attempt), position INTEGER NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(attempt,position));
        """)
        saved = self.db.execute("SELECT v FROM settings WHERE k='protocol'").fetchone()
        if saved and saved[0] != encode(protocol):
            self.db.close()
            raise ValueError("output directory belongs to a different receipt, timing protocol, or estimator")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO settings VALUES ('protocol',?)", (encode(protocol),))
            self.db.execute("UPDATE pairs SET state='interrupted',finished_utc=?,reason='previous process ended' "
                            "WHERE state='running'", (utc(),))
        self.cohort = cohort
        self.lookup = {(r["split"], r["id"]): r for r in cohort}
        self.finished = set(self.db.execute("SELECT split,query_id,pair FROM pairs WHERE state='complete'"))
        self.status_counts = Counter((obs["phase"], obs["status"]) for obs in
                                    (json.loads(body) for body, in self.db.execute("SELECT body FROM observations")))
        write_atomic(directory / "protocol.json", [encode(protocol)])
        write_atomic(directory / "cohort.jsonl", (encode(r) for r in cohort))

    def begin(self, row, pair):
        with self.db:
            return self.db.execute("INSERT INTO pairs(split,query_id,pair,state,started_utc) VALUES(?,?,?,'running',?)",
                                   (row["split"], row["id"], pair, utc())).lastrowid

    def record(self, attempt, position, data):
        with self.db:
            self.db.execute("INSERT INTO observations VALUES(?,?,?)", (attempt, position, encode(data)))
            if position == 2:
                self.db.execute("UPDATE pairs SET state='complete',finished_utc=? WHERE attempt=?", (utc(), attempt))
                self.finished.add((data["split"], data["id"], data["pair"]))
        self.status_counts[(data["phase"], data["status"])] += 1

    def bind_server(self, settings):
        bound = self.db.execute("SELECT v FROM settings WHERE k='server_settings'").fetchone()
        if bound and bound[0] != encode(settings):
            raise ValueError("live PostgreSQL settings changed since the previous measurement")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO settings VALUES('server_settings',?)", (encode(settings),))
        write_atomic(self.directory / "server_settings.json", [encode(settings)])

    def fail(self, attempt, exc):
        with self.db:
            self.db.execute("UPDATE pairs SET state='failed',finished_utc=?,reason=? WHERE attempt=?",
                            (utc(), type(exc).__name__ + ": " + str(exc)[:1000], attempt))

    def progress(self, state):
        done = Counter((self.lookup[(split, identifier)]["stage"], pair == 0) for split, identifier, pair in self.finished)
        planned = Counter()
        for row in self.cohort:
            planned[(row["stage"], True)] += 1
            planned[(row["stage"], False)] += row["measured_pairs"]
        by_stage = {stage: {phase: {"complete": done[(stage, warm)], "planned": planned[(stage, warm)]}
                            for phase, warm in (("warmup_pairs", True), ("measured_pairs", False))}
                    for stage in STAGES}
        result = {"state": state, "active_stage": self.active_stage if state == "running" else None,
                  "updated_utc": utc(), "stages": by_stage,
                  "deferred_preflight_queries_this_run": self.deferred_queries,
                  "attempt_status": dict(self.db.execute("SELECT state,count(*) FROM pairs GROUP BY state")),
                  "arm_observations": {phase: {key: self.status_counts[(phase,key)] for key in ("ok","timeout")}
                                       for phase in ("warmup","measure")}}
        write_atomic(self.directory / "progress.json", [encode(result)])
        if self.public_progress is not None:
            self.public_progress.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self.public_progress, [json.dumps(result, indent=2)])
        return result

    def export(self):
        def observations():
            for attempt, status, body in self.db.execute(
                    "SELECT p.attempt,p.state,o.body FROM pairs p JOIN observations o USING(attempt) "
                    "ORDER BY p.attempt,o.position"):
                yield encode({**json.loads(body), "attempt": attempt, "pair_status": status})
        write_atomic(self.directory / "observations.jsonl", observations())
        write_atomic(self.directory / "attempts.jsonl", (encode(dict(zip(
            ("attempt","split","id","pair","state","started_utc","finished_utc","reason"), values)))
            for values in self.db.execute("SELECT * FROM pairs ORDER BY attempt")))


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another benchmark is writing this output directory") from exc
        yield


def observe(engine, estimator, request_row, evidence, row, pair, position, arm, timeout, prepared):
    estimates = evidence["cards"][arm]
    observation = dict(split=row["split"], id=row["id"], stage=row["stage"], changed=row["changed"],
                       phase="warmup" if pair == 0 else "measure", pair=pair, position=position, arm=arm,
                       expected_shape_sha256=row[arm + "_shape"], started_utc=utc(), timeout_ms=timeout)
    before = time.perf_counter_ns()
    if estimator is not None:
        cards, metrics = estimator.estimate(row["split"], row["id"], arm)
        estimated_at = time.perf_counter_ns()
        if cards.keys() != estimates.keys() or not all(
                math.isfinite(x) and x >= 0 and math.isclose(x, estimates[k], rel_tol=0.0001, abs_tol=0.0001)
                for k, x in cards.items()):
            raise ValueError("online estimates differ from the selected arm's receipt")
        observation["estimator"] = metrics
        observation["estimator_wall_ms"] = (estimated_at - before) / 1e6
    else:
        cards = estimates
    truth = evidence["cards"]["truth"][evidence["cards"]["root_key"]]
    detail = dict(engine.run(request_row["sql"], cards, evidence["plans"][arm]["selected"],
                             timeout_ms=timeout, true_cardinality=truth, prepared=prepared))
    end = time.perf_counter_ns()
    received = detail.pop("result_received_perf_ns", None)
    if detail["status"] not in ("ok", "timeout"):
        raise ValueError("invalid runtime observation status")
    if received is not None and not (before <= received <= end):
        raise ValueError("runtime engine returned an invalid result-receipt clock")
    observation.update(detail)
    if estimator is not None:
        observation["online_elapsed_ms"] = ((received if received is not None else end) - before) / 1e6
        observation["online_elapsed_endpoint"] = "db_result" if received is not None else "engine_return"
    return observation


def _prepare_arms(engine, estimator, sql, evidence, split, identifier):
    tokens = {}
    for arm in ARMS:
        # Preflight uses the deterministic serving batch. Timed calls then
        # recompute the vector independently before sending it to PostgreSQL.
        cards = evidence["cards"][arm] if estimator is None else estimator.estimate(split, identifier, arm)[0]
        options = {"reference_cards": evidence["cards"][arm]} if estimator is not None else {}
        try:
            tokens[arm] = engine.prepare(sql, cards, evidence["plans"][arm]["selected"], **options)
        except ValueError as exc:
            message = f"preflight failed for {split}/{identifier}, arm={arm}: {exc}"
            if isinstance(exc, VerifiedEstimateDrift):
                raise VerifiedEstimateDrift(message) from exc
            raise ValueError(message) from exc
    return tokens


def run_schedule(journal, engine, estimator, request, receipt, stages, timeout, stopping, *,
                 defer_preflight_failures=False):
    active_stage = None
    journal.deferred_queries = 0
    for row in journal.cohort:
        if row["stage"] not in stages:
            continue
        split, identifier = row["split"], row["id"]
        request_row = request["rows"][split][identifier]
        evidence = receipt["rows"][split][identifier]
        tokens = {}
        for pair, order in scheduled_pairs(row):
            if (split, identifier, pair) in journal.finished:
                continue
            if stopping():
                return "paused"
            if active_stage != row["stage"]:
                if active_stage:
                    journal.export()
                active_stage = row["stage"]
                journal.active_stage = active_stage
                journal.progress("running")
                print(encode({"event": "stage_started", "stage": active_stage, "utc": utc()}), flush=True)
            attempt = journal.begin(row, pair)
            try:
                if not tokens:
                    try:
                        tokens = _prepare_arms(engine, estimator, request_row["sql"], evidence, split, identifier)
                    except VerifiedEstimateDrift as exc:
                        if not defer_preflight_failures:
                            raise
                        journal.fail(attempt, exc)
                        journal.deferred_queries += 1
                        journal.progress("running")
                        # No observations have been timed for this attempt.
                        # Leave every unfinished pair retriable on the next invocation.
                        break
                for pos, arm in enumerate(order, 1):
                    observation = observe(engine, estimator, request_row, evidence, row, pair, pos, arm,
                                          timeout, tokens[arm])
                    journal.record(attempt, pos, observation)
            except BaseException as exc:
                journal.fail(attempt, exc)
                raise
            journal.progress("running")
    return "preflight_pending" if journal.deferred_queries else "stage_complete"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-dir", required=True, type=Path)
    p.add_argument("--request", type=Path)
    p.add_argument("--snapshot-manifest", type=Path, default=os.environ.get("DOCTOR_RAW_MANIFEST"))
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    p.add_argument("--target", default="ft-12460")
    p.add_argument("--target-pairs", default=6, type=int)
    p.add_argument("--changed-pairs", default=3, type=int)
    p.add_argument("--remaining-pairs", default=1, type=int)
    p.add_argument("--timeout-ms", type=int, default=120000)
    p.add_argument("--max-seconds", type=float, help="pause between pairs once this invocation reaches its time budget")
    p.add_argument("--stop-file", type=Path, help="pause between pairs while this file exists; defaults to OUTPUT/STOP")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--public-progress", type=Path, help="write only aggregate coverage and censoring counts here")
    p.add_argument("--defer-preflight-failures", action="store_true",
                   help="leave verified online numeric discrepancies unmeasured and continue with other queries")
    p.add_argument("--estimator-mode", choices=("online", "receipt"), default="receipt")
    p.add_argument("--model", choices=("price", "mscn"), default="price", help="estimator used for online inference")
    for option in ("data-dir", "stats-dir", "checkpoint", "patches", "pg-cache"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--factorized-cache", type=Path, help="pinned local numeric projection for MSCN bitmaps")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    counts = {stage: getattr(args, stage + "_pairs") for stage in STAGES}
    if min(counts.values()) < 1 or args.timeout_ms <= 0 or args.threads < 1 or (args.max_seconds is not None and
            (not math.isfinite(args.max_seconds) or args.max_seconds <= 0)):
        p.error("pair counts, timeout, thread count and optional time budget must be positive")
    if args.snapshot_manifest is None:
        p.error("--snapshot-manifest or DOCTOR_RAW_MANIFEST must identify the frozen database export")
    if args.model == "mscn":
        if args.estimator_mode != "online" or args.stats_dir is not None or args.pg_cache is not None:
            p.error("--model mscn requires online estimation without --stats-dir or --pg-cache")
    elif args.factorized_cache is not None:
        p.error("--factorized-cache requires --model mscn")
    os.umask(0o077)
    request_path, receipt_path, request, receipt, review = load_inputs(args.audit_dir, args.request)
    if file_hash(args.snapshot_manifest) != receipt["snapshot_id"]:
        p.error("snapshot manifest differs from the plan receipt")
    cohort = make_cohort(receipt, args.target, counts, args.seed)
    protocol = dict(schema=1, workload="paired_runtime", receipt_sha256=review["receipt_sha256"],
                    snapshot_id=receipt["snapshot_id"], target=args.target, pairs=counts, warmup_pairs=1,
                    seed=args.seed, timeout_ms=args.timeout_ms, estimator_mode=args.estimator_mode,
                    cohort_sha256=pg_audit.digest(cohort))
    if args.estimator_mode == "online":
        names = ("data_dir", "checkpoint", "patches")
        names += ("factorized_cache",) if args.model == "mscn" else ("stats_dir", "pg_cache")
        est_args = {name: getattr(args, name) for name in names}
        if any(v is None for v in est_args.values()):
            p.error("online estimation requires " + ", ".join("--" + name.replace("_", "-") for name in names))
        protocol["estimator"] = {"threads": args.threads, "device": args.device, **{
            name + "_sha256": file_hash(est_args[name]) for name in ("checkpoint", "patches")}}
        if args.model == "mscn":
            protocol["estimator"].update(model="mscn", factorized_manifest_sha256=file_hash(args.factorized_cache / "manifest.json"))
        else:
            protocol["estimator"]["pg_cache_sha256"] = file_hash(args.pg_cache)
    config = SimpleNamespace(db_host=os.environ.get("PGHOST", "127.0.0.1"), db_port=int(os.environ.get("PGPORT", 5432)),
                             db_user=os.environ.get("PGUSER"), db_user_pwd=os.environ.get("PGPASSWORD", ""),
                             db=os.environ.get("PGDATABASE", "postgres"), timeout_ms=args.timeout_ms)
    stages = STAGES if args.stage == "all" else (args.stage,)
    stop_file = args.stop_file or args.output_dir / "STOP"
    interrupted = []
    def stop(signum, frame):
        interrupted.append(signum)
    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    deadline = None if args.max_seconds is None else time.monotonic() + args.max_seconds
    def stopping():
        return bool(interrupted) or stop_file.exists() or (deadline is not None and time.monotonic() >= deadline)
    try:
        with run_lock(args.output_dir):
            journal = Journal(args.output_dir, protocol, cohort, public_progress=args.public_progress)
            state = "failed"
            try:
                journal.progress("starting")
                if stopping():
                    state = "paused"
                else:
                    from .runtime_plan import RuntimePlan
                    estimator = None
                    if args.estimator_mode == "online":
                        from .runtime_estimation import RuntimeEstimator
                        load = RuntimeEstimator.from_mscn_files if args.model == "mscn" else RuntimeEstimator.from_files
                        estimator = load(request=request_path, receipt=receipt_path, **est_args,
                                         threads=args.threads, device=args.device)
                    with RuntimePlan(config, deployment=receipt["deployment"], snapshot_id=receipt["snapshot_id"],
                                     snapshot_manifest=args.snapshot_manifest) as engine:
                        journal.bind_server(engine.settings)
                        state = run_schedule(journal, engine, estimator, request, receipt, stages, args.timeout_ms,
                                             stopping, defer_preflight_failures=args.defer_preflight_failures)
                if state == "stage_complete" and len(journal.finished) == sum(1 + r["measured_pairs"] for r in cohort):
                    state = "complete"
            finally:
                journal.export()
                print(encode(journal.progress(state)), flush=True)
                journal.db.close()
    finally:
        for signum, handler in old.items():
            signal.signal(signum, handler)
    return 3 if state == "preflight_pending" else 0


if __name__ == "__main__":
    raise SystemExit(main())
