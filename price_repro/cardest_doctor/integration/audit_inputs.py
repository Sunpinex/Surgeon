"""Acquire complete local subquery-cardinality maps for PG 13.1 plan replay.

Use pg_audit --discover to obtain exact PilotScope keys. Run this module with
--request, --discovered, --stats, --baseline, --candidate-patches (or
--candidate-checkpoint), --snapshot, --cache, --output. PG environment
variables locate the planner database. Optionally set DOCTOR_TRUTH_DSN to an
immutable copy of the same data. Run pg_audit --subcards with the output.

Counts execute SQL on frozen data. PRICE inputs use PG's EXPLAIN SELECT 1
row estimate for each proper multi-table subquery. The separate plan judge
then uses EXPLAIN without executing the workload. Only aggregate counters
leave this module's command line; its input/output files are operator-private.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from cardest_doctor.datasets import query_keys
from cardest_doctor.experiment import freeze_id
from cardest_doctor.framework.pg_audit import _validated_request, _validated_vectors
from price.data import Example
from price.features import featurize
from price.sql import Predicate, Query, parse_sql


def parse_subquery(text, schema):
    # PilotScope prints comments with JoinRel aliases and occasionally SELECT 1.
    # All subsequent SQL execution is reconstructed from the supported parsed AST.
    text = re.sub(r"^((?:\s|/\*.*?\*/)*SELECT\s+)1(\s+FROM\b)", r"\g<1>*\2",
                  text, count=1, flags=re.I | re.S)
    return parse_sql(text, schema)


def _semantic_key(query):
    # PilotScope may propagate an equality predicate across joined key aliases.
    # In an inner equijoin the values in each equality class agree on every row.
    parent = {}
    def find(c):
        while c in parent:
            c = parent[c]
        return c
    for j in query.joins:
        a, b = sorted((find(j.left), find(j.right)), key=lambda c: (c.table, c.name))
        if a != b:
            parent[b] = a
    normalized = tuple(Predicate(find(p.column), p.op, p.value) for p in query.filters)
    return query_keys(Query(query.tables, query.joins, normalized))[0]


def _name(value):
    return '"' + value.replace('"', '""') + '"'


def _literal(value):
    if isinstance(value, str):
        # Executions explicitly set standard_conforming_strings=on.
        if "\x00" in value:
            raise ValueError("invalid PostgreSQL text literal")
        return "'" + value.replace("'", "''") + "'"
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite numeric literal")
    return str(value)


def _select(query, count):
    def col(c):
        return f"{_name(c.table)}.{_name(c.name)}"
    tables = ", ".join("public." + _name(t) for t in query.tables)
    conditions = [f"{col(j.left)} = {col(j.right)}" for j in query.joins]
    for p in query.filters:
        if p.op not in ("=", "<", ">", "<=", ">="):
            raise ValueError("unsupported comparison")
        conditions.append(f"{col(p.column)} {p.op} {_literal(p.value)}")
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return f"SELECT {'COUNT(*)' if count else '1'} FROM {tables}{where}"


class PostgreSQLInputs:
    """Two read-only connections. Counts may run on a separate immutable clone."""

    def __init__(self, planner, truth, *, timeout_ms=120_000):
        if type(timeout_ms) is not int or timeout_ms < 1:
            raise ValueError("timeout_ms must be a positive integer")
        self.planner, self.truth, self.timeout_ms = planner, truth, timeout_ms

    def _value(self, conn, statement):
        try:
            with conn.cursor() as cursor:
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cursor.execute("SELECT set_config('statement_timeout', %s, true)", (str(self.timeout_ms),))
                cursor.execute("SET LOCAL standard_conforming_strings = on")
                cursor.execute(statement)
                result, = cursor.fetchone()
            conn.commit()
            return result
        except BaseException:
            conn.rollback()
            raise

    def count(self, query):
        return self._value(self.truth, _select(query, True))

    def estimate(self, query):
        plan = self._value(self.planner, "EXPLAIN (FORMAT JSON) " + _select(query, False))
        plan = json.loads(plan) if isinstance(plan, str) else plan
        return plan[0]["Plan"]["Plan Rows"]

    def verify_planner(self):
        version = int(self._value(self.planner, "SELECT current_setting('server_version_num')"))
        if version != 130001:
            raise ValueError(f"expected PG 13.1 for model planner features, found server_version_num={version}")


def _connect(dsn):
    try:
        from psycopg import connect
    except ImportError:
        from psycopg2 import connect
    return connect(dsn)


@contextmanager
def postgres_inputs(*, timeout_ms=120_000):
    with closing(_connect(os.environ.get("DOCTOR_PLANNER_DSN", ""))) as planner:
        with closing(_connect(os.environ.get("DOCTOR_TRUTH_DSN", os.environ.get("DOCTOR_PLANNER_DSN", "")))) as truth:
            backend = PostgreSQLInputs(planner, truth, timeout_ms=timeout_ms)
            backend.verify_planner()
            yield backend


class TruthCache:
    """One committed SQLite record per successful observation, isolated by snapshot."""
    def __init__(self, path, snapshot_id):
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            raise ValueError("an immutable data snapshot ID is required")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_id = snapshot_id
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("""CREATE TABLE IF NOT EXISTS count_v1
            (snapshot TEXT, semantic_key TEXT, cardinality TEXT NOT NULL, provenance TEXT NOT NULL,
             PRIMARY KEY(snapshot,semantic_key))""")
        self.db.commit()

    def get(self, key):
        row = self.db.execute("SELECT cardinality FROM count_v1 WHERE snapshot=? AND semantic_key=?",
                              (self.snapshot_id, key)).fetchone()
        return int(row[0]) if row is not None else None

    def put(self, key, n, provenance):
        if type(n) is not int or n < 0:
            raise ValueError("true cardinality must be a nonnegative integer")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO count_v1 VALUES (?,?,?,?)",
                            (self.snapshot_id, key, str(n), provenance))
            if self.get(key) != n:
                raise ValueError("conflicting true counts for the same data snapshot and query")

    def close(self):
        self.db.close()


def filtered_cartesian_bound(query: Query, count: Callable[[Query], int]) -> int:
    """Count each locally filtered relation and multiply the remaining row counts."""
    bound = 1
    for table in query.tables:
        filters = tuple(predicate for predicate in query.filters if predicate.column.table == table)
        rows = count(Query((table,), (), filters))
        if type(rows) is not int or rows < 0:
            raise ValueError("filtered relation count must be a nonnegative integer")
        if rows == 0:
            return 0
        bound *= rows
    return bound


def snapshot_count(query: Query, *, cache: TruthCache, factorized=None, backend=None, counters=None) -> int:
    """Resolve one exact count from a cache or an authoritative snapshot source."""
    semantic = _semantic_key(query)
    truth = cache.get(semantic)
    if truth is not None:
        if counters is not None:
            counters["cached_counts"] += 1
        return truth
    if factorized is not None:
        try:
            truth = factorized.count(query)
        except NotImplementedError:
            pass
    if truth is None:
        if backend is None:
            raise ValueError("exact row count missing from the snapshot cache and projection")
        truth = backend.count(query)
        provenance, measurement = "SELECT COUNT(*)", "executed_counts"
    else:
        provenance, measurement = "exact-frequency-product", "factorized_counts"
    cache.put(semantic, truth, provenance)
    if counters is not None:
        counters[measurement] += 1
    return truth


class AuditInputSource:
    """Callable card_source for pg_audit.collect(), keyed by unmodified planner SQL."""
    def __init__(self, request, stats, baseline, candidate, backend, *, cache_path, snapshot_id,
                 factorized=None, local_plan_truth=False, schema=None, proper_encoder=None):
        _validated_request(request)
        self.local_snapshot_id = snapshot_id if local_plan_truth else None
        if local_plan_truth and not re.fullmatch(r"[0-9a-f]{64}", snapshot_id):
            raise ValueError("local plan truth requires an exact SHA-256 data manifest identity")
        if request.get("local_plan_snapshot_id") != self.local_snapshot_id:
            raise ValueError("request and operator differ on local-only plan truth or snapshot identity")
        if freeze_id(baseline) != request["baseline_id"] or freeze_id(candidate) != request["candidate_id"]:
            raise ValueError("loaded estimator differs from requested PG audit snapshot")
        if proper_encoder is None:
            if stats is None or schema is not None:
                raise ValueError("PRICE audit input requires its statistics")
            for estimator in (baseline, candidate):
                if estimator.model.config.bins != stats.bins:
                    raise ValueError("PRICE checkpoint and statistics bins differ")
            schema = stats.schema
        elif not callable(proper_encoder) or schema is None or stats is not None:
            raise ValueError("custom audit input requires its schema and an encoder in place of PRICE statistics")
        self.request, self.stats, self.schema = request, stats, schema
        self.proper_encoder = proper_encoder
        self.models = {"baseline": baseline, "candidate": candidate}
        self.filtered_guard = any(
            patch["kind"] == "filtered_cartesian"
            for estimator in self.models.values() for patch in estimator.export_patches()
        )
        if self.filtered_guard and proper_encoder is not None:
            raise ValueError("filtered Cartesian guard requires audit inputs with a certified bound")
        self.backend = backend
        self.cache = TruthCache(cache_path, snapshot_id)
        self.counters = Counter()
        self.count = partial(snapshot_count, cache=self.cache, factorized=factorized,
                             backend=backend, counters=self.counters)

    def close(self):
        self.cache.close()

    def import_verified(self, file, expected_sha256):
        """Optional trusted {schema,snapshot_id,rows:[{sql,truth}]} measurement file."""
        raw = Path(file).read_bytes()
        if sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("imported truth file differs from its trusted SHA-256 pin")
        data = json.loads(raw)
        if data.get("schema") != 1 or data.get("snapshot_id") != self.cache.snapshot_id:
            raise ValueError("truth file and target frozen data snapshot differ")
        for record in data["rows"]:
            key = _semantic_key(parse_subquery(record["sql"], self.schema))
            self.cache.put(key, record["truth"], "import:" + expected_sha256)
            self.counters["imported_rows"] += 1

    def _proper_example(self, query, bound):
        if self.proper_encoder is not None:
            return self.proper_encoder(query)
        pg = self.backend.estimate(query)
        if not isinstance(pg, (int, float)) or not math.isfinite(pg) or pg < 0:
            raise ValueError("invalid PG EXPLAIN Plan Rows")
        self.counters["pg_explains"] += 1
        return Example(featurize(self.stats, query, artifact_compat=True), pg, filtered_cartesian_bound=bound)

    def __call__(self, split, identifier, keys):
        row = self.request["rows"][split][identifier]
        parsed = {k: parse_subquery(k, self.schema) for k in keys}
        semantics = {k: _semantic_key(q) for k, q in parsed.items()}
        parent = parse_subquery(row["sql"], self.schema)
        root_id = _semantic_key(parent)
        roots = [k for k, fingerprint in semantics.items() if fingerprint == root_id]
        if len(roots) != 1 or len(parsed) != len(keys):
            raise ValueError("planner enumeration requires one unambiguous semantic root and unique raw keys")
        root, = roots
        cards = {"root_key": root, "truth": {}, "baseline": {}, "candidate": {}}
        if self.filtered_guard:
            cards["filtered_cartesian_bounds"] = {}
        examples, to_predict = [], []
        for key, q in parsed.items():
            truth = self.count(q)
            cards["truth"][key] = truth
            bound = None
            if self.filtered_guard and (key == root or len(q.tables) > 1):
                # Root inference uses the original workload predicates. Planner
                # keys may move equal-key predicates to a different relation.
                bound = filtered_cartesian_bound(parent if key == root else q, self.count)
                if truth > bound:
                    raise ValueError("measured row count exceeds its filtered Cartesian bound")
                cards["filtered_cartesian_bounds"][key] = bound
            if key == root:
                if self.local_snapshot_id is not None:
                    cards["local_plan_truth"] = {"snapshot_id": self.local_snapshot_id,
                        "reference_root_truth": row["truth"], "measured_root_truth": truth}
                    if truth != row["truth"]:
                        self.counters["root_label_differences"] += 1
                elif truth != row["truth"]:
                    raise ValueError("measured root COUNT conflicts with the bound workload label; check snapshot")
                # Batch-level original outputs are the exact values frozen in the request.
                for which in self.models:
                    cards[which][key] = row[which]
                self.counters["bound_roots"] += 1
            elif len(q.tables) == 1:
                for which in self.models:
                    cards[which][key] = truth
                self.counters["single_table_shared_truth"] += 1
            else:
                examples.append(self._proper_example(q, bound))
                to_predict.append(key)
        if to_predict:
            for which, model in self.models.items():
                values = model.predict(examples, return_raw_log=False)
                if len(values) != len(to_predict):
                    raise ValueError("estimator returned incorrect number of rows")
                cards[which].update(zip(to_predict, map(float, values)))
        _validated_vectors(cards, list(keys), row, local_snapshot_id=self.local_snapshot_id)
        return cards


class StandaloneInputs:
    """Run scalar queries in a dedicated idle local cluster clone without sockets.

    The PG backend may recover/update cluster control files even with a read-only
    transaction. Never point this mode at the source or at a running cluster.
    """
    def __init__(self, postgres, clone, database, timeout_ms):
        self.postgres, self.clone, self.database = str(postgres), Path(clone), database
        if not (self.clone / "PG_VERSION").is_file() or (self.clone / "postmaster.pid").exists():
            raise ValueError("standalone input requires an initialized, idle cloned cluster")
        if not database or database.startswith("-") or type(timeout_ms) is not int or timeout_ms < 1:
            raise ValueError("invalid standalone database or timeout")
        self.timeout_ms = timeout_ms

    def _scalar(self, statement, *, plan_rows=False):
        import subprocess
        # A DO block only reads a single PG result. Delimiters are escaped via SQL standard
        # literals, not dollar-quoted $$, so workloads may themselves contain '$$'.
        column = "(v->0->'Plan'->>'Plan Rows')::bigint" if plan_rows else "v"
        typ = "json" if plan_rows else "bigint"
        body = (f"DECLARE v {typ}; BEGIN EXECUTE {_literal(statement)} INTO STRICT v; "
                f"RAISE NOTICE 'doctor-input: %', {column}; END")
        script = "\n".join(("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;",
                            "SET LOCAL standard_conforming_strings=on;",
                            "SET LOCAL log_min_messages=notice;",
                            f"DO LANGUAGE plpgsql {_literal(body)};", "COMMIT;", ""))
        p = subprocess.run(
            [self.postgres, "--single", "-D", str(self.clone.resolve()), "-c", "dynamic_shared_memory_type=mmap",
             "-c", "default_transaction_read_only=on", "-c", "standard_conforming_strings=on",
             "-c", f"statement_timeout={self.timeout_ms}", self.database],
            input=script, capture_output=True, text=True)
        observed = p.stderr + "\n" + p.stdout
        values = re.findall(r"\bNOTICE:\s+doctor-input:\s+(\d+)\b", observed)
        if p.returncode or re.search(r"\b(?:ERROR|FATAL|PANIC):", observed) or len(values) != 1:
            raise RuntimeError("standalone PostgreSQL scalar failed or timed out; successful counts are cached")
        return int(values[0])

    def count(self, query):
        return self._scalar(_select(query, True))

    def estimate(self, query):
        return self._scalar("EXPLAIN (FORMAT JSON) " + _select(query, False), plan_rows=True)

    def verify_planner(self):
        if self._scalar("SELECT current_setting('server_version_num')::bigint") != 130001:
            raise ValueError("planner features require the PG 13.1 planner clone")


def _driver(args):
    from contextlib import ExitStack
    from cardest_doctor.adapters.price_adapter import PRICEAdapter
    from cardest_doctor.framework.pg_audit import _read, _atomic_json
    from price.features import DatabaseStats
    from price.engine import load_checkpoint
    import torch

    torch.set_num_threads(args.threads)
    request, discovered = _read(args.request), _read(args.discovered)
    _validated_request(request)
    if set(discovered) != set(request["rows"]) or any(
        set(discovered[s]) != set(request["rows"][s]) for s in discovered
    ):
        raise ValueError("discovery does not cover the requested split identities")
    baseline = PRICEAdapter(load_checkpoint(args.baseline), device=args.device, batch_size=args.batch_size)
    candidate = PRICEAdapter(load_checkpoint(args.candidate_checkpoint or args.baseline),
                             device=args.device, batch_size=args.batch_size)
    if args.candidate_patches:
        for spec in _read(args.candidate_patches):
            candidate.apply_patch(spec)
    stats = (DatabaseStats.from_official(args.stats, bins=baseline.model.config.bins)
             if args.stats.is_dir() else DatabaseStats.load(args.stats))
    with ExitStack() as stack:
        if args.planner_clone:
            planner = StandaloneInputs(args.planner_postgres, args.planner_clone, args.database, args.timeout_ms)
            planner.verify_planner()
        else:
            conn = stack.enter_context(closing(_connect(os.environ.get("DOCTOR_PLANNER_DSN", ""))))
            planner = PostgreSQLInputs(conn, conn, timeout_ms=args.timeout_ms)
            planner.verify_planner()
        if args.truth_clone:
            truth = StandaloneInputs(args.truth_postgres, args.truth_clone, args.database, args.timeout_ms)
        elif "DOCTOR_TRUTH_DSN" in os.environ:
            conn = stack.enter_context(closing(_connect(os.environ["DOCTOR_TRUTH_DSN"])))
            truth = PostgreSQLInputs(conn, conn, timeout_ms=args.timeout_ms)
        else:
            truth = planner

        class Inputs:
            count = staticmethod(truth.count)
            estimate = staticmethod(planner.estimate)

        fast_counter = None
        if args.factorized_cache:
            from .factorized import MovieJoinCounter
            fast_counter = MovieJoinCounter.from_cache(args.factorized_cache, snapshot_id=args.snapshot)
        source = stack.enter_context(closing(AuditInputSource(request, stats, baseline, candidate, Inputs(),
                             cache_path=args.cache, snapshot_id=args.snapshot, factorized=fast_counter,
                             local_plan_truth=args.allow_local_plan_truth)))
        if args.verified_truth:
            source.import_verified(args.verified_truth, args.truth_sha256)
        out = {}
        for split, rows in discovered.items():
            out[split] = {identifier: source(split, identifier, keys) for identifier, keys in rows.items()}
        _atomic_json(args.output, out)
        return dict(source.counters)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("request", "discovered", "stats", "baseline", "cache", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidate-patches", type=Path, help="frozen list of applied repair specs")
    mode.add_argument("--candidate-checkpoint", type=Path, help="a separate full model checkpoint")
    p.add_argument("--snapshot", required=True, help="immutable data snapshot identity shared with the collector")
    p.add_argument("--allow-local-plan-truth", action="store_true",
                   help="local-only P-error on the exact SHA256 snapshot bound into the request")
    p.add_argument("--factorized-cache", type=Path, help="snapshot-verified JOB projection for exact counts")
    p.add_argument("--timeout-ms", type=int, default=120000, help="server-enforced timeout per statement")
    p.add_argument("--verified-truth", type=Path, help="operator-verified, snapshot-bound counts (optional)")
    p.add_argument("--truth-sha256", help="trusted SHA256 of the entire supplied truth file")
    p.add_argument("--planner-clone", type=Path, help="idle dedicated PG 13.1 clone for standalone planner mode")
    p.add_argument("--planner-postgres", default="postgres")
    p.add_argument("--truth-clone", type=Path, help="idle dedicated cluster clone for standalone true counts")
    p.add_argument("--truth-postgres", default="postgres")
    p.add_argument("--database", default="imdb", help="DB name for standalone mode")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if bool(args.verified_truth) != bool(args.truth_sha256):
        p.error("--verified-truth and its trusted --truth-sha256 must be supplied together")
    if args.timeout_ms < 1 or args.threads < 1 or args.batch_size < 1:
        p.error("timeout, threads and batch size must be positive")
    # SQLite files may contain workload-specific counts even though keys are hashes.
    previous = os.umask(0o077)
    try:
        print(json.dumps({"completed": True, "measurements": _driver(args)}, allow_nan=False))
    finally:
        os.umask(previous)


if __name__ == "__main__":
    main()
