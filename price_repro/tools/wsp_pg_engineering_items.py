#!/usr/bin/env python3
"""Export development roots for a non-formal WSP PostgreSQL timing exercise."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from cardest_doctor.framework.pg_audit import _atomic_json
from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from cardest_doctor.integration.live_audit import local_live_inputs
from price.sql import QueryError, parse_sql
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.core.subquery_data import render_count_sql


# These are the explicitly allowed development regions for this engineering run.
DEVELOPMENT = {"baseball": {"A"}, "hockey": {"region", "golden_structural_upper"}}
COMPLETE = ("prepared", "native_numeric_rejected", "logical_numeric_rejected")


class SingletonEstimateError(ValueError):
    """A proposed PG base-table estimate violates the existing numeric gate."""


def _prediction(journal, cache, statement, singleton_policy="truth"):
    cache_key = (singleton_policy, statement)
    if cache_key not in cache:
        row = journal.execute("SELECT truth,pg_rows,prediction,upper_bound,numeric_ok FROM predictions WHERE sql=?",
                              (statement,)).fetchone()
        if row is None:
            raise LookupError("missing prepared estimate")
        truth, pg_rows, estimate, bound_text, numeric_ok = row
        bound = int(bound_text)
        if type(truth) is not int or not 0 <= truth <= bound:
            raise ValueError("offline truth falls outside the prepared bound")
        single = len(parse_sql(statement).tables) == 1
        valid_estimate = math.isfinite(estimate) and 0 <= estimate <= bound
        if numeric_ok not in (0, 1) or bool(numeric_ok) != valid_estimate:
            raise ValueError("prepared numeric flag contradicts its bound")
        if not single and not valid_estimate:
            raise ArithmeticError("multi-table estimate violates its original bound")
        if single and singleton_policy == "pg":
            if type(pg_rows) is not int or not 0 <= pg_rows <= bound:
                raise SingletonEstimateError("PG base-table estimate is outside its certified bound")
            estimate = pg_rows
        elif single:
            estimate = truth
        cache[cache_key] = (truth, estimate, bound, single, valid_estimate)
    return cache[cache_key]


def _items(path, region, expected, singleton_policy="truth"):
    uri = path.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as journal:
        journal.execute("BEGIN")
        binding_row, = journal.execute("SELECT value FROM binding").fetchall()
        binding = json.loads(binding_row[0])
        database = binding["source"]["database"]
        if region not in DEVELOPMENT.get(database, ()):
            raise ValueError("requested region is outside the engineering scope")
        cache, counts = {}, Counter()
        output = []
        rows = journal.execute("SELECT uid,sql,status,root_key,native_json,logical_json "
                               "FROM roots WHERE region=? ORDER BY rowid", (region,))
        for uid, statement, status, root_key, native_json, logical_json in rows:
            counts["considered"] += 1
            if status not in COMPLETE or not root_key or not native_json or not logical_json:
                counts["incomplete_preparation"] += 1
                continue
            native, logical = json.loads(native_json), json.loads(logical_json)
            if not isinstance(native, dict) or not isinstance(logical, list) or native.get(root_key) != statement:
                raise ValueError("prepared root does not identify its source statement")
            truth, estimates, bounds = {}, {}, {}
            singleton_references, original_singleton_violations = 0, 0
            try:
                for key, subquery in native.items():
                    actual, estimate, bound, single, originally_valid = _prediction(journal, cache, subquery, singleton_policy)
                    truth[key], estimates[key], bounds[key] = actual, estimate, bound
                    singleton_references += int(single)
                    original_singleton_violations += int(single and not originally_valid)
                for subquery in logical:
                    _prediction(journal, cache, subquery, singleton_policy)
            except ArithmeticError:
                counts["multi_table_bound_rejected"] += 1
                continue
            except SingletonEstimateError:
                counts["singleton_bound_rejected"] += 1
                continue
            item = AuditItem(uid, "support", "root", statement, root_key, truth, estimates, estimates, bounds)
            _prepare(item)
            output.append(item)
            counts["selected"] += 1
            counts["native_singleton_references_using_pg_rows" if singleton_policy == "pg"
                   else "native_singleton_references_using_exact_truth"] += singleton_references
            counts["selected_native_singleton_references_originally_out_of_bounds"] += original_singleton_violations
            if len(output) == expected:
                break
    return binding, output, counts


def _write_items(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256()
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for item in items:
                line = (json.dumps(asdict(item), ensure_ascii=False, allow_nan=False,
                                   separators=(",", ":")) + "\n").encode("utf-8")
                fingerprint.update(line)
                stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return fingerprint.hexdigest()


def _standalone_items(path, region, expected, singleton_policy="truth"):
    uri = path.resolve(strict=True).as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as journal:
        journal.execute('BEGIN')
        binding = json.loads(journal.execute('SELECT value FROM binding').fetchone()[0])
        database = binding['source']['database']
        if database != os.environ.get('PGDATABASE') or region not in DEVELOPMENT.get(database, ()):
            raise ValueError('standalone export requires the matching local development database')
        cache, counts, output, chosen = {}, Counter(), [], set()
        candidates = journal.execute('SELECT uid,sql,logical_json FROM roots WHERE region=? '
                                     'AND logical_json IS NOT NULL ORDER BY rowid', (region,))
        with local_live_inputs(timeout_ms=4500) as (config, _), closing(PilotClient(config)) as client:
            for uid, parent, logical_json in candidates:
                choices = [(parse_sql(child), child) for child in json.loads(logical_json)]
                parent_width = len(parse_sql(parent).tables)
                proper = sorted(((query, child) for query, child in choices if 2 <= len(query.tables) < parent_width),
                                key=lambda pair: (-len(pair[0].tables), pair[1]))
                for query, child in proper:
                    semantic = _semantic_key(query)
                    if semantic in chosen:
                        continue
                    counts['considered_subqueries'] += 1
                    try:
                        native = {}
                        roots = []
                        for key in client.discover(child):
                            native_query = parse_subquery(key, None)
                            if _semantic_key(native_query) == semantic:
                                roots.append(key)
                                prepared = child
                            else:
                                prepared = render_count_sql(native_query)
                            native[key] = _prediction(journal, cache, prepared, singleton_policy)
                        if len(roots) != 1:
                            raise QueryError('ambiguous standalone native root')
                    except (ArithmeticError, LookupError, QueryError, SingletonEstimateError):
                        counts['native_vectors_unavailable'] += 1
                        continue
                    truth = {key: c[0] for key, c in native.items()}
                    estimates = {key: c[1] for key, c in native.items()}
                    bounds = {key: c[2] for key, c in native.items()}
                    item = AuditItem(uid, 'support', 'subquery', child, roots[0], truth, estimates, estimates, bounds)
                    _prepare(item)
                    output.append(item)
                    chosen.add(semantic)
                    counts['selected'] += 1
                    counts[f'selected_width_{len(query.tables)}'] += 1
                    counts['native_singleton_references_using_pg_rows' if singleton_policy == 'pg'
                           else 'native_singleton_references_using_exact_truth'] += sum(c[3] for c in native.values())
                    counts['selected_native_singleton_references_originally_out_of_bounds'] += sum(c[3] and not c[4] for c in native.values())
                    break
                if len(output) == expected:
                    break
    return binding, output, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expected-calls", type=int, default=600)
    parser.add_argument('--standalone', action='store_true', help='audit one distinct proper subquery per development parent')
    parser.add_argument('--singleton-policy', choices=('truth', 'pg'), default='truth',
                        help='shared estimate for base scans in the engineering exercise')
    args = parser.parse_args()
    if args.expected_calls < 1 or len({path.resolve() for path in (args.prepared, args.items, args.receipt)}) != 3:
        parser.error("expected calls must be positive and input/output paths must be distinct")
    os.umask(0o077)
    export = _standalone_items if args.standalone else _items
    binding, items, counts = export(args.prepared, args.region, args.expected_calls, args.singleton_policy)
    item_scope = 'standalone proper subquery plans' if args.standalone else 'parent query plans with native subquery vectors'
    receipt = {"schema": 1, "status": "insufficient_prepared_development_items", "scope": "engineering_only",
               "item_scope": item_scope,
               "split": "support", "region": args.region, "expected_calls": args.expected_calls,
               "binding": binding, "counts": dict(counts),
               "singleton_policy": ("shared PostgreSQL Plan Rows on both estimate arms" if args.singleton_policy == 'pg'
                                    else "exact shared truth on both estimate arms for the engineering exercise")}
    if len(items) == args.expected_calls:
        receipt.update(status="ready", items_sha256=_write_items(args.items, items))
    _atomic_json(args.receipt, receipt)
    print(json.dumps({"status": receipt["status"], "selected": len(items)}, ensure_ascii=False))
    if receipt["status"] != "ready":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
