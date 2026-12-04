#!/usr/bin/env python3
"""Select the Baseball A formal standalone audit cohort before plan replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from cardest_doctor.framework.pg_audit import METHOD_V5, _atomic_json, native_replay_method
from cardest_doctor.framework.pilot_client import PilotClient
from cardest_doctor.integration.audit_inputs import _semantic_key, parse_subquery
from cardest_doctor.integration.live_audit import local_live_inputs
from price.sql import QueryError, parse_sql
from tools.wsp_pg_batch import _load_items
from tools.wsp_pg_engineering_items import COMPLETE, SingletonEstimateError, _prediction, _write_items
from wsp_card.core.pg_judge import AuditItem, _prepare
from wsp_card.core.subquery_data import render_count_sql


EXPECTED = 600
OUTPUT = "formal-baseball-A-val-subquery-600"
ROOT_OUTPUT = "formal-baseball-A-val-root-600"


def _readonly(path):
    uri = path.resolve(strict=True).as_uri() + "?mode=ro"
    return closing(sqlite3.connect(uri, uri=True, timeout=5.0))


class OfflineLabels:
    def __init__(self, source):
        self.exact = {}
        self.semantic = {}
        self.children = defaultdict(list)
        for uid, sql, label in source.execute(
                "SELECT uid,sql,published_truth FROM roots WHERE region='A' AND status='complete'"):
            self._include(sql, label)
            self.children[uid] = []
        for uid, sql, label in source.execute(
                "SELECT r.uid,q.sql,q.truth FROM roots r "
                "JOIN subqueries s ON s.root_uid=r.uid JOIN queries q ON q.sql=s.sql "
                "WHERE r.region='A' AND r.status='complete' ORDER BY r.rowid,s.position"):
            self._include(sql, label)
            self.children[uid].append(sql)

    def _include(self, sql, label):
        if not isinstance(label, int) or label < 0 or self.exact.setdefault(sql, label) != label:
            raise ValueError("inconsistent Baseball A offline label")

    def get(self, sql):
        if sql in self.exact:
            return self.exact[sql]
        if not self.semantic:
            for statement, label in self.exact.items():
                key = _semantic_key(parse_sql(statement))
                if self.semantic.setdefault(key, label) != label:
                    raise ValueError("equivalent Baseball A queries disagree on offline truth")
        key = _semantic_key(parse_sql(sql))
        if key not in self.semantic:
            raise LookupError("no exact label for a native key in Baseball A")
        return self.semantic[key]


def _offline_verified_prediction(journal, labels):
    prepared_cache, vectors = {}, {}

    def prediction(sql):
        if sql not in vectors:
            row = _prediction(journal, prepared_cache, sql, singleton_policy="pg")
            if row[0] != labels.get(sql):
                raise ValueError("prepared cardinality disagrees with Baseball A offline truth")
            vectors[sql] = row
        return vectors[sql]

    return prediction


def _audit_item(uid, kind, sql, root_key, cards, counts):
    truth = {key: value[0] for key, value in cards.items()}
    estimates = {key: value[1] for key, value in cards.items()}
    bounds = {key: value[2] for key, value in cards.items()}
    item = AuditItem(uid, "val_judge", kind, sql, root_key, truth, estimates, estimates, bounds)
    _prepare(item)
    counts["selected"] += 1
    counts["offline_truth_bindings"] += len(cards)
    counts["shared_pg_singleton_bindings"] += sum(value[3] for value in cards.values())
    counts["raw_price_join_bindings"] += sum(not value[3] for value in cards.values())
    return item


def _cohort(journal, labels, client):
    prediction = _offline_verified_prediction(journal, labels)
    selected, parent_queries = set(), set()
    items, counts = [], Counter()
    parents = journal.execute(
        "SELECT uid,sql,status,root_key,native_json,logical_json FROM roots WHERE region='A' ORDER BY rowid")
    for uid, parent_sql, status, root_key, native_json, logical_json in parents:
        counts["considered_parents"] += 1
        if status not in COMPLETE or not native_json or not logical_json:
            counts["incomplete_parents"] += 1
            continue
        native, logical = json.loads(native_json), json.loads(logical_json)
        if native.get(root_key) != parent_sql or logical != labels.children.get(uid):
            raise ValueError("prepared parent projections differ from the Baseball A offline journal")
        parent = parse_sql(parent_sql)
        parent_key = _semantic_key(parent)
        if parent_key in parent_queries:
            counts["duplicate_semantic_parents"] += 1
            continue
        try:
            for sql in set(native.values()).union(logical):
                prediction(sql)
        except (ArithmeticError, LookupError, SingletonEstimateError):
            counts["ineligible_parent_vectors"] += 1
            continue
        candidates = [(parse_sql(sql), sql) for sql in logical]
        candidates = sorted((pair for pair in candidates if 2 <= len(pair[0].tables) < len(parent.tables)),
                            key=lambda pair: (-len(pair[0].tables), pair[1]))
        for child, sql in candidates:
            child_key = _semantic_key(child)
            if child_key in selected:
                counts["duplicate_semantic_children"] += 1
                continue
            counts["candidate_children"] += 1
            card, root = {}, []
            try:
                for key in client.discover(sql):
                    planner_query = parse_subquery(key, None)
                    if _semantic_key(planner_query) == child_key:
                        root.append(key)
                        card[key] = prediction(sql)
                    else:
                        card[key] = prediction(render_count_sql(planner_query))
            except (ArithmeticError, LookupError, QueryError, SingletonEstimateError):
                counts["ineligible_standalone_vectors"] += 1
                continue
            if len(root) != 1:
                counts["ambiguous_standalone_roots"] += 1
                continue
            items.append(_audit_item(uid, "subquery", sql, root[0], card, counts))
            selected.add(child_key)
            parent_queries.add(parent_key)
            counts[f"selected_width_{len(child.tables)}"] += 1
            break
        if len(items) == EXPECTED:
            break
    return items, counts


def _parent_items(journal, labels, binding, pg):
    standalone = json.loads((pg / f"{OUTPUT}-export.json").read_bytes())
    children, fingerprint = _load_items(pg / f"{OUTPUT}-items.jsonl", expected_calls=EXPECTED, engineering=False)
    ids = (pg / f"{OUTPUT}-parent-ids.json").read_bytes()
    if (standalone["status"] != "ready" or standalone["binding"] != binding
            or standalone["items_sha256"] != fingerprint
            or standalone["parent_ids_sha256"] != sha256(ids).hexdigest()
            or json.loads(ids) != [item.uid for item in children]
            or any(item.kind != "subquery" for item in children)):
        raise ValueError("prepared parent export is not bound to the ordered standalone cohort")
    prediction = _offline_verified_prediction(journal, labels)
    items, counts = [], Counter()
    for child in children:
        sql, status, root_key, native_json, logical_json = journal.execute(
            "SELECT sql,status,root_key,native_json,logical_json FROM roots WHERE region='A' AND uid=?",
            (child.uid,)).fetchone()
        native, logical = json.loads(native_json), json.loads(logical_json)
        if (status not in COMPLETE or native.get(root_key) != sql
                or logical != labels.children.get(child.uid) or child.sql not in logical):
            raise ValueError("a standalone item lost its eligible Baseball A parent")
        cards = {key: prediction(statement) for key, statement in native.items()}
        items.append(_audit_item(child.uid, "root", sql, root_key, cards, counts))
        counts[f"selected_width_{len(parse_sql(sql).tables)}"] += 1
    receipt = {"schema": 1, "database": "baseball", "region": "A", "status": "ready",
               "split": "val_judge", "kind": "root", "expected_calls": EXPECTED,
               "binding": binding, "deployment": standalone["deployment"], "counts": dict(counts),
               "singleton_policy": standalone["singleton_policy"], "join_policy": standalone["join_policy"],
               "truth": standalone["truth"], "parent_ids_sha256": standalone["parent_ids_sha256"],
               "linked_standalone_items_sha256": fingerprint}
    receipt["items_sha256"] = _write_items(pg / f"{ROOT_OUTPUT}-items.jsonl", items)
    _atomic_json(pg / f"{ROOT_OUTPUT}-export.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--parent-roots-only", action="store_true",
                        help="offline export of the exact existing val_judge parent cohort")
    args = parser.parse_args()
    os.umask(0o077)
    day1, runtime = args.day1.resolve(strict=True), args.runtime.resolve(strict=True)
    archive = day1 / "truth-sports"
    pg = day1 / "pg"
    if not args.parent_roots_only:
        if os.environ.get("PGDATABASE") != "baseball":
            parser.error("the formal cohort requires the Baseball database")
        if Path(os.environ.get("DOCTOR_PG_ENGINE_MANIFEST", "")).resolve() != runtime / "replay-engine.json":
            parser.error("the audit requires the isolated V5 runtime manifest")

    with _readonly(archive / "baseball.sqlite") as source, _readonly(archive / "baseball-prepared.sqlite") as journal:
        source.execute("BEGIN")
        journal.execute("BEGIN")
        (source_row,), = source.execute("SELECT value FROM binding").fetchall()
        (prepared_row,), = journal.execute("SELECT value FROM binding").fetchall()
        binding = json.loads(prepared_row)
        snapshot = sha256((pg / "baseball-manifest.json").read_bytes()).hexdigest()
        if (binding["source"] != json.loads(source_row) or binding["source"]["database"] != "baseball"
                or binding["planner_snapshot_sha256"] != snapshot):
            raise ValueError("prepared journal differs from the official Baseball snapshot and offline labels")
        labels = OfflineLabels(source)
        if args.parent_roots_only:
            _parent_items(journal, labels, binding, pg)
            print(json.dumps({"status": "ready", "selected": EXPECTED}, sort_keys=True))
            return
        with local_live_inputs(timeout_ms=4500) as (config, _), closing(PilotClient(config)) as client:
            client.cursor.execute("SHOW data_directory")
            cluster, = client.cursor.fetchone()
            if Path(cluster).resolve() != runtime / "data" or native_replay_method(client.deployment) != METHOD_V5:
                raise ValueError("use the verified V5 Baseball clone for live standalone discovery")
            items, counts = _cohort(journal, labels, client)
            deployment = client.deployment

    status = "ready" if len(items) == EXPECTED else "insufficient_eligible_parents"
    receipt = {"schema": 1, "database": "baseball", "region": "A", "status": status,
               "split": "val_judge", "kind": "subquery", "expected_calls": EXPECTED,
               "binding": binding, "deployment": deployment, "counts": dict(counts),
               "singleton_policy": "shared PostgreSQL Plan Rows on both estimate arms",
               "join_policy": "raw PRICE estimates on both estimate arms",
               "truth": "exact offline Baseball A label on every native key",
               "selection_order": "prepared A parent order, widest proper child first, SQL tie break"}
    if status == "ready":
        ids = pg / f"{OUTPUT}-parent-ids.json"
        _atomic_json(ids, [item.uid for item in items])
        receipt["parent_ids_sha256"] = sha256(ids.read_bytes()).hexdigest()
        receipt["items_sha256"] = _write_items(pg / f"{OUTPUT}-items.jsonl", items)
    _atomic_json(pg / f"{OUTPUT}-export.json", receipt)
    print(json.dumps({"status": status, "selected": len(items)}, sort_keys=True))
    if status != "ready":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
