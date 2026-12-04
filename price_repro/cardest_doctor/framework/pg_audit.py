"""PG 13.1 fixed-plan true-cardinality audit and optional PilotScope collector.

From the extracted project root, a trusted operator can run::

    python -m cardest_doctor.framework.pg_audit --request local-request.json \
        --subcards local-subcards.json --audit-dir private/audits --snapshot imdb-immutable-v1

Use PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD for the PilotScope-patched
PG 13.1 instance and the default loopback-only native anchor client. Install a psycopg driver;
--client sdk is available for subquery discovery only. Authoritative v3 and later
receipts use the native cost-preserving client. Run against a frozen database with fixed
statistics and planner settings. The request comes from Judge.audit_request().
--discover writes the exact SQL keys exposed by PilotScope without executing
COUNT queries. Supply the measured truth and the predictions of the identified
model snapshots for *every* key to --subcards. The JSON structure is
{split: {id: {root_key: SQL, truth: {SQL: count}, baseline: {...}, candidate: {...}}}}.
Single-table keys may use measured truth for both predictors (PRICE convention).

The configured audit directory is a trust boundary. Only the operator running
the collector may write it. Hashes bind and detect corruption, not authorship.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing, nullcontext
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from .parallel_finalize_replay import (
    FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_WITNESS, FINALIZE_TOP_HASH_WITNESS,
    FINALIZE_WORKER_CAP_WITNESS, MERGE_MATERIAL_WITNESS, finalize_has_top_hash, finalize_workers,
)
from .parallel_outer_gather_replay import (
    OUTER_GATHER_REPLAY_PIN, OUTER_GATHER_REPLAY_WITNESS, outer_gather_replay_selector,
)
from .parameterized_replay import INDEX_REPLAY_PIN, INDEX_REPLAY_WITNESS, valid_index_replay_witness


METHOD = "pilotscope-push-card/fixed-physical-plan-true-card-cost-preserving-v3"
METHOD_V4 = "pilotscope-push-card/fixed-physical-plan-true-card-cost-preserving-v4"
METHOD_V5 = "pilotscope-push-card/fixed-physical-plan-true-card-cost-preserving-v5"
METHOD_V6 = "pilotscope-push-card/fixed-physical-plan-true-card-cost-preserving-v6"
METHOD_V7 = "pilotscope-push-card/fixed-physical-plan-true-card-cost-preserving-v7"
_NATIVE_METHODS = (METHOD, METHOD_V4, METHOD_V5, METHOD_V6, METHOD_V7)
PATCH_PINS = {
    "merge_inner_patch_sha256": "7d75dd4f1e004ce8046dfcf15189e0fca88a600b1124538ffd99168e9749cead",
    "hash_outer_patch_sha256": "5b01b106cfde31749e77702f61624671f507dd44c4a47a1c8c6f8c2b8aab3081",
    "preserve_hash_mem_patch_sha256": "41eea7c14688b082c183e6f6a141599daf0147dc3aa699f573e48d4dd37e0840",
}
V4_PATCH_FIELD = "parallel_merge_replay_patch_sha256"
V4_PATCH_SHA256 = "ed0c347b2159d65177a0848211c88d7e57e4892959ca0820b0fe148692c7ed80"
V5_PATCH_SHA256 = "770bf65aec6a09c809ba70a7f59418e5d7e717cc1099c25fe71f6026e7348459"
V6_PATCH_SHA256 = "5fd5a8458c2394bc5d480d1b8cfc8f905368eb971bc0b2e989cfd11b5f0a20f6"
V7_PATCH_SHA256 = "1358f5671c590815537edb9791d8ae70ce695a1282827fcf0a3460e9d6375b92"
_SPLITS = ("blind", "golden")
_SOURCES = ("truth", "baseline", "candidate")


class AuditError(ValueError):
    """A missing or inconsistent receipt; never a valid measurement."""


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(_json(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise AuditError(message)


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def native_replay_method(deployment):
    """Identify the receipt protocol from an explicitly pinned native deployment."""
    if not isinstance(deployment, Mapping) or any(deployment.get(k) != v for k, v in PATCH_PINS.items()):
        return None
    versions = (
        (V4_PATCH_FIELD, V4_PATCH_SHA256, METHOD_V4),
        (INDEX_REPLAY_PIN, V5_PATCH_SHA256, METHOD_V5),
        (FINALIZE_REPLAY_PIN, V6_PATCH_SHA256, METHOD_V6),
        (OUTER_GATHER_REPLAY_PIN, V7_PATCH_SHA256, METHOD_V7),
    )
    declared = tuple(version for version in versions if version[0] in deployment)
    if not declared:
        return METHOD
    if (declared != versions[:len(declared)]
            or not _is_digest(deployment.get("deployment_manifest_sha256"))
            or any(not _is_digest(pin) or deployment[field] != pin for field, pin, _ in declared)):
        return None
    return declared[-1][2]


def _number(x, positive=False):
    _require(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
             and (x > 0 if positive else x >= 0), "invalid observed cost or cardinality")
    return float(x)


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        name = Path(out.name)
        try:
            out.write(_json(value))
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def _validated_request(request):
    _require(request.get("schema") == 1, "unsupported plan request schema")
    for field in ("baseline_id", "candidate_id"):
        _require(_is_digest(request.get(field)), f"{field} must identify the exact snapshot by SHA256")
    _require(set(request["rows"]) == set(_SPLITS), "request must cover blind and golden")
    for rows in request["rows"].values():
        _require(isinstance(rows, dict) and rows, "missing split rows")
        for row in rows.values():
            _require(isinstance(row["sql"], str) and row["sql"].strip(), "missing query SQL")
            for name in _SOURCES:
                _number(row[name])
    if "local_plan_snapshot_id" in request:
        _require(_is_digest(request["local_plan_snapshot_id"]), "invalid local manifest digest")


def _verify_scope(request, local_snapshot_id):
    _require(local_snapshot_id is None or _is_digest(local_snapshot_id), "invalid local manifest digest")
    _require(request.get("local_plan_snapshot_id") == local_snapshot_id,
             "plan-truth scope differs from the bound request")


def _physical(plan):
    """Identity of the ordered physical tree and expressions, excluding PG estimates."""
    ignored = {"Startup Cost", "Total Cost", "Plan Rows", "Plan Width"}
    _require(isinstance(plan, dict) and isinstance(plan.get("Node Type"), str), "invalid PG plan node")
    _require(not any(k.startswith("Actual ") for k in plan), "EXPLAIN ANALYZE is outside this audit")
    result = {k: v for k, v in plan.items() if k not in ignored and k != "Plans"}
    if "Plans" in plan:
        result["Plans"] = [_physical(child) for child in plan["Plans"]]
    return result


def _plan(observed):
    # PG EXPLAIN FORMAT JSON uses [{"Plan": ...}], PilotScope returns {"Plan": ...}.
    if isinstance(observed, list) and len(observed) == 1:
        observed = observed[0]
    return observed["Plan"]


def _validated_vectors(cards, keys, row, *, local_snapshot_id=None):
    _require(isinstance(keys, list) and keys and all(isinstance(k, str) and k for k in keys)
             and len(set(keys)) == len(keys), "invalid subquery enumeration")
    root = cards["root_key"]
    _require(root in keys, "missing root in enumerated subqueries")
    sidecar = cards.get("local_plan_truth")
    if local_snapshot_id is None:
        _require("local_plan_truth" not in cards, "local plan-truth replacement requires explicit opt-in")
    else:
        _require(_is_digest(local_snapshot_id) and isinstance(sidecar, dict)
                 and sidecar.get("snapshot_id") == local_snapshot_id, "local plan truth lacks its bound snapshot")
        _require(_number(sidecar["reference_root_truth"]) == row["truth"]
                 and _number(sidecar["measured_root_truth"]) == cards["truth"][root],
                 "local plan-truth witness disagrees with bound labels")
    for field in _SOURCES:
        vector = cards[field]
        _require(isinstance(vector, dict) and set(vector) == set(keys), "incomplete injected cardinality map")
        for v in vector.values():
            val = _number(v)
            if field == "truth":
                _require(val.is_integer(), "true cardinality must be integral")
        if field != "truth" or local_snapshot_id is None:
            _require(float(vector[root]) == float(row[field]), "root differs from bound prediction or label")
    if "filtered_cartesian_bounds" in cards:
        bounds = cards["filtered_cartesian_bounds"]
        _require(isinstance(bounds, dict) and root in bounds and set(bounds) <= set(keys),
                 "invalid filtered Cartesian bound keys")
        _require(all(type(value) is int and value >= 0 and value >= cards["truth"][key]
                     for key, value in bounds.items()), "filtered Cartesian bound contradicts measured truth")


def _validate_v4_replay(event, selected, method):
    if "plain_aggregate_replay" in event:
        children = selected.get("Plans", [])
        _require(method in _NATIVE_METHODS[1:] and event["plain_aggregate_replay"] is True
                 and selected["Node Type"] == "Aggregate" and selected.get("Strategy") == "Plain"
                 and selected.get("Partial Mode") == "Simple" and len(children) == 1
                 and children[0]["Node Type"] == "Gather", "invalid plain aggregate replay witness")
    if "merge_bare_inner_replay" in event:
        marker = event["merge_bare_inner_replay"]
        _require(method in _NATIVE_METHODS[1:] and isinstance(marker, str)
                 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*(?:,[A-Za-z_][A-Za-z0-9_$]*)*", marker),
                 "invalid bare merge inner replay witness")
        aliases = set()
        nodes = [selected]
        while nodes:
            current = nodes.pop()
            children = current.get("Plans", [])
            if current["Node Type"] == "Merge Join" and len(children) == 2:
                inner = children[1]
                if inner["Node Type"] in ("Index Scan", "Index Only Scan"):
                    aliases.add(inner.get("Alias"))
            nodes.extend(children)
        _require(set(marker.split(",")) <= aliases, "bare merge replay does not match a selected inner index")


def _validate_merge_materialization(marker, selected):
    _require(isinstance(marker, str)
             and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*(?:,[A-Za-z_][A-Za-z0-9_$]*)*", marker),
             "invalid merge materialization replay witness")
    aliases = set()
    pending = [selected]
    while pending:
        node = pending.pop()
        children = node.get("Plans", ())
        pending.extend(children)
        if node["Node Type"] != "Merge Join" or len(children) != 2:
            continue
        wrapper = children[1]
        inner = wrapper.get("Plans", ())
        if (wrapper["Node Type"] == "Materialize" and wrapper.get("Parent Relationship") == "Inner"
                and len(inner) == 1 and inner[0]["Node Type"] in ("Index Scan", "Index Only Scan")):
            aliases.add(inner[0].get("Alias"))
    _require(set(marker.split(",")) <= aliases,
             "merge materialization replay does not match a selected inner index")


def _validate_outer_gather_replay(event, selected, method):
    selector = event[OUTER_GATHER_REPLAY_WITNESS]
    _require(method == METHOD_V7 and isinstance(selector, str)
             and selector == outer_gather_replay_selector(selected),
             "invalid nested loop outer Gather replay witness")
    hint = event.get("fixing_hint", "")
    _require(FINALIZE_WORKER_CAP_WITNESS not in event and isinstance(hint, str) and not re.search(
        r"\b(?:parallel\s*\(|set\s*\(\s*['\"]?max_parallel_workers(?:_per_gather)?\b)", hint, re.I),
        "parallel worker hint can change original child costs")


def _audit_row(row, evidence, *, local_snapshot_id=None, method=METHOD):
    keys, cards = evidence["subqueries"], evidence["cards"]
    _validated_vectors(cards, keys, row, local_snapshot_id=local_snapshot_id)
    plan_ids, costs = {}, {}
    for source in _SOURCES:
        event = evidence["plans"][source]
        selected = _physical(_plan(event["selected"]))
        hashes = [digest(selected)] + [digest(_physical(_plan(event[phase]))) for phase in ("repeat", "recost")]
        _require(len(set(hashes)) == 1, "non-deterministic selection or fixed-plan recost changed the plan")
        _validate_v4_replay(event, selected, method)
        if INDEX_REPLAY_WITNESS in event:
            _require(method in _NATIVE_METHODS[2:] and valid_index_replay_witness(event[INDEX_REPLAY_WITNESS], selected),
                     "invalid parameterized index replay witness")
        if FINALIZE_REPLAY_WITNESS in event:
            workers = event[FINALIZE_REPLAY_WITNESS]
            _require(method in _NATIVE_METHODS[3:] and type(workers) is int and workers == finalize_workers(selected),
                     "invalid parallel finalize replay witness")
        if MERGE_MATERIAL_WITNESS in event:
            _validate_merge_materialization(event[MERGE_MATERIAL_WITNESS], selected)
        _require(FINALIZE_WORKER_CAP_WITNESS not in event,
                 "global parallel worker cap can change original child costs")
        if FINALIZE_TOP_HASH_WITNESS in event:
            _require(method in _NATIVE_METHODS[3:] and FINALIZE_REPLAY_WITNESS in event
                     and event[FINALIZE_TOP_HASH_WITNESS] is True and finalize_has_top_hash(selected),
                     "invalid parallel finalize top hash witness")
        if OUTER_GATHER_REPLAY_WITNESS in event:
            _validate_outer_gather_replay(event, selected, method)
        cost = _number(_plan(event["recost"])["Total Cost"], positive=True)
        _require(math.isclose(cost, _number(event["true_cost"], positive=True), rel_tol=1e-6, abs_tol=0.011),
                 "reported recost conflicts with the observed plan")
        _require(event["selection_card_hash"] == digest(cards[source])
                 and event["recost_card_hash"] == digest(cards["truth"]), "injection vector mismatch")
        plan_ids[source], costs[source] = hashes[0], cost
    for left, right in (("baseline", "candidate"), ("truth", "baseline"), ("truth", "candidate")):
        if plan_ids[left] == plan_ids[right]:
            _require(costs[left] == costs[right], "identical physical plans have inconsistent true-card costs")
    return plan_ids, costs


def _read(path):
    def unique(pairs):
        values = dict(pairs)
        _require(len(values) == len(pairs), "duplicate JSON field in plan evidence")
        return values
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def review(request, audit_dir, *, local_snapshot_id=None):
    """Aggregate verified matching evidence. Return no SQL, per-query rows or blind IDs."""
    if audit_dir is None:
        return {"status": "blocked", "reason": "PostgreSQL 13.1 injection and fixed-plan recost evidence is unavailable"}
    try:
        _validated_request(request)
        _verify_scope(request, local_snapshot_id)
        fingerprint = digest(request)
        directory = Path(audit_dir)
        # Detached pin, in the operator-owned directory, is written last by collect().
        pin = directory / f"{fingerprint}.sha256"
        _require(pin.is_file(), "no operator-pinned PG 13.1 receipt for this candidate/workload pair")
        expected = pin.read_text(encoding="ascii").strip()
        _require(_is_digest(expected), "invalid receipt pin")
        bundle = _read(directory / f"{fingerprint}.json")
        _require(digest(bundle) == expected, "receipt digest does not match operator pin")
        _require(bundle["request_sha256"] == fingerprint, "receipt belongs to another request")
        method = bundle["method"]
        _require(method in _NATIVE_METHODS and bundle["server_version_num"] == 130001,
                 "audit requires the PG 13.1 cardinality injection and fixed-plan recost protocol")
        deployment = bundle.get("deployment", {})
        _require(native_replay_method(deployment) == method and deployment.get("preserve_hash_mem") is True
                 and all(_is_digest(deployment.get(k)) for k in ("postgres_sha256", "pg_hint_plan_sha256",
                         "hash_outer_patch_sha256", "preserve_hash_mem_patch_sha256"))
                 and isinstance(deployment.get("work_mem"), str) and deployment["work_mem"]
                 and isinstance(deployment.get("hash_mem_multiplier"), str) and deployment["hash_mem_multiplier"],
                 "missing cost-preserving native build provenance")
        _require(isinstance(bundle["database"], str) and bundle["database"].strip()
                 and isinstance(bundle["snapshot_id"], str) and bundle["snapshot_id"].strip(),
                 "missing database or snapshot identity")
        _require(local_snapshot_id is None or bundle["snapshot_id"] == local_snapshot_id,
                 "receipt is bound to a different local dataset variant")
        _require(set(bundle["rows"]) == set(_SPLITS), "receipt split coverage mismatch")
        discrepancies = {k: {"mismatch_count": 0, "max_abs": 0., "max_relative": 0.} for k in _SPLITS}
        p_error = {"baseline": [], "candidate": []}
        changed = regressed = 0
        for split in _SPLITS:
            rows = request["rows"][split]
            _require(set(rows) == set(bundle["rows"][split]), "receipt query coverage mismatch")
            for identifier, row in rows.items():
                evidence = bundle["rows"][split][identifier]
                plans, costs = _audit_row(row, evidence, local_snapshot_id=local_snapshot_id, method=method)
                if local_snapshot_id is not None:
                    witness = evidence["cards"]["local_plan_truth"]
                    gap = abs(witness["reference_root_truth"] - witness["measured_root_truth"])
                    summary = discrepancies[split]
                    summary["mismatch_count"] += int(gap != 0)
                    summary["max_abs"] = max(summary["max_abs"], gap)
                    summary["max_relative"] = max(summary["max_relative"], gap / max(1., row["truth"]))
                if split == "blind":
                    for source in p_error:
                        ratio = costs[source] / costs["truth"]
                        _require(math.isfinite(ratio), "nonfinite plan ratio")
                        p_error[source].append(ratio)
                else:
                    changed += plans["baseline"] != plans["candidate"]
                    regressed += costs["candidate"] > costs["baseline"] * 1.05
        total = len(request["rows"]["golden"])
        percentiles = {key: {f"p{p}": float(np.percentile(values, p)) for p in (90, 95, 99)}
                       for key, values in p_error.items()}
        return {"status": "verified", "server_version_num": 130001, "method": method,
                "snapshot_id": bundle["snapshot_id"], "receipt_sha256": expected, "deployment": deployment,
                "scope": "local_variant" if local_snapshot_id else "matching_reference_labels",
                "root_truth_discrepancy": discrepancies,
                "blind_p_error": percentiles, "golden_plan_changes": changed,
                "golden_plan_regressions": regressed, "golden_plan_change_rate": changed / total,
                "golden_plan_regression_rate": regressed / total}
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError) as exc:
        # File paths, identifiers and planner SQL never reach the LLM.
        reason = str(exc) if isinstance(exc, AuditError) else "invalid or unreadable PG 13.1 receipt"
        return {"status": "blocked", "reason": reason}


def _pilot(config):
    from pilotscope.DBInteractor.PilotDataInteractor import PilotDataInteractor
    return PilotDataInteractor(config)


def _enumerate(pilot, sql):
    pilot.pull_subquery_card()
    result = pilot.execute(sql)
    _require(result is not None and isinstance(result.subquery_2_card, dict) and result.subquery_2_card,
             "PilotScope failed to enumerate subqueries")
    return sorted(result.subquery_2_card)


def _measure(pilot, sql, estimates, truth):
    from pilotscope.Common.Util import get_pg_hints

    def plan(cards, hint=None):
        if hint is not None:
            pilot.push_pg_hint_comment(hint)
            pilot.pull_estimated_cost()
        pilot.push_card(cards)
        pilot.pull_physical_plan()
        result = pilot.execute(sql)
        _require(result is not None, "PilotScope did not return a physical plan")
        return result
    selected = plan(estimates).physical_plan
    repeat = plan(estimates).physical_plan
    replay = plan(truth, get_pg_hints(selected))
    return {"selected": selected, "repeat": repeat, "recost": replay.physical_plan,
            "true_cost": float(replay.estimated_cost), "selection_card_hash": digest(estimates),
            "recost_card_hash": digest(truth)}


def _server(config):
    try:
        from psycopg import connect
    except ImportError:
        from psycopg2 import connect
    conn = connect(host=config.db_host, port=config.db_port, user=config.db_user,
                   password=config.db_user_pwd, dbname=config.db)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_setting('server_version_num')::int, current_database()")
            version, db = cur.fetchone()
    finally:
        conn.close()
    _require(version == 130001 and db == config.db, "expected specified PG 13.1 database")
    return version, db


def _existing_collection(request, directory, fingerprint, method, deployment, snapshot_id, local_snapshot_id):
    if not (directory / f"{fingerprint}.sha256").exists():
        return None
    result = review(request, directory, local_snapshot_id=local_snapshot_id)
    _require(result["status"] == "verified" and result["method"] == method
             and result["deployment"] == deployment and result["snapshot_id"] == snapshot_id,
             "published receipt belongs to a different or unverifiable deployment; use a separate audit directory")
    return result


def collect(request, config, *, snapshot_id, card_source=None, audit_dir=None, client="native", local_snapshot_id=None):
    """Enumerate with card_source=None, or measure and publish the operator's pinned receipt.

    card_source(split, id, enumerated_sqls) returns the full subquery vectors.
    It must use predictions made by the two request snapshots for the same raw DB.
    The caller supplies a frozen snapshot identifier because PilotScope uses
    multiple DB connections. Keep private development workloads local.
    """
    from price.sql import parse_sql  # PostgreSQL workload grammar, independent of the estimator.
    _validated_request(request)
    _verify_scope(request, local_snapshot_id)
    _require(local_snapshot_id is None or local_snapshot_id == snapshot_id, "local manifest mismatch")
    version, db = _server(config)
    _require(isinstance(snapshot_id, str) and snapshot_id.strip(), "supply the frozen snapshot identity")
    if card_source is not None:
        _require(audit_dir is not None, "audit directory is required for collection")
    from .pilot_client import PilotClient
    _require(client in ("native", "sdk"), "unknown PilotScope client")
    native = client == "native"
    _require(native or card_source is None, "receipt creation requires the cost-preserving native driver")
    fp = digest(request)
    partial = None
    total = sum(len(rows) for rows in request["rows"].values())
    failures = []
    resumed = completed = 0
    def progress():
        if partial is not None:
            _atomic_json(partial / "progress.json", {
                **session, "total": total, "complete": completed, "resumed": resumed,
                "failed": len(failures), "failures": failures})
    with (closing(PilotClient(config)) if native else nullcontext(_pilot(config))) as pilot:
        if card_source is not None:
            deployment = pilot.deployment
            method = native_replay_method(deployment)
            _require(method is not None, "native replay overlays differ from the pinned revisions")
            directory = Path(audit_dir)
            existing = _existing_collection(request, directory, fp, method, deployment, snapshot_id, local_snapshot_id)
            if existing is not None:
                return existing
            session = {"protocol": method, "checkpoint_version": 1, "request_sha256": fp,
                       "snapshot_id": snapshot_id, "database": db, "version": version, "client": client,
                       "deployment": deployment}
            partial = directory / ".partial" / digest(session)
            partial.mkdir(parents=True, exist_ok=True)
        def measure(sql, estimates, truth):
            return pilot.measure(sql, estimates, truth) if native else _measure(pilot, sql, estimates, truth)
        output = {}
        for split, rows in request["rows"].items():
            output[split] = {}
            for identifier, row in rows.items():
                sql = row["sql"]
                parse_sql(sql)
                if card_source is None:
                    output[split][identifier] = pilot.discover(sql) if native else _enumerate(pilot, sql)
                    continue
                token = digest([split, identifier, row, session])
                checkpoint = partial / f"{token}.json"
                try:
                    if checkpoint.is_file():
                        previous = _read(checkpoint)
                        obs = previous["observation"]
                        _require(previous["binding"] == token and previous["sha256"] == digest(obs),
                                 "partial measurement digest mismatch")
                        _audit_row(row, obs, local_snapshot_id=local_snapshot_id, method=method)
                        resumed += 1
                    else:
                        if native:
                            pilot.cursor.execute("SAVEPOINT doctor_row")
                        keys = pilot.discover(sql) if native else _enumerate(pilot, sql)
                        cards = card_source(split, identifier, keys)
                        _validated_vectors(cards, keys, row, local_snapshot_id=local_snapshot_id)
                        # Cache identical injected vectors within a query (e.g., baseline
                        # and candidate have the same estimate at all its subqueries).
                        observations = {}
                        events = {}
                        for source in _SOURCES:
                            key = digest(cards[source])
                            if key not in observations:
                                observations[key] = measure(sql, cards[source], cards["truth"])
                            events[source] = observations[key]
                        obs = {"subqueries": keys, "cards": cards, "plans": events}
                        _audit_row(row, obs, local_snapshot_id=local_snapshot_id, method=method)
                        if native:
                            pilot.cursor.execute("RELEASE SAVEPOINT doctor_row")
                        _atomic_json(checkpoint, {"binding": token, "sha256": digest(obs), "observation": obs})
                    output[split][identifier] = obs
                    completed += 1
                except Exception as exc:
                    # This file is local to the trusted operator. Never return IDs or
                    # underlying driver error strings to the diagnosis/model session.
                    failures.append({"split": split, "row_sha256": token,
                                     "reason": str(exc) if isinstance(exc, AuditError) else type(exc).__name__,
                                     "detail": str(exc)[:500]})
                    if getattr(exc, "private_detail", None) is not None:
                        _atomic_json(partial / f"{token}.failure.json", exc.private_detail)
                    progress()
                    if native and not checkpoint.is_file():
                        try:
                            pilot.cursor.execute("ROLLBACK TO SAVEPOINT doctor_row")
                            pilot.cursor.execute("RELEASE SAVEPOINT doctor_row")
                        except Exception:
                            raise AuditError("PG connection lost; verified rows are checkpointed") from exc
                if (completed + len(failures)) % 10 == 0:
                    progress()
    progress()
    if failures:
        raise AuditError(f"PG13 fixed-plan audit incomplete ({completed}/{total} verified); see private progress")
    if card_source is None:
        return output
    bundle = {"method": method, "request_sha256": fp, "snapshot_id": snapshot_id,
              "server_version_num": version, "database": db, "deployment": deployment, "rows": output}
    with (directory / ".partial" / f"{fp}.publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = _existing_collection(request, directory, fp, method, deployment, snapshot_id, local_snapshot_id)
        if existing is not None:
            return existing
        _atomic_json(directory / f"{fp}.json", bundle)
        # Publish the detached pin last; readers fail closed until it exists.
        with NamedTemporaryFile(mode="w", dir=directory, delete=False, encoding="ascii") as out:
            out.write(digest(bundle) + "\n")
            pin = Path(out.name)
        os.replace(pin, directory / f"{fp}.sha256")
    return review(request, directory, local_snapshot_id=local_snapshot_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--discover", type=Path, help="write planner-enumerated subqueries")
    group.add_argument("--subcards", type=Path, help="read the complete bound subquery-cardinality maps")
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--allow-local-plan-truth", action="store_true", help="allow measured local root counts; --snapshot must be its 64-hex manifest digest")
    parser.add_argument("--client", choices=("native", "sdk"), default="native")
    args = parser.parse_args()
    if args.subcards and not args.audit_dir:
        parser.error("--subcards requires --audit-dir")
    config_type = SimpleNamespace
    if args.client == "sdk":
        from pilotscope.PilotConfig import PostgreSQLConfig
        config_type = PostgreSQLConfig
    config = config_type(db=os.environ["PGDATABASE"], db_host=os.environ.get("PGHOST", "127.0.0.1"),
                              db_port=int(os.environ.get("PGPORT", 5432)), db_user=os.environ["PGUSER"],
                              db_user_pwd=os.environ.get("PGPASSWORD", ""),
                              pilotscope_core_host=os.environ.get("PILOTSCOPE_CORE_HOST", "localhost"))
    request = _read(args.request)
    scope = args.snapshot if args.allow_local_plan_truth else None
    if args.discover:
        _atomic_json(args.discover, collect(request, config, snapshot_id=args.snapshot, client=args.client, local_snapshot_id=scope))
    else:
        source = _read(args.subcards)
        report = collect(request, config, snapshot_id=args.snapshot, audit_dir=args.audit_dir,
                         card_source=lambda split, identifier, keys: source[split][identifier], client=args.client, local_snapshot_id=scope)
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
