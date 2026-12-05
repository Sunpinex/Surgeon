"""Small local client of the pinned PilotScope-PG anchor protocol.

Only the PG cardinality push/pull anchors and pg_hint_plan are used. A read-only
REPEATABLE READ transaction holds catalog/data state fixed for each collection.
No Spark, remote SSH controller, model deployment scheduler or HTTP service
outside loopback is needed. Use the official client for remote deployments.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from queue import Queue, Empty
import secrets
from threading import Thread

from .parallel_finalize_replay import (
    FINALIZE_KEEP_TOP_HASH_SETTING, FINALIZE_TOP_HASH_WITNESS,
    FINALIZE_REPLAY_PATCH, FINALIZE_REPLAY_PIN, FINALIZE_REPLAY_SETTING, FINALIZE_REPLAY_WITNESS,
    MERGE_MATERIAL_WITNESS, finalize_has_top_hash, finalize_workers,
)
from .parallel_outer_gather_replay import (
    OUTER_GATHER_REPLAY_PATCH, OUTER_GATHER_REPLAY_PIN, OUTER_GATHER_REPLAY_SETTING,
    OUTER_GATHER_REPLAY_WITNESS, outer_gather_replay_selector,
)
from .parameterized_replay import (
    INDEX_REPLAY_PATCH, INDEX_REPLAY_PIN, INDEX_REPLAY_SETTING, INDEX_REPLAY_WITNESS,
    changed_index_replay_setting,
)


_V4_PATCH = "aggregate_merge_replay.patch"
_V4_PIN = "parallel_merge_replay_patch_sha256"
_PLAIN_AGGREGATE = "cardest_doctor.replay_plain_aggregate"
_BARE_MERGE_INNER = "cardest_doctor.replay_merge_bare_inner"
_MATERIAL_MERGE_INNER = "cardest_doctor.replay_merge_material_inner"


def _file_digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _deployment(cursor):
    """Bind the local server and loaded extension being measured, not just installed files."""
    cursor.execute("SELECT pg_backend_pid(), inet_server_addr()::text")
    pid, server_addr = cursor.fetchone()
    if server_addr not in ("127.0.0.1/32", "127.0.0.1", "::1/128", "::1", None):
        raise ValueError("authoritative PG plan collection requires access to the local backend")
    proc = Path("/proc") / str(pid)
    exe = proc / "exe"
    with (proc / "maps").open() as stream:
        candidates = set()
        for line in stream:
            fields = line.rstrip().split(None, 5)
            if len(fields) == 6 and fields[5].endswith("/pg_hint_plan.so"):
                candidates.add((fields[5], int(fields[4])))
    if len(candidates) != 1:
        raise ValueError("cannot identify a unique loaded pg_hint_plan binary")
    path, inode = candidates.pop()
    plugin = Path(path)
    if plugin.stat().st_ino != inode:
        raise ValueError("loaded and installed pg_hint_plan library differ; restart the audit server")
    root = Path(__file__).resolve().parents[1] / "integration" / "pg13"
    build = {"postgres_sha256": _file_digest(exe), "pg_hint_plan_sha256": _file_digest(plugin),
            "hash_outer_patch_sha256": _file_digest(root / "hash_outer_replay.patch"),
            "merge_inner_patch_sha256": _file_digest(root / "merge_inner_replay.patch"),
            "preserve_hash_mem_patch_sha256": _file_digest(root / "preserve_hash_mem.patch")}
    cursor.execute("""SELECT EXISTS(SELECT 1 FROM pg_settings
                                     WHERE name='cardest_doctor.replay_v4'
                                       AND setting='on' AND context='internal'),
                              EXISTS(SELECT 1 FROM pg_settings
                                     WHERE name='cardest_doctor.replay_v5'
                                       AND setting='on' AND context='internal'),
                              EXISTS(SELECT 1 FROM pg_settings
                                     WHERE name='cardest_doctor.replay_v6'
                                       AND setting='on' AND context='internal'),
                              EXISTS(SELECT 1 FROM pg_settings
                                     WHERE name='cardest_doctor.replay_v7'
                                       AND setting='on' AND context='internal'),
                              coalesce(current_setting(%s, true), ''),
                              coalesce(current_setting(%s, true), ''),
                              coalesce(current_setting(%s, true), ''),
                              coalesce(current_setting(%s, true), ''),
                              coalesce(current_setting(%s, true), ''),
                              coalesce(current_setting(%s, true), '')""",
                   (_PLAIN_AGGREGATE, _BARE_MERGE_INNER, INDEX_REPLAY_SETTING,
                    FINALIZE_REPLAY_SETTING, FINALIZE_KEEP_TOP_HASH_SETTING, OUTER_GATHER_REPLAY_SETTING))
    (native_v4, native_v5, native_v6, native_v7, plain_aggregate, bare_inner, index_outer,
     workers, top_hash, outer_gather) = cursor.fetchone()
    if (plain_aggregate not in ("", "off") or bare_inner or index_outer or outer_gather
            or workers not in ("", "0") or top_hash not in ("", "off")):
        raise ValueError("replay settings must be inactive outside fixed-plan recost")
    manifest = os.environ.get("DOCTOR_PG_ENGINE_MANIFEST")
    declared_v4 = False
    declared_v5 = False
    declared_v6 = False
    declared_v7 = False
    if manifest:
        spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if (spec.get("source_commit") != "3f119f5cf76f1121a434d658a87633c1b9eacc06" or
            spec["sha256"]["bin/postgres"] != build["postgres_sha256"] or
            spec["sha256"]["lib/postgresql/pg_hint_plan.so"] != build["pg_hint_plan_sha256"] or
            spec["patch_sha256"]["hash_outer_replay.patch"] != build["hash_outer_patch_sha256"] or
            spec["patch_sha256"]["merge_inner_replay.patch"] != build["merge_inner_patch_sha256"] or
            spec["patch_sha256"]["preserve_hash_mem.patch"] != build["preserve_hash_mem_patch_sha256"]):
            raise ValueError("live backend or planner patch differs from the trusted deployment manifest")
        declared_v4 = _V4_PATCH in spec["patch_sha256"]
        if declared_v4:
            patch_pin = _file_digest(root / _V4_PATCH)
            if spec["patch_sha256"][_V4_PATCH] != patch_pin:
                raise ValueError("v4 planner patch differs from the trusted deployment manifest")
            build[_V4_PIN] = patch_pin
        declared_v5 = INDEX_REPLAY_PATCH in spec["patch_sha256"]
        if declared_v5:
            patch_pin = _file_digest(root / INDEX_REPLAY_PATCH)
            if spec["patch_sha256"][INDEX_REPLAY_PATCH] != patch_pin:
                raise ValueError("v5 planner patch differs from the trusted deployment manifest")
            build[INDEX_REPLAY_PIN] = patch_pin
        declared_v6 = FINALIZE_REPLAY_PATCH in spec["patch_sha256"]
        if declared_v6:
            patch_pin = _file_digest(root / FINALIZE_REPLAY_PATCH)
            if spec["patch_sha256"][FINALIZE_REPLAY_PATCH] != patch_pin:
                raise ValueError("v6 planner patch differs from the trusted deployment manifest")
            build[FINALIZE_REPLAY_PIN] = patch_pin
        declared_v7 = OUTER_GATHER_REPLAY_PATCH in spec["patch_sha256"]
        if declared_v7:
            patch_pin = _file_digest(root / OUTER_GATHER_REPLAY_PATCH)
            if spec["patch_sha256"][OUTER_GATHER_REPLAY_PATCH] != patch_pin:
                raise ValueError("v7 planner patch differs from the trusted deployment manifest")
            build[OUTER_GATHER_REPLAY_PIN] = patch_pin
        build["deployment_manifest_sha256"] = _file_digest(Path(manifest))
    if native_v4 != declared_v4:
        raise ValueError("v4 plan replay requires both native capability and its trusted deployment manifest")
    if native_v5 != declared_v5 or (native_v5 and not native_v4):
        raise ValueError("v5 index replay requires both native capability and its trusted deployment manifest")
    if native_v6 != declared_v6 or (native_v6 and not native_v5):
        raise ValueError("v6 aggregate replay requires both native capability and its trusted deployment manifest")
    if native_v7 != declared_v7 or (native_v7 and not native_v6):
        raise ValueError("v7 Gather replay requires both native capability and its trusted deployment manifest")
    return build


def _name(name):
    # pg_hint_plan's parser accepts double-quoted table/index identifiers.
    if not isinstance(name, str) or any(s in name for s in ('/*', '*/', '\x00')):
        raise ValueError("unsupported plan hint identifier")
    return '"' + name.replace('"', '""') + '"'


def pg_hints(plan, *, leading=True, include_scans=True, include_joins=True, disable_material=False, serial=False):
    """Force join order, join algorithm and scan paths; caller verifies complete plan equality."""
    hints = []

    def walk(n):
        kind, children = n["Node Type"], n.get("Plans", [])
        scans = {"Seq Scan": "SeqScan", "Index Scan": "IndexScan", "Index Only Scan": "IndexOnlyScan",
                 "Bitmap Heap Scan": "BitmapScan"}
        joins = {"Nested Loop": "NestLoop", "Hash Join": "HashJoin", "Merge Join": "MergeJoin"}
        if kind in scans:
            table = _name(n["Alias"])
            index_names = [n["Index Name"]] if "Index Name" in n else []
            if kind == "Bitmap Heap Scan":
                pending = list(children)
                while pending:
                    item = pending.pop()
                    if "Index Name" in item:
                        index_names.append(item["Index Name"])
                    pending.extend(item.get("Plans", []))
            if include_scans:
                hints.append(f"{scans[kind]}({' '.join([table] + [_name(i) for i in index_names])})")
            return table, [table]
        if kind in joins and len(children) == 2:
            left, lnames = walk(children[0])
            right, rnames = walk(children[1])
            names = lnames + rnames
            if include_joins:
                hints.append(f"{joins[kind]}({' '.join(names)})")
            return f"({left} {right})", names
        if len(children) == 1:
            return walk(children[0])
        raise ValueError(f"cannot fix physical operator {kind!r}")

    order, names = walk(plan["Plan"])
    if len(names) > 1 and leading:
        hints.append(f"Leading({order})")
    if disable_material:
        hints.append("Set(enable_material off)")
    if serial:
        hints.append("Set(max_parallel_workers_per_gather 0)")
    return "/*+ " + " ".join(hints) + " */"


def _physical_diffs(target, replay, path="root"):
    """Operator-private nearest mismatch. Predicate strings and relation names stay out of tool outputs."""
    diffs = []
    for key in sorted(set(target).union(replay) - {"Plans"}):
        if target.get(key) != replay.get(key):
            if key in ("Node Type", "Inner Unique", "Join Type", "Parent Relationship", "Scan Direction"):
                diff = [target.get(key), replay.get(key)]
            else:
                diff = "different"
            diffs.append([path + "." + key, diff])
    children = target.get("Plans", [])
    other = replay.get("Plans", [])
    if len(children) != len(other):
        diffs.append([path + ".child_count", [len(children), len(other)]])
    for i, (left, right) in enumerate(zip(children, other)):
        diffs.extend(_physical_diffs(left, right, f"{path}.{i}"))
    return diffs


def _unique_inner_seqscan_hint(target, hint):
    """Leave unique inner base scans to PG while retaining the other hints.

    Forcing SeqScan on a primary-key relation can also remove the planner's
    inner-uniqueness proof. The extra candidate keeps all other hints and
    still requires complete physical equality.
    """
    aliases = Counter()
    nodes = []
    pending = [target]
    while pending:
        node = pending.pop()
        nodes.append(node)
        if isinstance(node.get("Alias"), str):
            aliases[node["Alias"]] += 1
        pending.extend(node.get("Plans", ()))

    for node in nodes:
        children = node.get("Plans", ())
        if (node.get("Node Type") != "Hash Join" or node.get("Join Type") != "Inner"
                or node.get("Inner Unique") is not True
                or len(children) != 2):
            continue
        inner = children[1]
        if (inner.get("Node Type") != "Hash" or inner.get("Parent Relationship") != "Inner"
                or len(inner.get("Plans", ())) != 1):
            continue
        scan = inner["Plans"][0]
        alias = scan.get("Alias")
        if (scan.get("Node Type") == "Seq Scan" and not scan.get("Plans")
                and isinstance(alias, str) and aliases[alias] == 1):
            hint = hint.replace(f"SeqScan({_name(alias)})", "")
    return hint


def _projection_flags(target, current):
    """Find differing target lists on direct outer base scans of the same Hash Join.

    PG13 assigns CP_SMALL_TLIST there when the selected path anticipates hash
    batching. The hook changes only this projection preference at createplan,
    after optimization/costing under the supplied true cardinalities.
    """
    if any(not d[0].endswith(".Output") for d in _physical_diffs(target, current)):
        return None
    small, full = set(), set()
    def walk(a, b, outer_base=False):
        if a.get("Output") != b.get("Output"):
            alias = a.get("Alias", "")
            if (not outer_base or a.get("Node Type") not in ("Seq Scan", "Index Scan", "Bitmap Heap Scan")
                    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", alias)):
                return False
            chosen, observed = set(a.get("Output", [])), set(b.get("Output", []))
            if chosen < observed:
                small.add(alias)
            elif chosen > observed:
                full.add(alias)
            else:
                return False
        return all(walk(l, r, a["Node Type"] == "Hash Join" and i == 0 and l.get("Parent Relationship") == "Outer")
                   for i, (l, r) in enumerate(zip(a.get("Plans", []), b.get("Plans", []))))
    if not walk(target, current) or not (small or full) or small.intersection(full):
        return None
    return ",".join(sorted(small)), ",".join(sorted(full))


def _merge_material_aliases(target, current):
    """Find wrappers in the first plan over direct Merge Join inner index scans."""
    aliases = set()
    def walk(a, b, merge_inner=False):
        if (merge_inner and a.get("Node Type") == "Materialize" and len(a.get("Plans", [])) == 1
                and a.get("Parent Relationship") == b.get("Parent Relationship") == "Inner"
                and b.get("Node Type") in ("Index Scan", "Index Only Scan")):
            alias = b.get("Alias", "")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", alias):
                return False
            child = a["Plans"][0]
            # Parent-link role changes when the missing physical wrapper is restored.
            if dict(child, **{"Parent Relationship": "Inner"}) != b:
                return False
            aliases.add(alias)
            return True
        if {k: v for k, v in a.items() if k != "Plans"} != {k: v for k, v in b.items() if k != "Plans"}:
            return False
        aa, bb = a.get("Plans", []), b.get("Plans", [])
        return len(aa) == len(bb) and all(walk(l, r, a["Node Type"] == "Merge Join" and i == 1)
                                          for i, (l, r) in enumerate(zip(aa, bb)))
    return ",".join(sorted(aliases)) if walk(target, current) and aliases else None


def _plain_aggregate_mismatch(target, current):
    """Recognize a plain aggregate split around Gather over the same input."""
    def without(node, *fields):
        return {k: v for k, v in node.items() if k not in ("Plans", *fields)}

    def unary(node, kind, **fields):
        children = node.get("Plans", [])
        if node.get("Node Type") == kind and all(node.get(k) == v for k, v in fields.items()) and len(children) == 1:
            return children[0]
        return None

    gather_target = unary(target, "Aggregate", Strategy="Plain", **{"Partial Mode": "Simple"})
    gather_current = unary(current, "Aggregate", Strategy="Plain", **{"Partial Mode": "Finalize"})
    if gather_target is None or gather_current is None or without(target, "Partial Mode") != without(current, "Partial Mode"):
        return False
    source_target = unary(gather_target, "Gather")
    partial = unary(gather_current, "Gather")
    if source_target is None or partial is None or without(gather_target, "Output") != without(gather_current, "Output"):
        return False
    source_current = unary(partial, "Aggregate", Strategy="Plain", **{"Partial Mode": "Partial"})
    return source_current == source_target


def _comment(anchor, data, *, callback=None):
    payload = {"anchor": {anchor: {"name": anchor, "enable": True,
                                   "enable_parameterized_subquery": False, **data}},
               "enableTerminate": False, "enableReceiveData": bool(callback)}
    if callback:
        payload.update(callback)
    # Prevent literal comment delimiters inside strings in the JSON envelope.
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("/", r"\u002f")
    return f"/*pilotscope {encoded} pilotscope*/"


class PilotClient:
    """Low-level implementation of pull_subquery_card, push_card and fixed-plan recost."""
    def __init__(self, config):
        try:
            from psycopg import connect
        except ImportError:
            from psycopg2 import connect
        self.connection = connect(host=config.db_host, port=config.db_port, user=config.db_user,
                                  password=config.db_user_pwd, dbname=config.db)
        self.server = None
        try:
            self.cursor = self.connection.cursor()
            self.cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            timeout_ms = getattr(config, "timeout_ms", 120000)
            if not isinstance(timeout_ms, int) or timeout_ms < 1:
                raise ValueError("statement timeout must be positive")
            self.cursor.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
            self.cursor.execute("SHOW server_version_num")
            if self.cursor.fetchone()[0] != "130001":
                raise ValueError("requires PostgreSQL 13.1")
            self.cursor.execute("""SELECT current_setting('shared_preload_libraries'),
                                   current_setting('session_preload_libraries'),
                                   current_setting('pg_hint_plan.enable_hint', true)""")
            shared, session, enabled = self.cursor.fetchone()
            preloaded = {name.strip().strip('"').removeprefix("$libdir/") for names in (shared, session)
                         for name in names.split(",")}
            if "pg_hint_plan" not in preloaded or enabled != "on":
                raise ValueError("pg_hint_plan must be preloaded and active in this session")
            self.cursor.execute("""SELECT EXISTS(SELECT 1 FROM pg_settings
                               WHERE name='pg_hint_plan.cardest_preserve_hash_mem' AND vartype='bool')""")
            if not self.cursor.fetchone()[0]:
                raise ValueError("authoritative audit requires the native hash memory preservation extension")
            self.cursor.execute("SET LOCAL pg_hint_plan.cardest_preserve_hash_mem = on")
            self.cursor.execute("""SELECT current_setting('pg_hint_plan.cardest_preserve_hash_mem'),
                                 current_setting('hash_mem_multiplier'), current_setting('work_mem')""")
            active, multiplier, work_mem = self.cursor.fetchone()
            if active != "on":
                raise ValueError("hash memory preservation is inactive")
            self.deployment = _deployment(self.cursor)
            self.deployment.update(hash_mem_multiplier=multiplier, work_mem=work_mem, preserve_hash_mem=True)
            queue = self.queue = Queue()

            class Handler(BaseHTTPRequestHandler):
                def do_POST(self):
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 32 * 1024 * 1024:
                        self.send_error(413)
                        return
                    try:
                        obj = json.loads(self.rfile.read(length))
                    except ValueError:
                        self.send_error(400)
                        return
                    queue.put(obj)
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"OK")

                def log_message(self, *args):
                    pass

            self.server = HTTPServer(("127.0.0.1", 0), Handler)
            self.thread = Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
        self.connection.close()

    def discover(self, sql):
        token = secrets.token_hex(6)
        callback = {"url": "127.0.0.1", "port": self.server.server_port, "tid": token}
        cmd = _comment("SUBQUERY_CARD_PULL_ANCHOR", {}, callback=callback)
        self.cursor.execute(cmd + " EXPLAIN (FORMAT JSON) " + sql)
        self.cursor.fetchone()
        try:
            data = self.queue.get(timeout=10)
        except Empty as exc:
            raise RuntimeError("no PilotScope callback; verify patched kernel and loopback networking") from exc
        if data.get("tid") != token or not data.get("subquery") or len(data["subquery"]) != len(data["card"]):
            raise RuntimeError("incomplete PilotScope callback")
        return sorted(set(data["subquery"]))

    def explain(self, sql, cards, hint=""):
        payload = {"subquery": list(cards), "card": list(cards.values())}
        cmd = _comment("CARD_PUSH_ANCHOR", payload)
        self.cursor.execute(hint + " " + cmd + " EXPLAIN (VERBOSE, FORMAT JSON) " + sql)
        return self.cursor.fetchone()[0][0]

    def _explain_v4_replay(self, sql, truth, hint, setting, value, *, observe=None):
        settings = ((setting, value),)
        replay = self._explain_replay(sql, truth, hint, settings)
        if observe is not None:
            observe(replay, settings)
        return replay

    def _explain_replay(self, sql, truth, hint, settings):
        self.cursor.execute("SAVEPOINT cardest_v4_replay")
        try:
            for setting, value in settings:
                self.cursor.execute("SELECT set_config(%s, %s, true)", (setting, value))
            return self.explain(sql, truth, hint)
        finally:
            # Rollback restores settings even when EXPLAIN aborts the subtransaction.
            self.cursor.execute("ROLLBACK TO SAVEPOINT cardest_v4_replay")
            self.cursor.execute("RELEASE SAVEPOINT cardest_v4_replay")

    def _explain_index_replay(self, sql, truth, hint, value, *, observe=None):
        return self._try_replay(sql, truth, hint, ((INDEX_REPLAY_SETTING, value),), observe=observe)

    def _try_replay(self, sql, truth, hint, settings, *, observe=None):
        try:
            replay = self._explain_replay(sql, truth, hint, settings)
        except Exception as error:
            code = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
            primary = getattr(getattr(error, "diag", None), "message_primary", "") or ""
            if code == "0A000" and primary.startswith(("parameterized index replay:", "parallel finalize replay:")):
                return None
            raise
        if observe is not None:
            observe(replay, settings)
        return replay

    def _try_finalize(self, sql, truth, hint, target, workers, *, observe=None):
        from .pg_audit import _physical

        base = ((FINALIZE_REPLAY_SETTING, str(workers)),)
        keep_hash = (FINALIZE_KEEP_TOP_HASH_SETTING, "on")
        variants = [(base, {})]
        if finalize_has_top_hash(target):
            variants.append((base + (keep_hash,), {FINALIZE_TOP_HASH_WITNESS: True}))
        for settings, witness in variants:
            forced = self._try_replay(sql, truth, hint, settings, observe=observe)
            if forced is None:
                continue
            observed = _physical(forced["Plan"])
            event = {FINALIZE_REPLAY_WITNESS: workers, **witness}
            if observed == target:
                return forced, event
            material = _merge_material_aliases(target, observed)
            if material:
                forced = self._try_replay(sql, truth, hint, settings + ((_MATERIAL_MERGE_INNER, material),),
                                         observe=observe)
                event[MERGE_MATERIAL_WITNESS] = material
            elif selector := changed_index_replay_setting(target, observed):
                forced = self._try_replay(sql, truth, hint, settings + ((INDEX_REPLAY_SETTING, selector),),
                                         observe=observe)
                event[INDEX_REPLAY_WITNESS] = selector
            if forced is not None and _physical(forced["Plan"]) == target:
                return forced, event
        return None, {}

    def _try_outer_gather(self, sql, truth, hint, target, selector, *, observe=None):
        from .pg_audit import _physical

        settings = ((OUTER_GATHER_REPLAY_SETTING, selector),)
        forced = self._try_replay(sql, truth, hint, settings, observe=observe)
        if forced is None:
            return None, {}
        observed = _physical(forced["Plan"])
        event = {OUTER_GATHER_REPLAY_WITNESS: selector}
        if observed == target:
            return forced, event
        index_selector = changed_index_replay_setting(target, observed)
        if index_selector:
            forced = self._try_replay(sql, truth, hint, settings + ((INDEX_REPLAY_SETTING, index_selector),),
                                     observe=observe)
            if forced is not None and _physical(forced["Plan"]) == target:
                event[INDEX_REPLAY_WITNESS] = index_selector
                return forced, event
        return None, {}

    def measure(self, sql, estimates, truth):
        from .pg_audit import AuditError, _physical, digest
        selected = self.explain(sql, estimates)
        repeated = self.explain(sql, estimates)
        target = _physical(selected["Plan"])
        workers = finalize_workers(target) if FINALIZE_REPLAY_PIN in self.deployment else None
        gather_selector = outer_gather_replay_selector(target) if OUTER_GATHER_REPLAY_PIN in self.deployment else None
        if target != _physical(repeated["Plan"]):
            raise AuditError("planner did not repeat the identical selected physical plan")

        # If the natural true-card optimum already equals the target, its cost is
        # exactly M(target,C^T). More restrictive hints can alter Inner Unique,
        # so first try scan paths and join methods without imposing Leading.
        pending = [selected["Plan"]]
        kinds = set()
        while pending:
            node = pending.pop()
            kinds.add(node["Node Type"])
            pending.extend(node.get("Plans", []))
        hints = ["", pg_hints(selected, leading=False, include_scans=False),
                 pg_hints(selected, include_scans=False, include_joins=False),
                 pg_hints(selected, include_scans=False), pg_hints(selected, leading=False, include_joins=False),
                 pg_hints(selected, leading=False), pg_hints(selected)]
        if "Materialize" not in kinds or not kinds.intersection({"Gather", "Gather Merge"}):
            # In PG13 these switches remove optional paths; they do not adjust
            # operator costs for a target that contains neither excluded node.
            variants = [dict(disable_material=True)] if "Materialize" not in kinds else []
            if not kinds.intersection({"Gather", "Gather Merge"}):
                variants.append(dict(serial=True))
                if "Materialize" not in kinds:
                    variants.append(dict(serial=True, disable_material=True))
            for opts in variants:
                for leading in (False, True):
                    for scans in (False, True):
                        hints.append(pg_hints(selected, leading=leading, include_scans=scans, **opts))

        # Keep the ordinary candidates first so their successful audits stay unchanged.
        hints.append(_unique_inner_seqscan_hint(target, pg_hints(selected)))

        best = None

        def consider(replay, hint, settings=()):
            # Keep failed forced plans private without relaxing physical equality.
            nonlocal best
            observed = _physical(replay["Plan"])
            differences = _physical_diffs(target, observed)
            if best is None or len(differences) < len(best["differences"]):
                best = {"differences": differences, "target": selected, "closest": replay,
                        "hint": hint, "settings": [list(pair) for pair in settings]}
            return observed

        for hint in dict.fromkeys(hints):
            def observe(replay, settings):
                consider(replay, hint, settings)

            replay = self.explain(sql, truth, hint)
            observed = consider(replay, hint)
            flags = None
            if observed != target:
                flags = _projection_flags(target, observed)
                if flags:
                    stmt = """SELECT set_config('cardest_doctor.replay_small_tlist', %s, true),
                                     set_config('cardest_doctor.replay_physical_tlist', %s, true)"""
                    self.cursor.execute(stmt, flags)
                    try:
                        replay = self.explain(sql, truth, hint)
                    finally:
                        self.cursor.execute(stmt, ("", ""))
                    observed = consider(replay, hint, (
                        ('cardest_doctor.replay_small_tlist', flags[0]),
                        ('cardest_doctor.replay_physical_tlist', flags[1]),
                    ))
            material = None
            if observed != target:
                material = _merge_material_aliases(target, observed)
                if material:
                    stmt = "SELECT set_config('cardest_doctor.replay_merge_material_inner', %s, true)"
                    self.cursor.execute(stmt, (material,))
                    try:
                        replay = self.explain(sql, truth, hint)
                    finally:
                        self.cursor.execute(stmt, ("",))
                    observed = consider(replay, hint, ((_MATERIAL_MERGE_INNER, material),))
            v4_event = {}
            if observed != target and _V4_PIN in self.deployment:
                if _plain_aggregate_mismatch(target, observed):
                    replay = self._explain_v4_replay(sql, truth, hint, _PLAIN_AGGREGATE, "on", observe=observe)
                    v4_event["plain_aggregate_replay"] = True
                elif bare := _merge_material_aliases(observed, target):
                    replay = self._explain_v4_replay(sql, truth, hint, _BARE_MERGE_INNER, bare, observe=observe)
                    v4_event["merge_bare_inner_replay"] = bare
                observed = _physical(replay["Plan"])
            index_event = {}
            if observed != target and INDEX_REPLAY_PIN in self.deployment:
                selector = changed_index_replay_setting(target, observed)
                if selector:
                    forced = self._explain_index_replay(sql, truth, hint, selector, observe=observe)
                    if forced is not None and _physical(forced["Plan"]) == target:
                        replay, observed = forced, target
                        flags = material = None
                        v4_event.clear()
                        index_event[INDEX_REPLAY_WITNESS] = selector
            finalize_event = {}
            if observed != target and workers is not None:
                forced, finalize_event = self._try_finalize(sql, truth, hint, target, workers, observe=observe)
                if forced is not None:
                    replay, observed = forced, target
                    flags = material = None
                    v4_event.clear()
                    index_event.clear()
            gather_event = {}
            if observed != target and gather_selector:
                forced, gather_event = self._try_outer_gather(sql, truth, hint, target, gather_selector,
                                                             observe=observe)
                if forced is not None:
                    replay, observed = forced, target
                    flags = material = None
                    v4_event.clear()
                    index_event.clear()
            if observed == target:
                event = {"selected": selected, "repeat": repeated, "recost": replay, "fixing_hint": hint,
                         "true_cost": replay["Plan"]["Total Cost"], "selection_card_hash": digest(estimates),
                         "recost_card_hash": digest(truth), **v4_event, **index_event, **finalize_event, **gather_event}
                if material:
                    event[MERGE_MATERIAL_WITNESS] = material
                if flags:
                    event["projection_replay"] = {"small_outer": flags[0], "physical_outer": flags[1]}
                return event
        error = AuditError("all fixed-plan attempts changed the selected physical plan")
        error.private_detail = best
        raise error
