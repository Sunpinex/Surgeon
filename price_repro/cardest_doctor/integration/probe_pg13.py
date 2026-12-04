"""Verify a live local PilotScope/PG 13.1 installation with isolated temporary tables.

    PGDATABASE=postgres PGHOST=localhost PGPORT=5432 PGUSER=postgres \
        python -m cardest_doctor.integration.probe_pg13

Use the default PG13 planner cost settings and permit TEMP table creation.
No production tables are read. Only truth-label collection on the synthetic fixture executes COUNT.
The plan selection/replay calls use EXPLAIN without ANALYZE.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from ..framework.pg_audit import _physical, digest
from ..framework.pilot_client import PilotClient


QUERY = """
SELECT COUNT(*) FROM doctor_probe_keys a, doctor_probe_refs b
WHERE a.id = b.key_id AND a.grp <= 3
"""


def _join_rows(plan):
    todo = [plan["Plan"]]
    while todo:
        node = todo.pop()
        if node["Node Type"] in ("Nested Loop", "Hash Join", "Merge Join"):
            return int(node["Plan Rows"])
        todo.extend(node.get("Plans", ()))
    raise ValueError("no physical join was found")


def probe(config):
    client = PilotClient(config)
    try:
        # Same connection makes the temporary tables visible to the backend planner.
        db, cur = client.connection, client.cursor
        db.commit()
        cur.execute("CREATE TEMP TABLE doctor_probe_keys (id int PRIMARY KEY, grp int)")
        cur.execute("INSERT INTO doctor_probe_keys SELECT i, i % 10 FROM generate_series(1,100) AS i")
        cur.execute("CREATE TEMP TABLE doctor_probe_refs (key_id int, payload int)")
        cur.execute("""INSERT INTO doctor_probe_refs
                       SELECT (i - 1) % 100 + 1, i FROM generate_series(1,1000) AS i""")
        cur.execute("ANALYZE doctor_probe_keys")
        cur.execute("ANALYZE doctor_probe_refs")
        db.commit()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        cur.execute("SET LOCAL statement_timeout = 120000")
        keys = client.discover(QUERY)
        truth = {}
        for key in keys:
            # Only planner-generated subqueries of our two TEMP fixture tables.
            if "doctor_probe_" not in key or "SELECT" not in key.upper():
                raise ValueError("unexpected subquery for smoke fixture")
            cur.execute(key)
            truth[key] = int(cur.fetchone()[0])
        root_keys = [key for key in keys if "doctor_probe_keys" in key and "doctor_probe_refs" in key]
        if len(keys) != 3 or len(root_keys) != 1 or truth[root_keys[0]] != 400:
            raise ValueError("expected both base scans and one 400-row join")
        root = root_keys[0]
        estimates = dict(truth)
        estimates[root] = 17
        observation = client.measure(QUERY, estimates, truth)
        actual = {k: _join_rows(observation[k]) for k in ("selected", "repeat", "recost")}
        if actual != {"selected": 17, "repeat": 17, "recost": 400}:
            raise ValueError(f"PG did not consume all injected join estimates: {actual}")
        plan_ids = [digest(_physical(observation[k]["Plan"])) for k in actual]
        if len(set(plan_ids)) != 1:
            raise ValueError("fixed-plan true-cardinality recost changed the physical plan")
        # Change one input estimate enough to change the optimal build side.
        # Now simply replanning under truth cannot reproduce the estimated plan.
        ref_keys = [key for key in keys if "doctor_probe_refs" in key and key != root]
        if len(ref_keys) != 1:
            raise ValueError("expected a single reference-table estimate")
        alternate = estimates.copy()
        alternate[ref_keys[0]] = 1
        forced = client.measure(QUERY, alternate, truth)
        true_optimal = client.explain(QUERY, truth)
        target = digest(_physical(forced["selected"]["Plan"]))
        optimal = digest(_physical(true_optimal["Plan"]))
        if (not forced["fixing_hint"] or target == optimal or
                any(digest(_physical(forced[k]["Plan"])) != target for k in ("repeat", "recost"))):
            raise ValueError("expected a successful forced replay of a distinct physical plan")
        if _join_rows(forced["selected"]) != 17 or _join_rows(forced["recost"]) != 400:
            raise ValueError("injected and true row counts diverged during forced replay")
        optimal_cost = float(true_optimal["Plan"]["Total Cost"])
        cur.execute("SHOW server_version_num")
        version = int(cur.fetchone()[0])
        return {"status": "verified", "server_version_num": version, "subqueries": len(keys),
                "join_plan_rows": actual, "physical_plan_sha256": plan_ids[0],
                "estimated_cost": observation["selected"]["Plan"]["Total Cost"],
                "fixed_plan_true_cost": observation["true_cost"],
                "forced_replay": {"hint": forced["fixing_hint"], "selected_physical_sha256": target,
                                 "true_optimal_physical_sha256": optimal, "recost_physical_sha256": target,
                                 "estimated_cost": forced["selected"]["Plan"]["Total Cost"],
                                 "fixed_plan_true_cost": forced["true_cost"], "true_optimal_cost": optimal_cost,
                                 "p_error": forced["true_cost"] / optimal_cost}}
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = SimpleNamespace(db_host=os.environ.get("PGHOST", "localhost"),
                             db_port=int(os.environ.get("PGPORT", "5432")),
                             db_user=os.environ.get("PGUSER"), db_user_pwd=os.environ.get("PGPASSWORD", ""),
                             db=os.environ.get("PGDATABASE", "postgres"))
    result = json.dumps(probe(config), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
