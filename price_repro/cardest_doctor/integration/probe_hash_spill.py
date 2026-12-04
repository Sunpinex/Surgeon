"""Check PG13 + patched pg_hint_plan recosts under a controlled 64 kB hash budget.

The disposable TEMP fixture deliberately crosses PostgreSQL's hash-batch
threshold. A stock positive HashJoin hint increases the memory allowance;
the audit-mode GUC must reproduce the unhinted spiller's original cost.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from ..framework.pg_audit import _physical, digest
from ..framework.pilot_client import PilotClient


def probe(config):
    pilot = PilotClient(config)
    db, cur = pilot.connection, pilot.cursor
    try:
        db.commit()
        cur.execute("CREATE TEMP TABLE doctor_proj_a AS "
                    "SELECT i AS id, i/400 AS grp, i AS payload FROM generate_series(1,12000) AS i")
        cur.execute("CREATE TEMP TABLE doctor_proj_b AS "
                    "SELECT (i-1)%12000+1 AS key_id, i AS payload FROM generate_series(1,120000) AS i")
        cur.execute("ANALYZE doctor_proj_a")
        cur.execute("ANALYZE doctor_proj_b")
        db.commit()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        cur.execute("SET LOCAL max_parallel_workers_per_gather = 0")
        cur.execute("SET LOCAL statement_timeout = 120000")
        cur.execute("SET LOCAL work_mem = '64kB'")
        cur.execute("SET LOCAL hash_mem_multiplier = 1")
        cur.execute("SELECT vartype,boot_val FROM pg_settings "
                    "WHERE name='pg_hint_plan.cardest_preserve_hash_mem'")
        if cur.fetchone() != ("bool", "off"):
            raise RuntimeError("expected a registered opt-in hash-memory-preservation GUC")
        outputs = []
        for bound, estimate in ((13, 40), (1, 4900)):
            sql = ("SELECT COUNT(*) FROM doctor_proj_a a, doctor_proj_b b "
                   f"WHERE a.id=b.key_id AND a.grp < {bound}")
            truth = {}
            for key in pilot.discover(sql):
                if "doctor_proj_" not in key:
                    raise ValueError("unexpected table in TEMP fixture discovery")
                cur.execute(key)
                truth[key] = int(cur.fetchone()[0])
            keys_a = [key for key in truth if "doctor_proj_b" not in key]
            if len(truth) != 3 or len(keys_a) != 1:
                raise ValueError("expected three enumerated subqueries")
            estimates = truth.copy()
            estimates[keys_a[0]] = estimate
            hint = '/*+ HashJoin("b" "a") */'
            cur.execute("SET LOCAL pg_hint_plan.cardest_preserve_hash_mem = off")
            stock = pilot.explain(sql, truth, hint)["Plan"]
            cur.execute("SET LOCAL pg_hint_plan.cardest_preserve_hash_mem = on")
            control = pilot.explain(sql, truth)["Plan"]
            patched = pilot.explain(sql, truth, hint)["Plan"]
            if _physical(control) != _physical(patched) or control["Total Cost"] != patched["Total Cost"]:
                raise RuntimeError("positive hash hint changed the native memory-constrained plan or cost")
            if bound == 13 and stock["Total Cost"] >= control["Total Cost"]:
                raise RuntimeError("positive control did not detect pg_hint_plan's implicit memory increase")
            event = pilot.measure(sql, estimates, truth)
            chosen = digest(_physical(event["selected"]["Plan"]))
            recost = digest(_physical(event["recost"]["Plan"]))
            truth_shape = digest(_physical(control))
            if chosen == truth_shape or chosen != recost or event["true_cost"] != control["Total Cost"]:
                raise RuntimeError("projection replay failed to preserve physical plan and calibrated native cost")
            outputs.append({"injected_inner_rows": estimate, "true_inner_rows": truth[keys_a[0]],
                            "stock_hash_hint_cost": stock["Total Cost"], "unhinted_true_cost": control["Total Cost"],
                            "guarded_hash_hint_cost": patched["Total Cost"], "forced_true_cost": event["true_cost"],
                            "original_plan_sha256": chosen, "forced_plan_sha256": recost,
                            "natural_true_plan_sha256": truth_shape})
        return {"status": "verified", "work_mem": "64kB", "hash_mem_multiplier": 1, "controls": outputs}
    finally:
        pilot.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = SimpleNamespace(db_host=os.environ.get("PGHOST", "localhost"), db_port=int(os.environ.get("PGPORT", 5432)),
                          db_user=os.environ.get("PGUSER"), db_user_pwd=os.environ.get("PGPASSWORD", ""),
                          db=os.environ.get("PGDATABASE", "postgres"))
    result = json.dumps(probe(cfg), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
