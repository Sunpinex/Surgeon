"""Validate native merge-inner materialization replay against a known PG13 cost delta."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
from types import SimpleNamespace

from ..framework.pg_audit import _physical, digest
from ..framework.pilot_client import PilotClient


def probe(config):
    pilot = PilotClient(config)
    cur = pilot.cursor
    try:
        pilot.connection.commit()
        for table in ("doctor_mat_left", "doctor_mat_right"):
            cur.execute(f"CREATE TEMP TABLE {table} AS "
                        "SELECT 1+(i-1)%4000 AS k, (i-1)/4000 AS grp FROM generate_series(1,40000) i")
            cur.execute(f"CREATE INDEX ON {table}(k,grp)")
            # Full populations fit below the target's 300,000-row sample limit.
            for column in ("k", "grp"):
                cur.execute(f"ALTER TABLE {table} ALTER COLUMN {column} SET STATISTICS 1000")
            cur.execute(f"ANALYZE {table}")
        pilot.connection.commit()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        cur.execute("SET LOCAL statement_timeout=120000")
        cur.execute("SET LOCAL max_parallel_workers_per_gather=0")
        cur.execute("SET LOCAL pg_hint_plan.cardest_preserve_hash_mem=on")
        cur.execute("SET LOCAL cpu_operator_cost=0.0025")
        sql = ("SELECT COUNT(*) FROM doctor_mat_left a, doctor_mat_right b "
               "WHERE a.k=b.k AND a.grp=0 AND b.grp=0")
        # Fix the same index paths, orientation and join method in every control.
        # PostgreSQL chooses whether the optional Materialize is worth its cost.
        hint = "/*+ Leading((a b)) MergeJoin(a b) IndexOnlyScan(a) IndexOnlyScan(b) */"
        truth = {}
        for key in pilot.discover(sql):
            if "doctor_mat_" not in key:
                raise ValueError("unexpected relation in TEMP fixture discovery")
            cur.execute(key)
            truth[key] = cur.fetchone()[0]
        if len(truth) != 3 or set(truth.values()) != {4000}:
            raise ValueError("expected 4000 measured rows at each of three subplans")
        estimated = truth.copy()
        outer, = [key for key in truth if "doctor_mat_right" not in key]
        estimated[outer] = 40000

        def explain(cards, alias):
            cur.execute("SELECT set_config('cardest_doctor.replay_merge_material_inner',%s,true)", (alias,))
            return pilot.explain(sql, cards, hint)["Plan"]

        selected = explain(estimated, "")
        bare = explain(truth, "")
        unrelated = explain(truth, "unused_fixture_alias")
        replay = explain(truth, "b")
        base_shape, chosen_shape, replay_shape = map(_physical, (bare, selected, replay))
        if bare != unrelated or chosen_shape != replay_shape or base_shape == chosen_shape:
            raise RuntimeError("native Materialize replay or its unrelated-alias control changed the wrong plan")
        bare_join, = bare["Plans"]
        forced_join, = replay["Plans"]
        scan = bare_join["Plans"][1]
        material = forced_join["Plans"][1]
        inner, = material["Plans"]
        if (forced_join["Node Type"] != "Merge Join" or scan["Node Type"] != "Index Only Scan" or
                material["Node Type"] != "Materialize" or inner["Node Type"] != "Index Only Scan" or
                (scan["Alias"], inner["Alias"]) != ("b", "b")):
            raise RuntimeError("fixture did not produce the required merge and index scan")
        # Both key ranges are identical; every key occurs exactly once after filtering.
        # With no rescans or skipped rows, PG13 adds one cpu_operator_cost per inner row.
        def cost(node):
            return Decimal(str(node["Total Cost"]))
        charge = Decimal(scan["Plan Rows"]) * Decimal("0.0025")
        if (scan["Plan Rows"] != 4000 or cost(replay) - cost(bare) != charge or
                cost(material) - cost(inner) != charge or cost(scan) != cost(inner)):
            raise RuntimeError("merge path or Materialize node omitted the native tuple charge")
        return {"status": "verified", "postgres_sha256": pilot.deployment["postgres_sha256"],
                "fixture_true_rows_per_subplan": 4000, "estimated_outer_rows": 40000, "cpu_operator_cost": 0.0025,
                "expected_native_charge": float(charge), "true_bare_plan_cost": bare["Total Cost"],
                "true_replayed_plan_cost": replay["Total Cost"], "unrelated_alias_plan_cost": unrelated["Total Cost"],
                "true_index_cost": inner["Total Cost"], "true_materialize_cost": material["Total Cost"],
                "selected_shape_sha256": digest(chosen_shape), "replayed_shape_sha256": digest(replay_shape),
                "unforced_true_shape_sha256": digest(base_shape)}
    finally:
        pilot.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = SimpleNamespace(db_host=os.environ.get("PGHOST", "localhost"), db_port=int(os.environ.get("PGPORT", 5432)),
                             db_user=os.environ.get("PGUSER"), db_user_pwd=os.environ.get("PGPASSWORD", ""),
                             db=os.environ.get("PGDATABASE", "postgres"))
    report = json.dumps(probe(config), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
