# Replaying a hash join's outer scan projection

`hash_outer_replay.patch` targets the PilotScope PostgreSQL 13.1 commit `3f119f5cf76f1121a434d658a87633c1b9eacc06`. Build the audit engine with `tools/build_pg13_replay.sh`. The file SHA-256 is `5b01b106cfde31749e77702f61624671f507dd44c4a47a1c8c6f8c2b8aab3081`.

In PostgreSQL 13.1, `create_hashjoin_plan` requests a compact outer projection if the previously selected `HashPath` expects multiple batches. Replacing estimated cardinalities with true subplan counts can change the expected batch count. The join order, methods and indexes can then match while the scan's `Output` differs. That difference matters to the fixed-plan comparison.

For a hash join whose direct outer input is a base-table scan, the audit client can pass two transaction-local string settings. Each accepts comma-separated SQL relation aliases. `cardest_doctor.replay_small_tlist` requests the compact path target. `cardest_doctor.replay_physical_tlist` clears that preference and lets the stock eligibility checks choose the physical target list. A conflicting request fails. Unlisted aliases use PostgreSQL's normal batch-count rule. The process reads the settings during path-to-plan conversion, after cost estimation and path selection. `work_mem`, hash-table costing, scan qualifications and join semantics keep their normal planner values. The native EXPLAIN output must pass the same ordered tree, index, expression and target-list comparison as every other replay.

The provisioning record distinguishes this source overlay from the authors' original executable. The hint plugin's hash-memory change is a separate overlay. Formal runs record the executable and plugin fingerprints together.

## Keeping the same hash memory budget

`preserve_hash_mem.patch` adds the Boolean setting `pg_hint_plan.cardest_preserve_hash_mem` to pg_hint_plan 1.3.9 for PG13. Its default is off. Upstream raises the hash memory allowance internally when a positive `HashJoin` hint is in effect. With this setting on, the hint uses the session's existing `work_mem` and `hash_mem_multiplier`. Audit sessions enable it for both ordinary planning and fixed-plan replay. The build command above installs both patches.

With the running instance's libpq environment set, run the following in `price_repro/`. The probe creates two session-local temporary tables, gathers statistics and uses their measured subquery cardinalities.

```bash
python -m cardest_doctor.integration.probe_hash_spill --output hash-spill.json
```

At 64 kB and a hash multiplier of one, the original positive hint reduced planned cost from 4090.87 to 3110.87 for a 5199-row build input. The patched hint and exact replay both returned 4090.87. At 399 build rows all three returned 2450.87. Both replays matched their originally selected physical plans, including scan projections. The recorded run is in [pg13_hash_spill.json](../../../doctor_runs/pg13_hash_spill.json).

## Optional materialization below a merge join

`merge_inner_replay.patch` targets `final_cost_mergejoin` in the same PostgreSQL 13.1 revision. Its SHA-256 is `7d75dd4f1e004ce8046dfcf15189e0fca88a600b1124538ffd99168e9749cead`. When an observed target contains a `Materialize` on a direct ordered index scan of a named inner relation, the client can list its alias in `cardest_doctor.replay_merge_material_inner`. This requests the native `materialize_inner` branch before PostgreSQL adds `mat_inner_cost` to the join. It never removes a required spool. PostgreSQL computes both alternatives using the supplied true cardinalities, performs its usual path comparisons, then creates and costs the physical plan. Full tree validation is still required. `tests/test_pg13_projection.py` exercises both overlays against an isolated PostgreSQL instance.

## PostgreSQL 13.1 replay v4

`aggregate_merge_replay.patch` applies on top of the three v3 overlays. The v4 backend advertises a read-only capability, and the audit client requires an explicit build manifest. Two additional transaction-local controls are available for re-costing witnessed plans.

- `cardest_doctor.replay_plain_aggregate` builds a native Gather from the existing parallel input path and applies an ordinary top-level aggregate. PostgreSQL uses the true cardinalities and its native Gather and aggregate cost formulas.
- `cardest_doctor.replay_merge_bare_inner` suppresses optional materialization for a named, directly ordered inner index scan that supports mark/restore. PostgreSQL computes the original bare inner cost. Materialization on other inputs continues to follow the normal rules.

The client checks the selected and re-costed trees field by field. It restores each replay setting at the end of the re-costing attempt. v4 receipts record the backend, build manifest and overlay digests. The v3 receipt and timing paths retain their existing format. Use a separate receipt directory for each version.

From this repository's `price_repro/` directory, build v4 from the existing compiled v3 runtime. Prepare a separate `data` directory with a copy of the stopped v3 snapshot and a private `pgpass` for an unused loopback port.

```bash
bash tools/build_pg13_replay_v4.sh ../.runtime ../.runtime/pg13-v4-example
python tools/postgres_job.py --runtime ../.runtime/pg13-v4-example start
eval "$(python tools/postgres_job.py --runtime ../.runtime/pg13-v4-example env)"
export DOCTOR_PG_ENGINE_MANIFEST="$PWD/../.runtime/pg13-v4-example/replay-engine.json"
```

## Replaying a parameterized inner index scan

`parameterized_index_replay.patch` adds v5 on top of v4. A nested loop can supply different outer relations to the same inner index scan. Changing that dependency can move an equality between `Index Cond` and `Join Filter`, which affects native index and join costs.

For a selected direct inner `Index Scan` or `Index Only Scan`, the client can set `cardest_doctor.replay_index_outer` during true-cardinality recost. Each rule has the form `scan_alias:index_name=outer_alias,outer_alias`, with semicolons between rules. The native overlay selects generated index paths with the exact `required_outer` set before path pruning, then checks the chosen inner path. PostgreSQL calculates all path costs with its original functions. The client restores the setting with a savepoint and accepts the recost only after a complete physical plan comparison. Paths with matching outer sets and different predicates remain subject to this comparison.

From `price_repro/`, build a separately attested backend and use a separate copy of the stopped benchmark snapshot.

```bash
bash tools/build_pg13_replay_v5.sh ../.runtime/pg13-v4-final ../.runtime/pg13-v5-example
```

Set `DOCTOR_PG_ENGINE_MANIFEST` to the new runtime's `replay-engine.json` when auditing against that backend.

## Replaying a partial aggregate with merge inner materialization

`parallel_finalize_replay.patch` adds v6 on top of v5. For a plain Finalize Aggregate over a non-single-copy Gather and a plain Partial Aggregate, the client uses the original Gather worker count to retain a matching native partial aggregation path. A replay whose only remaining differences are missing `Materialize` nodes above direct Merge Join inner index scans can use the existing `cardest_doctor.replay_merge_material_inner` setting in the same savepoint. PostgreSQL computes the partial aggregate, Gather and materialization costs using the injected true cardinalities and the session's existing memory and parallel settings.

The client restores the replay settings after each attempt and requires equality of the complete physical plan before returning a cost. The audit checks each named materialized index against the selected plan.

## Keeping a base Gather below a Nested Loop

`nested_outer_gather_replay.patch` adds v7 on top of v6. A witnessed simple aggregate over a serial Nested Loop can have a Gather over a parallel sequential scan as its direct outer input. For this shape the client passes the original alias and worker count to `cardest_doctor.replay_nested_outer_gather` as `alias:workers` inside the fixed-plan savepoint. The backend retains a matching native partial sequential scan in an ordinary Gather and uses the stock Gather costing. If that partial scan is absent, the ordinary path generation proceeds. By default the selector is empty. Every recost still requires the same complete physical tree and the same planned workers.
