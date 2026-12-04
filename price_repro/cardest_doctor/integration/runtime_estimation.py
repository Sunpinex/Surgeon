"""Online cardinality-vector inference for repeated, plan-bound runtime measurements.

For PRICE, offline preparation obtains the unmodified PG optimizer input for each
proper multi-table subquery. MSCN builds predicate bitmaps from pinned table samples.
No neural prediction is cached. Each serving call parses and
featurizes parent and subqueries, executes the frozen model, and assembles the
actual vector passed to PG. The published PRICE benchmark supplies single-table
truth to both arms; these observed statistics are retrieved from the audit receipt.
Filtered L3 guards also use exact bounds recorded in the pinned receipt, so no
additional database count is needed in the measured serving path.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import time

from cardest_doctor.framework.pg_audit import _atomic_json, _read, digest, review
from .audit_inputs import PostgreSQLInputs, _connect, parse_subquery
from price.data import Example
from price.features import DatabaseStats, featurize
from price.sql import parse_sql


def _inputs(request_path, receipt_path):
    request = _read(Path(request_path))
    receipt_path = Path(receipt_path)
    if receipt_path.stem != digest(request):
        raise ValueError("receipt filename differs from frozen request identity")
    receipt = _read(receipt_path)
    checked = review(request, receipt_path.parent, local_snapshot_id=request.get("local_plan_snapshot_id"))
    if checked.get("status") != "verified":
        raise ValueError("runtime measurement requires a verified pinned plan receipt")
    return request, receipt, checked["receipt_sha256"]


def prepare_pg_inputs(request_path, receipt_path, output, conn):
    """Run EXPLAIN SELECT 1 once per distinct proper subquery on the audit PG."""
    started = time.perf_counter()
    request, receipt, receipt_sha = _inputs(request_path, receipt_path)
    planner = PostgreSQLInputs(conn, conn)
    planner.verify_planner()
    database = planner._value(conn, "SELECT current_database()")
    if database != receipt["database"]:
        raise ValueError("planner connection uses a different database from the audited receipt")
    collected = {}
    references = {"root": 0, "single": 0, "proper": 0}
    for rows in receipt["rows"].values():
        for row in rows.values():
            root = row["cards"]["root_key"]
            for key in row["subqueries"]:
                if key == root:
                    references["root"] += 1
                    continue
                q = parse_subquery(key, None)
                if len(q.tables) == 1:
                    references["single"] += 1
                    continue
                references["proper"] += 1
                if key not in collected:
                    pg = planner.estimate(q)
                    if type(pg) is not int or pg < 0:
                        raise ValueError("PG returned invalid Plan Rows")
                    collected[key] = pg
    artifact = {"schema": 1, "snapshot_id": receipt["snapshot_id"], "request_sha256": digest(request),
                "receipt_sha256": receipt_sha, "database": database, "planner_version_num": 130001,
                "counts": references, "proper_pg_rows": collected, "elapsed_s": time.perf_counter() - started}
    _atomic_json(Path(output), artifact)
    return {**references, "distinct_proper": len(collected), "elapsed_s": artifact["elapsed_s"]}


def _read_split_roots(data_dir, request, *, use_pg=True):
    roots = {}
    for split in ("golden", "blind"):
        records = {}
        with (Path(data_dir) / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                data = json.loads(line)
                key = str(data["id"])
                if key in records:
                    raise ValueError("duplicated root feature identity")
                records[key] = (data["sql"], data["pg_estimate"] if use_pg else None)
        bound = request["rows"][split]
        if set(records) != set(bound) or any(sql != bound[i]["sql"] for i, (sql, _) in records.items()):
            raise ValueError("root SQL or membership differs from audited split")
        roots[split] = records
    return roots


def _verified_split_roots(data_dir, request, *, use_pg=True):
    from cardest_doctor import datasets

    root = Path(data_dir)
    datasets.check(root / "manifest.json", datasets.EXPERIMENT_MANIFEST_SHA)
    manifest = _read(root / "manifest.json")
    for role in ("golden", "blind"):
        filename = role + ".jsonl"
        datasets.check(root / filename, manifest["files"][filename])
    return _read_split_roots(root, request, use_pg=use_pg)


def _restore_candidate(models, request, patches):
    from cardest_doctor.experiment import freeze_id

    for spec in _read(Path(patches)):
        models["candidate"].apply_patch(spec)
    for arm, model in models.items():
        if freeze_id(model) != request[arm + "_id"]:
            raise ValueError(f"{arm} checkpoint differs from the audited identity")


class RuntimeEstimator:
    """Serving callback for a single query/arm; no saved model estimates used as output."""
    def __init__(self, models, stats, roots, receipt, pg_rows, *, filtered_arms=(), query_encoder=None, schema=None):
        self.models, self.stats, self.roots = models, stats, roots
        self.receipt, self.pg_rows = receipt, pg_rows
        self.schema = stats.schema if query_encoder is None else schema
        self.query_encoder = query_encoder
        self.filtered_arms = frozenset(filtered_arms)
        if self.filtered_arms:
            for rows in receipt["rows"].values():
                for row in rows.values():
                    cards = row["cards"]
                    root = cards["root_key"]
                    neural_keys = {key for key in row["subqueries"]
                                   if key == root or len(parse_subquery(key, self.schema).tables) > 1}
                    bounds = cards.get("filtered_cartesian_bounds")
                    if (not isinstance(bounds, dict) or set(bounds) != neural_keys
                            or any(type(value) is not int or value < 0 or value < cards["truth"][key]
                                   for key, value in bounds.items())):
                        raise ValueError("filtered L3 guard requires complete exact bounds from the pinned audit receipt")

    @classmethod
    def from_files(cls, *, receipt, request, data_dir, stats_dir, checkpoint, patches, pg_cache,
                   device="cpu", threads=2):
        import torch
        from cardest_doctor.adapters.price_adapter import PRICEAdapter
        from price.engine import load_checkpoint

        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        req, bundle, sha = _inputs(request, receipt)
        pg = _read(Path(pg_cache))
        if (pg["schema"] != 1 or pg["receipt_sha256"] != sha or pg["request_sha256"] != digest(req)
                or pg["snapshot_id"] != bundle["snapshot_id"] or pg["database"] != bundle["database"]
                or pg["planner_version_num"] != 130001):
            raise ValueError("PG feature cache is not bound to the requested plan receipt")
        from cardest_doctor import datasets

        # Only the two measured workload roles are opened here.
        roots = _verified_split_roots(data_dir, req)
        for path, expected in datasets.EXPECTED.items():
            if path.parent == datasets.STATS:
                datasets.check(Path(stats_dir) / path.name, expected)
        stats = DatabaseStats.from_official(stats_dir)
        models = {arm: PRICEAdapter(load_checkpoint(checkpoint), device=device) for arm in ("baseline", "candidate")}
        _restore_candidate(models, req, patches)
        filtered_arms = {arm for arm, model in models.items() if "filtered_cartesian" in model.post_guards}
        return cls(models, stats, roots, bundle, pg["proper_pg_rows"], filtered_arms=filtered_arms)

    @classmethod
    def from_mscn_files(cls, *, receipt, request, data_dir, checkpoint, patches, factorized_cache,
                        device="cpu", threads=2):
        import torch
        from cardest_doctor.adapters.mscn_adapter import MSCNAdapter
        from .mscn_imdb import FROZEN_SOURCE, JobFeatures, _load_checkpoint

        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        req, bundle, _ = _inputs(request, receipt)
        if bundle["snapshot_id"] != FROZEN_SOURCE or req.get("local_plan_snapshot_id") != FROZEN_SOURCE:
            raise ValueError("MSCN serving requires the audited JOB bitmap snapshot")
        roots = _verified_split_roots(data_dir, req, use_pg=False)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        encoder = JobFeatures(factorized_cache, seed=payload["sample_seed"])
        models = {arm: MSCNAdapter(_load_checkpoint(payload, encoder).model, device=device)
                  for arm in ("baseline", "candidate")}
        _restore_candidate(models, req, patches)
        return cls(models, None, roots, bundle, None, query_encoder=encoder.encode_query, schema=encoder.schema)

    def estimate(self, split, identifier, arm):
        """Time and return the newly computed map to send to the real planner.

        PRICE uses frozen PG inputs while MSCN computes sample bitmaps. Inference
        time includes collation, model, device synchronization/transfer, and
        conversion to cardinality (the adapter returns a host NumPy vector).
        """
        start = time.perf_counter_ns()
        identifier = str(identifier)
        evidence = self.receipt["rows"][split][identifier]
        model = self.models[arm]
        root = evidence["cards"]["root_key"]
        parent_sql, pg = self.roots[split][identifier]
        bounds = evidence["cards"]["filtered_cartesian_bounds"] if arm in self.filtered_arms else None

        def example(q, key):
            if self.query_encoder is not None:
                return self.query_encoder(q)
            features = featurize(self.stats, q, artifact_compat=True)
            pg_value = pg if key == root else self.pg_rows[key]
            return Example(features, pg_value, filtered_cartesian_bound=bounds[key] if bounds is not None else None)

        batch = [example(parse_sql(parent_sql, self.schema), root)]
        neural_keys = [root]
        single_keys = []
        for key in evidence["subqueries"]:
            if key == root:
                continue
            q = parse_subquery(key, self.schema)
            if len(q.tables) == 1:
                single_keys.append(key)
            else:
                batch.append(example(q, key))
                neural_keys.append(key)
        ready = time.perf_counter_ns()
        estimates = model.predict(batch, return_raw_log=False)
        inferred = time.perf_counter_ns()
        if len(estimates) != len(batch):
            raise ValueError("estimator output count differs from neural inputs")
        vector = {key: float(v) for key, v in zip(neural_keys, estimates)}
        vector.update((k, evidence["cards"]["truth"][k]) for k in single_keys)
        if any(not math.isfinite(n) or n < 0 for n in vector.values()):
            raise ValueError("nonfinite or negative neural estimate")
        reference = evidence["cards"][arm]
        if vector.keys() != reference.keys():
            raise ValueError("regenerated vector does not cover the exact planner keys")
        delta = max(abs(vector[k] - reference[k]) / max(1., reference[k]) for k in vector)
        if delta > 1e-4:
            raise ValueError(f"recomputed estimate exceeds reference tolerance ({delta:.3g}); verify inputs")
        finished = time.perf_counter_ns()
        return vector, {"feature_ms": (ready-start)/1e6, "model_ms": (inferred-ready)/1e6,
                        "card_vector_ms": (finished-inferred)/1e6, "estimator_ms": (finished-start)/1e6,
                        "input_count": len(batch), "single_count": len(single_keys),
                        "max_reference_relative_delta": delta}


def verify_serving(estimator, output):
    """Validate and time both arms on all parents; this job executes no SQL."""
    from collections import defaultdict
    from tempfile import NamedTemporaryFile
    import numpy as np
    import os

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stages = ("feature_ms", "model_ms", "card_vector_ms", "estimator_ms")
    timings = defaultdict(list)
    max_delta, observations = 0., 0
    for arm in ("baseline", "candidate"):
        first = next(iter(estimator.roots["golden"]))
        estimator.estimate("golden", first, arm)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False, encoding="utf-8") as store:
        name = Path(store.name)
        try:
            for split in ("golden", "blind"):
                for i, ident in enumerate(sorted(estimator.roots[split])):
                    arms = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
                    for arm in arms:
                        _, metrics = estimator.estimate(split, ident, arm)
                        store.write(json.dumps(dict(split=split, id=ident, arm=arm, **metrics),
                                               allow_nan=False) + "\n")
                        for stage in stages:
                            timings[(arm, stage)].append(metrics[stage])
                        max_delta = max(max_delta, metrics["max_reference_relative_delta"])
                        observations += 1
            store.close()
            os.replace(name, output)
        finally:
            name.unlink(missing_ok=True)
    summary = {}
    for (arm, stage), values in timings.items():
        summary.setdefault(arm, {})[stage] = dict(mean=float(np.mean(values)),
                p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)))
    return {"observations": observations, "max_reference_relative_delta": max_delta, "timing_ms": summary}


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="collect PG features from the unchanged audited database")
    for arg in ("request", "receipt", "output"):
        prepare.add_argument("--" + arg, required=True, type=Path)
    verify = sub.add_parser("verify", help="time fresh PRICE serving and validate both vectors for every parent")
    verify_mscn = sub.add_parser("verify-mscn", help="time fresh MSCN serving and validate both vectors for every parent")
    for command, fields in ((verify, ("stats-dir", "pg-cache")), (verify_mscn, ("factorized-cache",))):
        for field in ("request", "receipt", "data-dir", "checkpoint", "patches", "output", *fields):
            command.add_argument("--" + field, required=True, type=Path)
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", default=2, type=int)
    args = p.parse_args()
    previous = os.umask(0o077)
    try:
        if args.command == "prepare":
            with closing(_connect("")) as conn:
                summary = prepare_pg_inputs(args.request, args.receipt, args.output, conn)
        else:
            kwargs = vars(args).copy()
            del kwargs["command"], kwargs["output"]
            load = RuntimeEstimator.from_files if args.command == "verify" else RuntimeEstimator.from_mscn_files
            summary = verify_serving(load(**kwargs), args.output)
        print(json.dumps(summary))
    finally:
        os.umask(previous)


if __name__ == "__main__":
    main()
