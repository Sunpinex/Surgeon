"""Run the complete local PG13.1 plan audit for an identified PRICE candidate.

    python -m cardest_doctor.integration.live_audit --request request.json \
        --baseline artifacts/official/results/model_params.pth --stats STATS_DIRECTORY \
        --candidate-patches patches.json --snapshot imdb-immutable-v1 \
        --cache counts.sqlite --audit-dir receipts

PGHOST/PGPORT/PGUSER/PGDATABASE and PGPASSFILE select the same immutable
local PilotScope instance for counts, feature EXPLAIN and plan replay.
The optional movie-key counter can be supplied via --factorized-cache; all queries
outside its proven exact algebra are counted by PostgreSQL.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

from cardest_doctor.framework.pg_audit import collect, review, _read
from .audit_inputs import AuditInputSource, PostgreSQLInputs


@contextmanager
def local_live_inputs(*, timeout_ms=120000):
    """Use the same local libpq endpoint for preparing inputs and collecting plans."""
    try:
        from psycopg import connect
    except ImportError:
        from psycopg2 import connect
    config = SimpleNamespace(db=os.environ["PGDATABASE"], db_host=os.environ.get("PGHOST", "127.0.0.1"),
                             db_port=int(os.environ.get("PGPORT", 5432)), db_user=os.environ["PGUSER"],
                             db_user_pwd=os.environ.get("PGPASSWORD"), timeout_ms=timeout_ms)
    params = dict(host=config.db_host, port=config.db_port, dbname=config.db,
                  user=config.db_user, password=config.db_user_pwd)
    with closing(connect(**params)) as connection:
        backend = PostgreSQLInputs(connection, connection, timeout_ms=timeout_ms)
        backend.verify_planner()
        yield config, backend


def live_provider(*, stats, baseline, snapshot_id, audit_dir, cache_path,
                  factorized=None, timeout_ms=120000, local_snapshot_id=None, schema=None, proper_encoder=None):
    """Return a trusted judge callback, optionally using a query-only encoder."""
    def run(request, candidate):
        with local_live_inputs(timeout_ms=timeout_ms) as (config, backend):
            with closing(AuditInputSource(request, stats, baseline, candidate, backend, cache_path=cache_path,
                                          snapshot_id=snapshot_id, factorized=factorized, local_plan_truth=local_snapshot_id is not None,
                                          schema=schema, proper_encoder=proper_encoder)) as source:
                return collect(request, config, snapshot_id=snapshot_id, audit_dir=audit_dir, card_source=source, local_snapshot_id=local_snapshot_id)
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("request", "baseline", "stats", "cache", "audit-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--candidate-patches", type=Path)
    g.add_argument("--candidate-checkpoint", type=Path)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--allow-local-plan-truth", action="store_true")
    p.add_argument("--factorized-cache", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--timeout-ms", type=int, default=120000)
    args = p.parse_args()
    if args.threads <= 0 or args.timeout_ms <= 0:
        p.error("threads and timeout must be positive")
    import torch
    from cardest_doctor.adapters.price_adapter import PRICEAdapter
    from price.engine import load_checkpoint
    from price.stats import DatabaseStats
    torch.set_num_threads(args.threads)
    baseline = PRICEAdapter(load_checkpoint(args.baseline), device=args.device)
    candidate = PRICEAdapter(load_checkpoint(args.candidate_checkpoint or args.baseline), device=args.device)
    if args.candidate_patches:
        for spec in _read(args.candidate_patches):
            candidate.apply_patch(spec)
    stats = (DatabaseStats.from_official(args.stats, bins=baseline.model.config.bins)
             if args.stats.is_dir() else DatabaseStats.load(args.stats))
    request = _read(args.request)
    from cardest_doctor.experiment import freeze_id
    if freeze_id(baseline) != request["baseline_id"] or freeze_id(candidate) != request["candidate_id"]:
        p.error("predictor identities differ from the requested pair")
    previous = os.umask(0o077)
    try:
        scope = args.snapshot if args.allow_local_plan_truth else None
        result = review(request, args.audit_dir, local_snapshot_id=scope)
        if result["status"] != "verified":
            factorized = None
            if args.factorized_cache:
                from cardest_doctor.integration.factorized import MovieJoinCounter
                factorized = MovieJoinCounter.from_cache(args.factorized_cache, snapshot_id=args.snapshot)
            driver = live_provider(stats=stats, baseline=baseline, snapshot_id=args.snapshot,
                                   audit_dir=args.audit_dir, cache_path=args.cache, factorized=factorized,
                                   timeout_ms=args.timeout_ms, local_snapshot_id=scope)
            result = driver(request, candidate)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if result["status"] != "verified":
            raise SystemExit(1)
    finally:
        os.umask(previous)


if __name__ == "__main__":
    main()
