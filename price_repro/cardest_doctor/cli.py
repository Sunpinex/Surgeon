"""Operate the CardEst-Doctor IMDB experiment from the extracted project root."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from price.data import Example
from price.engine import load_checkpoint
from price.features import DatabaseStats, featurize
from price.sql import parse_sql
from price.workload import read_records

from . import datasets
from .adapters.price_adapter import PRICEAdapter
from .experiment import ExperimentConfig, freeze_id, run_experiment, _write_json
from .framework.judge import Judge, q_metrics


FINAL_STATS = {
    "abbrev_col_type.pkl": "16fd623ca4adc9381b2ee9e25212621dce8934c7c0a5f931d2e780f0037ec53b",
    "fanout40.pkl": "8631b5d6a93afa40e703bf1c239b3b9f0f53cb83474e2d0e60069bc6bed30449",
    "histogram40.pkl": "ea7527dba4d6599eaf54f5775680f4f524da1c8d9932e2e27e2877aa5c88133c",
    "size.pkl": "e576e4c3c5e3d08332369eec3bb1e6fd4fb41afac0cf23d2d103f5168fcb69fc",
    "summary40.pkl": "11fea6f49764ad6abc5724d570150d0cb497d0b82d506080bcea276352601bb9",
}


def _publish_once(path, record):
    """Expose a complete, private JSON file exactly once, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def encode_rows(records, stats, *, bound=None):
    schema = stats.schema
    output = {}
    for row in records:
        if row.cardinality is None or row.pg_estimate is None:
            raise ValueError(f"missing label or PG estimate at line {row.line}")
        key = str(row.query_id)
        if key in output:
            raise ValueError("duplicate row identity")
        q = parse_sql(row.sql, schema)
        groups = tuple(np.asarray(x, dtype=np.float32) for x in featurize(stats, q, artifact_compat=True))
        output[key] = (row.sql, row.cardinality, Example(
            groups, row.pg_estimate, row.cardinality,
            filtered_cartesian_bound=bound(q) if bound is not None else None))
    return output


def _judge_inputs(rows):
    return {key: (sql, truth, replace(example, cardinality=None))
            for key, (sql, truth, example) in rows.items()}


def _snapshot_id(args):
    manifest = getattr(args, "live_audit_manifest", None)
    if manifest is None:
        return args.local_snapshot_id
    snapshot = datasets.digest(manifest)
    if args.local_snapshot_id is not None and args.local_snapshot_id != snapshot:
        raise ValueError("local snapshot ID differs from the live audit manifest")
    return snapshot


def _factorized_counter(args, snapshot_id):
    path = getattr(args, "factorized_cache", None)
    if path is None:
        return None
    from .integration.factorized import MovieJoinCounter
    return MovieJoinCounter.from_cache(path, snapshot_id=snapshot_id)


@contextmanager
def _filtered_bounds(args, snapshot_id, factorized):
    if not getattr(args, "filtered_bounds", False):
        yield None
        return
    from .integration.audit_inputs import TruthCache, filtered_cartesian_bound, snapshot_count
    from .integration.live_audit import local_live_inputs

    cache_path = args.live_audit_cache or args.audit_dir / "counts.sqlite"
    with ExitStack() as stack:
        cache = stack.enter_context(closing(TruthCache(cache_path, snapshot_id)))
        backend = None

        def count(query):
            nonlocal backend
            if backend is None:
                if not all(os.environ.get(key) for key in ("PGUSER", "PGDATABASE")):
                    raise ValueError("exact filtered count is missing and the local PostgreSQL connection is unset")
                _, backend = stack.enter_context(local_live_inputs())
            return backend.count(query)

        fallback = SimpleNamespace(count=count)
        def bound(query):
            return filtered_cartesian_bound(query, lambda single: snapshot_count(
                single, cache=cache, factorized=factorized, backend=fallback))

        yield bound


def _load_price(args, *, visible_only=False):
    if args.threads < 1 or args.batch_size < 1:
        raise ValueError("threads and batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no CUDA device is visible to this process")
    torch.set_num_threads(args.threads)
    datasets.verify(args.data, datasets.EXPERIMENT_MANIFEST_SHA, visible_only=visible_only)
    for path, fingerprint in datasets.EXPECTED.items():
        if path.parent == datasets.STATS:
            datasets.check(args.inputs / path, fingerprint)
    stats = DatabaseStats.from_official(args.inputs / datasets.STATS)
    weights = args.official / "results/model_params.pth"
    datasets.check(weights, datasets.CHECKPOINT_SHA)
    model = PRICEAdapter(load_checkpoint(weights), device=args.device, batch_size=args.batch_size)
    return stats, weights, model


def _development(args):
    manifest = getattr(args, "live_audit_manifest", None)
    snapshot_id = _snapshot_id(args)
    stats, weights, model = _load_price(args)
    factorized = _factorized_counter(args, snapshot_id)
    with _filtered_bounds(args, snapshot_id, factorized) as bound:
        sets = {name: encode_rows(read_records(args.data / f"{name}.jsonl"), stats, bound=bound)
                for name in ("support", "golden", "blind")}
    provider = None
    if manifest is not None and args.command == "run":
        from .integration.live_audit import live_provider
        if not all(os.environ.get(name) for name in ("PGUSER", "PGDATABASE")):
            raise ValueError("live audit requires the local PostgreSQL connection environment")
        original = PRICEAdapter(load_checkpoint(weights), device=args.device, batch_size=args.batch_size)
        provider = live_provider(stats=stats, baseline=original, snapshot_id=snapshot_id,
                                 audit_dir=args.audit_dir, cache_path=args.live_audit_cache or args.audit_dir / "counts.sqlite",
                                 factorized=factorized, local_snapshot_id=snapshot_id)
    judge = Judge(golden=_judge_inputs(sets["golden"]), blind=_judge_inputs(sets["blind"]), baseline_predictor=model,
                  baseline_id=freeze_id(model), audit_dir=args.audit_dir, batch_size=args.batch_size,
                  local_snapshot_id=snapshot_id, audit_provider=provider)
    return sets, model, judge


def _workload_profile(support, args, snapshot_id):
    from .integration.workload_profile import describe_imdb_workload
    return describe_imdb_workload(
        (row[0] for row in support.values()), manifest_path=args.live_audit_manifest, snapshot_id=snapshot_id)


def _dossier(args):
    from .framework.orchestrator import DoctorSession

    snapshot_id = _snapshot_id(args)
    stats, _, model = _load_price(args, visible_only=True)
    with _filtered_bounds(args, snapshot_id, _factorized_counter(args, snapshot_id)) as bound:
        support, golden = (encode_rows(read_records(args.data / f"{name}.jsonl"), stats, bound=bound)
                           for name in ("support", "golden"))
    profile = _workload_profile(support, args, snapshot_id)
    with tempfile.TemporaryDirectory(prefix="cardest-dossier-") as folder:
        session = DoctorSession(model, [row[2] for row in support.values()], [row[2] for row in golden.values()],
                                None, log_path=Path(folder) / "trace.jsonl", workload_profile=profile)
        print(json.dumps(session.dossier(), ensure_ascii=False, indent=2, allow_nan=False))


def _run(args):
    sets, adapter, judge = _development(args)
    def examples(name):
        return {key: row[2] for key, row in sets[name].items()}
    config = ExperimentConfig(adamw_epochs=args.adamw_epochs, seed=42, max_steps=args.max_steps)
    profile = _workload_profile(sets["support"], args, judge.local_snapshot_id)
    result = run_experiment(adapter, examples("support"), examples("golden"), judge, args.run_dir,
                            config=config, controller=args.controller, workload_profile=profile)
    print(json.dumps({"report": str(args.run_dir / "report.json"), "committed": result.committed,
                      "final_evaluated": False}), flush=True)


def _candidate(args, report, adapter):
    cid = args.candidate
    match = next((c for c in report["candidates"] if c["candidate_id"] == cid), None)
    if not re.fullmatch("[0-9a-f]{64}", cid) or match is None:
        raise ValueError("candidate not in this experiment")
    path = args.run_dir / "candidates" / cid / "patches.json"
    specs = json.loads(path.read_text())
    for spec in specs:
        adapter.apply_patch(spec)
    if freeze_id(adapter) != cid:
        raise ValueError("candidate snapshot fingerprint mismatch")
    return match, specs


def _validated_development(args):
    report = json.loads((args.run_dir / "report.json").read_text())
    sets, adapter, judge = _development(args)
    if freeze_id(adapter) != report["baseline_id"]:
        raise ValueError("baseline fingerprint mismatch")
    return report, sets, adapter, judge


def _stage(args):
    report, _, adapter, judge = _validated_development(args)
    match, specs = _candidate(args, report, adapter)
    if args.command == "audit-request":
        _publish_once(args.out, judge.audit_request(adapter, candidate_id=args.candidate))
        return
    gate = judge.evaluate(adapter, candidate_id=args.candidate, ledger=match["result"]["ledger"])
    if not gate["passed"]:
        raise ValueError("promotion denied: " + ", ".join(gate["reasons"]))
    _publish_once(args.run_dir / "release.json", {
        "baseline_id": report["baseline_id"], "candidate_id": args.candidate,
        "manifest": datasets.EXPERIMENT_MANIFEST_SHA, "patches": specs,
        "adamw_id": report["adamw_id"], "ledger": match["result"]["ledger"],
        "local_snapshot_id": judge.local_snapshot_id, "gate": gate,
    })


def _final(args):
    release_file = args.run_dir / "release.json"
    if not release_file.is_file():
        raise ValueError("no audited, frozen release; JOB-light remains sealed")
    release = json.loads(release_file.read_text())
    snapshot_id = _snapshot_id(args)
    if snapshot_id != release.get("local_snapshot_id"):
        raise ValueError("final evaluation must use the plan snapshot frozen at promotion")
    # Reject a consumed ticket before building any examples or touching held-out inputs.
    ticket = args.official.resolve().parent / "job_light_final_access.json"
    if ticket.exists():
        raise ValueError("JOB-light final access has already been reserved or consumed")
    report, _, adapter, judge = _validated_development(args)
    cid = release["candidate_id"]
    if release["manifest"] != datasets.EXPERIMENT_MANIFEST_SHA or release["baseline_id"] != report["baseline_id"]:
        raise ValueError("release input mismatch")
    for spec in release["patches"]:
        adapter.apply_patch(spec)
    if freeze_id(adapter) != cid:
        raise ValueError("release model fingerprint mismatch")
    gate = judge.evaluate(adapter, candidate_id=cid, ledger=release["ledger"])
    if not gate["passed"]:
        raise ValueError("final release gate is closed: " + ", ".join(gate["reasons"]))
    weights = args.official / "results/model_params.pth"
    def load(path):
        return PRICEAdapter(load_checkpoint(path), device=args.device, batch_size=args.batch_size)
    baseline, comparator = load(weights), load(args.run_dir / "adamw.pt")
    if not (freeze_id(comparator) == report["adamw_id"] == release["adamw_id"]):
        raise ValueError("AdamW comparator fingerprint mismatch")
    # One global ticket per deployment/data collection, independent of run directory.
    seal = json.loads((args.data / "final.seal.json").read_text())
    path = args.official / datasets.FINAL_SOURCE
    stats_dir = args.official / "datas/statistics/test/imdb"
    for name, sha in FINAL_STATS.items():
        datasets.check(stats_dir / name, sha)
    test_stats = DatabaseStats.from_official(stats_dir)
    _publish_once(ticket, {"release": cid, "state": "reserved", "manifest": release["manifest"]})
    datasets.check(path, datasets.FINAL_SHA)
    with _filtered_bounds(args, snapshot_id, _factorized_counter(args, snapshot_id)) as bound:
        subset = encode_rows((r for r in read_records(path) if re.fullmatch(seal["selection_regex"],str(r.query_id))),
                             test_stats, bound=bound)
    if set(subset) != {f"@{i}-0@" for i in range(70)}:
        raise ValueError("official top-level query IDs changed")
    rows = [record[2] for record in _judge_inputs(subset).values()]
    truths = [record[1] for record in subset.values()]
    metrics = {label:q_metrics(model.predict(rows, return_raw_log=False), truths)
               for label, model in (("PRICE",baseline),("AdamW",comparator),("Doctor",adapter))}
    _write_json(args.run_dir / "final.json", {"n":len(rows),"release":cid,"metrics":metrics})
    _write_json(ticket, {"release":cid, "state":"complete", "n":len(rows),"manifest":release["manifest"]})
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command",required=True)
    for cmd in ("verify","baseline","dossier","run","audit-request","promote","final"):
        sp = subs.add_parser(cmd)
        sp.add_argument("--data",type=Path,default=Path("doctor_runs/imdb/data"))
        if cmd=="verify":
            continue
        sp.add_argument("--official",type=Path,default=Path("artifacts/official"))
        sp.add_argument("--inputs",type=Path,default=Path("cardest_doctor_assets/input"))
        sp.add_argument("--device",choices=("cpu","cuda"),default="cpu")
        sp.add_argument("--threads",type=int,default=3)
        sp.add_argument("--batch-size",type=int,default=64)
        sp.add_argument("--audit-dir",type=Path,default=Path("doctor_runs/imdb/audit"))
        sp.add_argument("--local-snapshot-id", help="bind local plan truth to this raw-data SHA-256")
        sp.add_argument("--live-audit-manifest", type=Path, help="bind live audit and filtered counts to the local snapshot")
        sp.add_argument("--live-audit-cache", type=Path, help="private SQLite cache for exact counts")
        sp.add_argument("--factorized-cache", type=Path, help="verified exact JOB counter for live audit and filtered counts")
        sp.add_argument("--filtered-bounds", action="store_true", help="certify L3 bounds from filtered table counts")
        if cmd not in {"baseline", "dossier"}:
            sp.add_argument("--run-dir",type=Path,required=True)
        if cmd=="run":
            sp.add_argument("--controller",choices=("stdio","local"),default="stdio")
            sp.add_argument("--adamw-epochs",type=int,default=1)
            sp.add_argument("--max-steps", type=int, default=30)
        if cmd in {"audit-request","promote"}:
            sp.add_argument("--candidate",required=True)
        if cmd=="audit-request":
            sp.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.command != "verify" and not args.live_audit_manifest and (
            args.live_audit_cache or args.factorized_cache or args.filtered_bounds):
        p.error("audit caches and filtered bounds require --live-audit-manifest")
    if args.command=="verify":
        m=datasets.verify(args.data,datasets.EXPERIMENT_MANIFEST_SHA)
        print(json.dumps(m["subsets"],indent=2))
    elif args.command=="baseline":
        _, adapter, judge = _development(args)
        r=judge.evaluate(adapter,candidate_id=freeze_id(adapter))
        print(json.dumps({name:r[name]["baseline"] for name in ("golden","blind")},indent=2))
    elif args.command == "dossier":
        _dossier(args)
    elif args.command=="run":
        _run(args)
    elif args.command=="final":
        _final(args)
    else:
        _stage(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"cardest-doctor: {exc}")
