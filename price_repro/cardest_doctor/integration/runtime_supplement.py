"""Measure verified numeric preflight exceptions in a separate online journal.

From price_repro, with the original PG environment loaded:
python -m cardest_doctor.integration.runtime_supplement --runtime ../.runtime
"""
import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from . import runtime_benchmark as bench
from .runtime_cohort_report import read_journal
from .runtime_plan import RuntimePlan
from ..framework.pg_audit import digest


class SupplementalPlan(RuntimePlan):
    def prepare(self, sql, cards, expected_plan, *, reference_cards):
        return super().prepare(sql, cards, expected_plan, reference_cards=reference_cards, supplemental=True)


def deferred_cohort(folder):
    progress = json.loads((folder / "progress.json").read_bytes())
    if progress["state"] != "preflight_pending":
        raise ValueError("finish the primary run with verified preflight exceptions first")
    cohort, complete, protocol, settings, _, _ = read_journal(folder)
    if protocol["workload"] != "paired_runtime" or protocol["estimator_mode"] != "online":
        raise ValueError("a primary online timing journal is required")
    source = (folder / "observations.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source, uri=True)) as db:
        errors = {(split, ident): reason for split, ident, reason in db.execute(
            "SELECT split,query_id,reason FROM pairs WHERE state='failed' ORDER BY attempt")}
    selected = []
    for key, row in cohort.items():
        if len(complete.get(key, {})) == 1 + row["measured_pairs"]:
            continue
        split, ident = key
        reason = errors.get(key, "")
        prefix = f"VerifiedEstimateDrift: preflight failed for {split}/{ident}, arm="
        arm = next((arm for arm in bench.ARMS if reason.startswith(prefix + arm + ": ")), None)
        if arm is None:
            raise ValueError(f"no verified numeric deferral for {split}/{ident}")
        selected.append({**row, "primary_deferred_arm": arm})
    if not selected or len(selected) != progress["deferred_preflight_queries_this_run"]:
        raise ValueError("pending query count differs from the primary journal")
    return selected, protocol, settings


def measure(runtime, primary, output):
    selected, parent, settings = deferred_cohort(primary)
    ops = runtime / "pg13-ops"
    manifest = runtime / "imdb_csv/manifest.json"
    request_path, receipt_path, request, receipt, review = bench.load_inputs(ops / "receipts-v3", None)
    canonical = bench.make_cohort(receipt, parent["target"], parent["pairs"], parent["seed"])
    if (review["receipt_sha256"] != parent["receipt_sha256"] or digest(canonical) != parent["cohort_sha256"]
            or bench.file_hash(manifest) != receipt["snapshot_id"] or receipt["snapshot_id"] != parent["snapshot_id"]):
        raise ValueError("primary receipt, snapshot or cohort has changed")
    project = Path(__file__).resolve().parents[2]
    session = project / "doctor_runs/imdb/session_01"
    candidate = json.loads((session / "release.json").read_bytes())["candidate_id"]
    files = dict(checkpoint=project / "artifacts/official/results/model_params.pth",
                 patches=session / "candidates" / candidate / "patches.json",
                 pg_cache=ops / "runtime-estimation/pg_inputs.json")
    if any(bench.file_hash(path) != parent["estimator"][name + "_sha256"] for name, path in files.items()):
        raise ValueError("online estimator inputs differ from the primary protocol")
    os.environ["DOCTOR_PG_ENGINE_MANIFEST"] = str(ops / "replay-engine.json")
    timeout = parent["timeout_ms"]
    config = SimpleNamespace(db_host=os.environ["PGHOST"], db_port=int(os.environ["PGPORT"]),
                             db_user=os.environ["PGUSER"], db_user_pwd=os.environ.get("PGPASSWORD", ""),
                             db=os.environ["PGDATABASE"], timeout_ms=timeout)
    if config.db != receipt["database"]:
        raise ValueError("database name differs from the receipt")
    protocol = {**parent, "workload": "supplemental_verified_numeric_drift", "schema": 1,
                "primary_protocol_sha256": digest(parent), "cohort_sha256": digest(selected)}
    from .runtime_estimation import RuntimeEstimator
    estimator = RuntimeEstimator.from_files(
        request=request_path, receipt=receipt_path, data_dir=project / "doctor_runs/imdb/data",
        stats_dir=project / "cardest_doctor_assets/input/datas/statistics/finetune/imdb",
        threads=parent["estimator"]["threads"], device=parent["estimator"]["device"], **files)
    with SupplementalPlan(config, deployment=receipt["deployment"], snapshot_id=receipt["snapshot_id"],
                          snapshot_manifest=manifest) as engine:
        if engine.settings != settings:
            raise ValueError("live PostgreSQL settings differ from the primary run")
        journal = bench.Journal(output, protocol, selected)
        state = "failed"
        try:
            journal.bind_server(settings)
            for row in selected:
                split, ident = row["split"], row["id"]
                if all((split, ident, i) in journal.finished for i, _ in bench.scheduled_pairs(row)):
                    continue
                tokens = bench._prepare_arms(engine, estimator, request["rows"][split][ident]["sql"],
                                             receipt["rows"][split][ident], split, ident)
                if not tokens[row["primary_deferred_arm"]].comparison.get("over_limit"):
                    raise ValueError(f"primary numeric exception did not recur for {split}/{ident}")
            state = bench.run_schedule(journal, engine, estimator, request, receipt, bench.STAGES,
                                       timeout, lambda: (output / "STOP").exists())
            if state == "stage_complete":
                state = "complete"
        finally:
            journal.export()
            print(bench.encode(journal.progress(state)), flush=True)
            journal.db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    runtime = args.runtime.resolve()
    primary = runtime / "pg13-ops/runtime-online"
    output = primary.with_name("runtime-online-numeric-supplement")
    if output.is_symlink():
        raise ValueError("supplemental output must be a separate directory")
    with (primary / "run.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("primary benchmark is still active") from exc
        with bench.run_lock(output):
            measure(runtime, primary, output)


if __name__ == "__main__":
    main()
