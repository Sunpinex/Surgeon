import json
import time
from contextlib import nullcontext

import pytest

from cardest_doctor.integration.runtime_benchmark import Journal, make_cohort, run_lock, run_schedule, scheduled_pairs
from cardest_doctor.integration.runtime_plan import VerifiedEstimateDrift


def inputs():
    rows = {}
    for split, ids in (("golden", ["ft-12460", "g2"]), ("blind", ["b1", "b2", "b3"])):
        rows[split] = {}
        for identifier in ids:
            events = {arm: {"selected": {"Plan": {"Node Type": (
                "Seq Scan" if arm == "baseline" or identifier in ("b2", "b3") else "Index Scan")}}}
                      for arm in ("baseline", "candidate")}
            rows[split][identifier] = {
                "plans": events, "cards": {"baseline": {"root": 4}, "candidate": {"root": 6},
                                           "truth": {"root": 8}, "root_key": "root"}}
    request = {"rows": {s: {k: {"sql": k} for k in r} for s, r in rows.items()}}
    receipt = {"rows": rows}
    cohort = make_cohort(receipt, "ft-12460", {"target": 6, "changed": 3, "remaining": 1}, 201)
    return request, receipt, cohort


class Engine:
    def __init__(self):
        self.preflights = []
        self.observed = []

    def prepare(self, sql, cards, expected, **options):
        self.preflights.append((sql, cards["root"]))
        return tuple(cards.items())

    def run(self, sql, cards, expected, *, timeout_ms, true_cardinality, prepared):
        assert true_cardinality == 8 and prepared == tuple(cards.items())
        self.observed.append((sql, cards["root"]))
        status = "timeout" if cards["root"] > 5 else "ok"
        return dict(status=status, result_received_perf_ns=time.perf_counter_ns(),
                    execution_ms=None if status == "timeout" else 5.0, timeout_ms=timeout_ms)


class Estimator:
    def estimate(self, split, identifier, arm):
        return {"root": 6.000001 if arm == "candidate" else 4.000001}, {"model_ms": .01}


def read_rows(tmp_path):
    return [json.loads(s) for s in (tmp_path / "observations.jsonl").read_text().splitlines()]


def test_schedule_covers_unique_stages_and_reverses_order():
    _, _, cohort = inputs()
    assert [r["stage"] for r in cohort] == ["target", "changed", "changed", "remaining", "remaining"]
    counts = {"target": 6, "changed": 3, "remaining": 1}
    for row in cohort:
        pairs = list(scheduled_pairs(row))
        assert len(pairs) == counts[row["stage"]] + 1
        assert all(order == tuple(reversed(pairs[i-1][1])) for i, (pair, order) in enumerate(pairs) if i)
    assert cohort[1]["first_arm"] != cohort[2]["first_arm"]


def test_partial_resume_keeps_timeouts_and_does_not_repeat_complete_pairs(tmp_path):
    request, receipt, cohort = inputs()
    j = Journal(tmp_path, {"timeout_ms": 7}, cohort)
    engine = Engine()
    assert run_schedule(j, engine, Estimator(), request, receipt, ["target"], 7,
                        lambda: len(j.finished) >= 2) == "paused"
    # Simulate a process dying after the first arm of the next pair was durably recorded.
    attempt = j.begin(cohort[0], 2)
    j.record(attempt, 1, dict(split="golden", id="ft-12460", phase="measure", pair=2, arm="baseline", status="ok"))
    j.db.close()
    j = Journal(tmp_path, {"timeout_ms": 7}, cohort)
    assert run_schedule(j, engine, Estimator(), request, receipt, ["target"], 7, lambda: False) == "stage_complete"
    j.export()
    records = read_rows(tmp_path)
    assert len([r for r in records if r["pair_status"] == "interrupted"]) == 1
    included = [r for r in records if r["pair_status"] == "complete"]
    assert len(included) == 14 and all(r["online_elapsed_ms"] >= 0 for r in included)
    assert all(r["online_elapsed_endpoint"] == "db_result" for r in included)
    assert sum(r["status"] == "timeout" for r in included) == 7
    assert len(engine.preflights) == 4 and len(engine.observed) == 14
    assert all(cards in (4.000001, 6.000001) for _, cards in engine.observed)
    assert j.progress("stage_complete")["stages"]["remaining"]["measured_pairs"] == {"complete": 0, "planned": 2}
    j.db.close()
    with pytest.raises(ValueError, match="different receipt"):
        Journal(tmp_path, {"timeout_ms": 8}, cohort)


def test_preflight_failure_names_query_and_arm_without_finishing_pair(tmp_path):
    request, receipt, cohort = inputs()
    class InvalidSecondArm(Engine):
        def prepare(self, sql, cards, expected, **options):
            if cards["root"] > 5:
                raise ValueError("cost delta")
            return super().prepare(sql, cards, expected, **options)
    j = Journal(tmp_path, {}, cohort)
    with pytest.raises(ValueError, match="golden/ft-12460, arm=candidate: cost delta"):
        run_schedule(j, InvalidSecondArm(), Estimator(), request, receipt, ["target"], 7, lambda: False,
                     defer_preflight_failures=True)
    state, reason = j.db.execute("SELECT state, reason FROM pairs").fetchone()
    assert state == "failed" and "arm=candidate" in reason
    assert not j.finished and j.db.execute("SELECT count(*) FROM observations").fetchone()[0] == 0
    j.db.close()


def test_verified_numeric_failure_is_opt_in_and_retried_after_resume(tmp_path):
    request, receipt, cohort = inputs()
    class DriftingArm(Engine):
        def prepare(self, sql, cards, expected, **options):
            if sql == "ft-12460" and cards["root"] > 5:
                raise VerifiedEstimateDrift("reference replay matched")
            return super().prepare(sql, cards, expected, **options)
    stages = ["target", "changed", "remaining"]
    engine = DriftingArm()
    j = Journal(tmp_path, {}, cohort)
    with pytest.raises(VerifiedEstimateDrift, match="arm=candidate"):
        run_schedule(j, engine, Estimator(), request, receipt, stages, 7, lambda: False)
    assert not j.finished
    assert run_schedule(j, engine, Estimator(), request, receipt, stages, 7, lambda: False,
                        defer_preflight_failures=True) == "preflight_pending"
    assert {row[1] for row in j.finished} == {"g2", "b1", "b2", "b3"}
    assert j.progress("preflight_pending")["deferred_preflight_queries_this_run"] == 1
    j.export()
    assert all(row["id"] != "ft-12460" for row in read_rows(tmp_path))
    attempts = j.db.execute("SELECT pair, state, reason FROM pairs WHERE query_id='ft-12460'").fetchall()
    assert len(attempts) == 2 and all(pair == 0 and state == "failed" and "arm=candidate" in reason
                                      for pair, state, reason in attempts)
    j.db.close()
    j = Journal(tmp_path, {}, cohort)
    retry = Engine()
    assert run_schedule(j, retry, Estimator(), request, receipt, stages, 7, lambda: False,
                        defer_preflight_failures=True) == "stage_complete"
    assert [sql for sql, _ in retry.observed] == ["ft-12460"] * 14
    assert j.deferred_queries == 0 and len(j.finished) == sum(1 + r["measured_pairs"] for r in cohort)
    j.db.close()


def test_cli_returns_three_for_pending_queries_and_zero_after_retry(tmp_path, monkeypatch):
    from cardest_doctor.integration import runtime_benchmark, runtime_estimation, runtime_plan
    request, receipt, _ = inputs()
    frozen_file = tmp_path / "frozen"
    frozen_file.write_text("frozen fixture")
    monkeypatch.setattr(runtime_benchmark.os, "umask", lambda _: 0o077)
    receipt.update(snapshot_id=runtime_benchmark.file_hash(frozen_file), deployment={})
    monkeypatch.setattr(runtime_benchmark, "load_inputs", lambda *_: (
        frozen_file, frozen_file, request, receipt, {"receipt_sha256": "pinned"}))
    monkeypatch.setattr(runtime_estimation.RuntimeEstimator, "from_files", lambda **_: Estimator())
    engine = Engine()
    engine.settings = {"work_mem": "16MB"}
    normal_prepare = engine.prepare
    def drift(sql, *args, **kwargs):
        if sql == "ft-12460":
            raise VerifiedEstimateDrift("reference replay matched")
        return normal_prepare(sql, *args, **kwargs)
    monkeypatch.setattr(engine, "prepare", drift)
    monkeypatch.setattr(runtime_plan, "RuntimePlan", lambda *args, **kwargs: nullcontext(engine))
    results = tmp_path / "run"
    public = tmp_path / "public.json"
    argv = ["--audit-dir", str(tmp_path), "--output-dir", str(results), "--snapshot-manifest", str(frozen_file),
            "--public-progress", str(public), "--estimator-mode", "online", "--defer-preflight-failures"]
    for option in ("--stats-dir", "--data-dir", "--patches", "--checkpoint", "--pg-cache"):
        argv.extend([option, str(frozen_file)])
    assert runtime_benchmark.main(argv) == 3
    assert json.loads(public.read_text())["state"] == "preflight_pending"
    assert "ft-12460" not in public.read_text()
    monkeypatch.setattr(engine, "prepare", normal_prepare)
    assert runtime_benchmark.main(argv) == 0
    assert json.loads(public.read_text())["state"] == "complete"
    fixture_hash = runtime_benchmark.file_hash(frozen_file)
    assert json.loads((results / "protocol.json").read_text())["estimator"] == {
        "threads": 2, "device": "cpu", "checkpoint_sha256": fixture_hash,
        "patches_sha256": fixture_hash, "pg_cache_sha256": fixture_hash,
    }


def test_cli_mscn_binds_native_feature_projection_without_price_inputs(tmp_path, monkeypatch):
    from cardest_doctor.integration import runtime_benchmark, runtime_estimation, runtime_plan
    request, receipt, _ = inputs()
    output = tmp_path / "run"
    frozen_file = tmp_path / "frozen"
    frozen_file.write_text("frozen fixture")
    projection = tmp_path / "projection"
    projection.mkdir()
    manifest = projection / "manifest.json"
    manifest.write_text("projection fixture")
    monkeypatch.setattr(runtime_benchmark.os, "umask", lambda _: 0o077)
    receipt.update(snapshot_id=runtime_benchmark.file_hash(frozen_file), deployment={})
    monkeypatch.setattr(runtime_benchmark, "load_inputs", lambda *_: (
        frozen_file, frozen_file, request, receipt, {"receipt_sha256": "pinned"}))
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return Estimator()

    monkeypatch.setattr(runtime_estimation.RuntimeEstimator, "from_mscn_files", load)
    engine = Engine()
    engine.settings = {"work_mem": "16MB"}
    monkeypatch.setattr(runtime_plan, "RuntimePlan", lambda *args, **kwargs: nullcontext(engine))
    argv = ["--audit-dir", str(tmp_path), "--output-dir", str(output), "--snapshot-manifest", str(frozen_file),
            "--estimator-mode", "online", "--model", "mscn", "--factorized-cache", str(projection)]
    for option in ("--data-dir", "--patches", "--checkpoint"):
        argv.extend([option, str(frozen_file)])

    assert runtime_benchmark.main(argv) == 0
    assert calls == [{"request": frozen_file, "receipt": frozen_file, "data_dir": frozen_file,
                      "patches": frozen_file, "checkpoint": frozen_file, "factorized_cache": projection,
                      "threads": 2, "device": "cpu"}]
    assert json.loads((output / "protocol.json").read_text())["estimator"] == {
        "model": "mscn", "threads": 2, "device": "cpu", "checkpoint_sha256": receipt["snapshot_id"],
        "patches_sha256": receipt["snapshot_id"], "factorized_manifest_sha256": runtime_benchmark.file_hash(manifest),
    }
    manifest.write_text("different projection")
    with pytest.raises(ValueError, match="different receipt"):
        runtime_benchmark.main(argv)

    with pytest.raises(SystemExit):
        runtime_benchmark.main([*argv, "--pg-cache", str(frozen_file)])
    with pytest.raises(SystemExit):
        runtime_benchmark.main([*argv, "--model", "price"])


def test_exclusive_writer_and_server_settings_resume(tmp_path):
    _, _, cohort = inputs()
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="another benchmark"):
            with run_lock(tmp_path):
                pass
        j = Journal(tmp_path, {}, cohort)
        j.bind_server({"work_mem": "16MB"})
        with pytest.raises(ValueError, match="settings changed"):
            j.bind_server({"work_mem": "32MB"})
        j.db.close()
