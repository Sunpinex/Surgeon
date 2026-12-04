from math import isclose

from cardest_doctor.framework.pg_audit import digest
from cardest_doctor.integration.runtime_benchmark import Journal, scheduled_pairs
from cardest_doctor.integration.runtime_cohort_report import METRICS, markdown, metric_stats, report


def test_read_only_snapshot_keeps_repeats_censoring_and_unfinished_attempts_distinct(tmp_path):
    cohort = [
        dict(split=split, id=str(i), changed=i < 2, stage="changed" if i < 2 else "remaining",
             measured_pairs=3 if i in (0, 3) else 1, baseline_shape="a",
             candidate_shape="b" if i < 2 else "a", first_arm="candidate" if i % 2 else "baseline")
        for i, split in enumerate(("golden", "blind", "golden", "blind"))
    ]
    protocol = dict(cohort_sha256=digest(cohort), timeout_ms=100, estimator_mode="online",
                    pairs=dict(target=6, changed=3, remaining=1))
    journal = Journal(tmp_path, protocol, cohort)

    def record(i, pair, positions=2):
        row = cohort[i]
        attempt = journal.begin(row, pair)
        order = dict(scheduled_pairs(row))[pair]
        for pos, arm in enumerate(order[:positions], 1):
            # Q0's repeated ratios are 1, 10 and 0.1, giving a median of 1.
            # Q1 gives a ratio of 3 on its only measured pair.
            elapsed = 10 if arm == "baseline" else 30 if i == 1 else 10
            if i == 0 and arm == "candidate" and pair in (2, 3):
                elapsed = 100 if pair == 2 else 1
            if pair == 0:
                elapsed = 2 if arm == "baseline" else 1
            status = "timeout" if i == 2 and pair and arm == "baseline" else "ok"
            sample = dict(split=row["split"], id=row["id"], arm=arm, pair=pair, phase="measure" if pair else "warmup",
                          position=pos, expected_shape_sha256=row[arm + "_shape"], timeout_ms=100, status=status,
                          count_witness=dict(truth_checked=True), online_elapsed_endpoint="db_result")
            sample.update({k: elapsed for k in METRICS})
            sample["estimator"] = {k: elapsed for k in ("feature_ms", "model_ms", "card_vector_ms")}
            journal.record(attempt, pos, sample)
        return attempt

    for i in range(4):
        record(i, 0)
        record(i, 1)
    record(0, 2)
    record(0, 3)
    failed = record(3, 2, positions=1)
    journal.fail(failed, ValueError("private failure"))
    record(3, 2, positions=1)
    state = report(tmp_path)
    try:
        assert state["state"] == "partial"
        summary = state["groups"]["overall"]
        assert summary["queries"] == dict(planned=4, with_measured_pair=4, fully_measured=3,
                                           pending=1, partially_measured=1, no_measured_pair=0,
                                           fully_measured_with_timeout=1, fully_measured_all_ok=2)
        assert summary["measured_pairs"]["baseline_only_timeout"] == 1
        assert summary["measured_pairs"]["complete"] == 6
        assert summary["warmup_pairs"]["both_ok"] == 4
        assert isclose(summary["timings"]["execution_ms"]["median_paired_ratio"], 2)
        stats = summary["timings"]["execution_ms"]
        assert (stats["min_paired_delta_ms"], stats["max_paired_delta_ms"]) == (0, 20)
        assert (stats["min_paired_ratio"], stats["max_paired_ratio"]) == (1, 3)
        assert isclose(summary["warmup_timings"]["execution_ms"]["median_paired_ratio"], 0.5)
        assert state["attempts"]["running"]["arm_observations"] == 1
        assert state["attempts"]["failed"]["arm_observations"] == 1
        assert "private failure" not in str(state)
        rendered = markdown(state)
        assert "待完成查询" in rendered
        assert "| 计划改变 | 在线端到端 | 2 / 2 | 0.00 | 20.00 | +0.00% | +200.00% |" in rendered
        assert "| 计划相同 | PG 执行 | 0 / 0 | — | — | — | — |" in rendered
    finally:
        journal.db.close()


def test_zero_baseline_is_included_in_delta_range_only():
    def pair(baseline, candidate):
        return {"baseline": {"execution_ms": baseline}, "candidate": {"execution_ms": candidate}}

    stats = metric_stats([[pair(0, 50)], [pair(10, 5)]], "execution_ms")
    assert (stats["queries"], stats["queries_with_defined_ratio"]) == (2, 1)
    assert (stats["min_paired_delta_ms"], stats["max_paired_delta_ms"]) == (-5, 50)
    assert (stats["min_paired_ratio"], stats["max_paired_ratio"]) == (0.5, 0.5)
    all_zero = metric_stats([[pair(0, 50)]], "execution_ms")
    assert all_zero["min_paired_ratio"] is None and all_zero["max_paired_ratio"] is None
