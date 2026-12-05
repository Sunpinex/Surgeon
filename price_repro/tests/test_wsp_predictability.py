import json

import numpy as np
import pytest
import torch

from wsp_card.core.predictability import ProbeConfig, ProbeSample, assess_cohort, predict_oof


STRUCTURE = ("database", "join", "filters", "layout")
_DEFAULT = object()


def sample(uid, features, truth=2.0, price=6.0, sources=_DEFAULT, structure=STRUCTURE):
    if sources is _DEFAULT:
        sources = frozenset({uid})
    return ProbeSample(uid, structure, features, truth, price, sources)


def regression_rows(n=100):
    return [sample(f"q-{index:03}", [value, 7.0], 2 + 8 * value, 6 + 8 * value)
            for index, value in enumerate(np.linspace(0, 1, n))]


def scored_result(predictions, prices=None, truths=None):
    config = ProbeConfig()
    truths = [1.0] * len(predictions) if truths is None else truths
    prices = [11.0] * len(predictions) if prices is None else prices
    result = {"config_fingerprint": config.fingerprint, "rows_by_uid": {}}
    for index, (prediction, price, truth) in enumerate(zip(predictions, prices, truths, strict=True)):
        result["rows_by_uid"][str(index)] = {
            "status": "PREDICTED" if prediction is not None else "INSUFFICIENT_EVIDENCE",
            "reason": "SOURCE_ISOLATED_PREDICTION" if prediction is not None else "INSUFFICIENT_TRAINING_ROWS",
            "prediction": prediction, "price_log_card": price, "true_log_card": truth,
        }
    return result


@pytest.fixture(scope="module")
def predicted():
    return predict_oof(regression_rows())


def test_real_tree_predicts_from_other_sources_and_result_is_json_serializable(predicted):
    assert predicted["n"] == predicted["scored"] == 100
    assert predicted["unknown"] == 0
    assert len(predicted["layouts"]) == 1
    layout = next(iter(predicted["layouts"].values()))
    assert len(layout["folds"]) == 5 and layout["source_groups"] == 100
    assert all(fold["source_overlap_count"] == 0 for fold in layout["folds"])
    score = assess_cohort(predicted, list(predicted["rows_by_uid"]))
    assert score["status"] == "GO" and score["ratio"] > .5
    assert score["baseline_median_absolute_error"] == pytest.approx(4)
    json.dumps(predicted, allow_nan=False)
    json.dumps(score, allow_nan=False)


def test_transitive_source_overlap_stays_in_one_fold():
    rows = regression_rows()
    rows[:3] = [sample("q-000", [0, 7], sources={"a", "b"}),
                sample("q-001", [.01, 7], sources={"b", "c"}),
                sample("q-002", [.02, 7], sources={"c", "d"})]
    result = predict_oof(rows)
    first = [result["rows_by_uid"][f"q-{i:03}"] for i in range(3)]
    assert len({row["source_component"] for row in first}) == 1
    assert len({row["fold"] for row in first}) == 1
    by_uid = {row.uid: row for row in rows}
    for fold in next(iter(result["layouts"].values()))["folds"]:
        train_sources = set().union(*(by_uid[uid].sources for uid in fold["train_uids"]))
        test_sources = set().union(*(by_uid[uid].sources for uid in fold["test_uids"]))
        assert not train_sources & test_sources


def test_source_components_are_computed_within_each_layout():
    main = [sample(f"a-{i:03}", [i / 80], truth=2 + i / 10,
                   sources={f"parent-{i // 8}"}) for i in range(80)]
    joined = [sample(f"b-{i:03}", [i / 10],
                     sources={f"parent-{i}", f"parent-{i + 1}"},
                     structure=(*STRUCTURE[:3], "other-layout")) for i in range(9)]
    result = predict_oof(main + joined)
    assert all(result["rows_by_uid"][row.uid]["prediction"] is not None for row in main)
    assert all(result["rows_by_uid"][row.uid]["reason"] == "INSUFFICIENT_SOURCE_GROUPS" for row in joined)
    assert sorted(layout["source_groups"] for layout in result["layouts"].values()) == [1, 10]


def test_training_active_dimensions_do_not_use_held_out_variation():
    rows = [sample(f"q-{i:03}", [i / 50, float(i < 10)], truth=2 + i / 10,
                   sources={f"parent-{i // 10}"}) for i in range(50)]
    result = predict_oof(rows)
    held_out_fold = result["rows_by_uid"]["q-000"]["fold"]
    fold = next(item for item in next(iter(result["layouts"].values()))["folds"]
                if item["fold"] == held_out_fold)
    assert fold["active_indices"] == [0]
    assert fold["training_minimum"][1] == fold["training_maximum"][1] == 0
    assert fold["new_inactive_variation_rows"] == 10
    assert all(result["rows_by_uid"][f"q-{i:03}"]["new_inactive_variation"] for i in range(10))


def test_price_predictions_never_enter_the_probe_features(predicted):
    rows = [sample(row.uid, row.features, row.true_log_card, row.price_log_card + 100,
                   row.sources, row.structure) for row in regression_rows()]
    changed = predict_oof(rows)
    assert changed["input_fingerprint"] != predicted["input_fingerprint"]
    for uid in changed["rows_by_uid"]:
        assert changed["rows_by_uid"][uid]["prediction"] == predicted["rows_by_uid"][uid]["prediction"]


def test_prediction_order_is_deterministic(predicted):
    assert predict_oof(reversed(regression_rows())) == predicted


def test_fit_receives_only_training_labels_and_gradients_are_disabled(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingRegressor
    original = HistGradientBoostingRegressor.fit
    fits = []

    def checked_fit(model, matrix, truth, **kwargs):
        assert not torch.is_grad_enabled()
        fits.append((matrix.copy(), truth.copy()))
        return original(model, matrix, truth, **kwargs)

    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", checked_fit)
    rows = regression_rows()
    with torch.enable_grad():
        result = predict_oof(rows)
        assert torch.is_grad_enabled()
    by_uid = {row.uid: row for row in rows}
    folds = next(iter(result["layouts"].values()))["folds"]
    assert len(fits) == 5
    for (matrix, truth), fold in zip(fits, folds, strict=True):
        assert len(truth) == 80 and matrix.shape == (80, 1)
        np.testing.assert_array_equal(truth, [by_uid[uid].true_log_card for uid in fold["train_uids"]])


def test_missing_sources_are_excluded_from_training_and_kept_in_denominator():
    result = predict_oof([*regression_rows(), sample("unknown-source", [.5, 7], sources=None)])
    assert result["n"] == 101 and result["scored"] == 100 and result["unknown"] == 1
    assert result["rows_by_uid"]["unknown-source"]["reason"] == "MISSING_SOURCES"
    for fold in next(iter(result["layouts"].values()))["folds"]:
        assert "unknown-source" not in fold["train_uids"] + fold["test_uids"]
    assert assess_cohort(result, list(result["rows_by_uid"]))["status"] == "INSUFFICIENT_EVIDENCE"


def test_small_source_pool_is_unscored_rather_than_zero_recovery():
    result = predict_oof(regression_rows(4))
    assert result["unknown"] == 4 and result["scored"] == 0
    assert result["unknown_by_reason"] == {"INSUFFICIENT_SOURCE_GROUPS": 4}
    score = assess_cohort(result, list(result["rows_by_uid"]))
    assert score["ratio"] is None and score["unknown"] == score["n"] == 4


def test_inadequate_training_fold_cannot_be_dropped_from_cohort():
    sizes = [44, 4, 4, 4, 4]
    rows = []
    for group, size in enumerate(sizes):
        for index in range(size):
            rows.append(sample(f"g-{group}-{index:02}", [len(rows) / 60],
                               sources={f"parent-{group}"}))
    result = predict_oof(rows)
    assert result["n"] == 60 and result["scored"] == 16 and result["unknown"] == 44
    assert result["unknown_by_reason"] == {"INSUFFICIENT_TRAINING_ROWS": 44}
    score = assess_cohort(result, list(result["rows_by_uid"]))
    assert score["n"] == 60 and score["ratio"] is None
    assert score["descriptive_scored_subset"]["n"] == 16


def test_fit_failure_keeps_fold_targets_unscored(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingRegressor

    def failing_fit(*args, **kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", failing_fit)
    result = predict_oof(regression_rows())
    assert result["unknown_by_reason"] == {"MODEL_FIT_FAILED": 100}
    assert all(fold["error_type"] == "RuntimeError"
               for fold in next(iter(result["layouts"].values()))["folds"])


@pytest.mark.parametrize("prediction,status", [(6.0, "GO"), (6.00001, "INSUFFICIENT_EVIDENCE"),
                                               (10.0, "REJECT"), (9.99999, "INSUFFICIENT_EVIDENCE")])
def test_registered_recovery_threshold_boundaries(prediction, status):
    score = assess_cohort(scored_result([prediction]), ["0"])
    assert score["status"] == status
    assert score["ratio"] == pytest.approx(1 - abs(prediction - 1) / 10)


@pytest.mark.parametrize("baseline", [0, 1e-8])
def test_zero_baseline_denominator_is_null_without_epsilon_substitution(baseline):
    score = assess_cohort(scored_result([1.0], [baseline], [0]), ["0"])
    assert score["ratio"] is None and score["reason"] == "BASELINE_ERROR_INSUFFICIENT"


def test_already_accurate_baseline_keeps_numeric_ratio_without_blindspot_decision():
    score = assess_cohort(scored_result([.1], [.3], [0]), ["0"])
    assert score["ratio"] == pytest.approx(2 / 3)
    assert score["reason"] == "BASELINE_ALREADY_ACCURATE"
    assert score["status"] == "INSUFFICIENT_EVIDENCE"


def test_incomplete_cohort_exposes_subset_but_keeps_full_baseline_denominator():
    score = assess_cohort(scored_result([1.0, None], [3.0, 11.0]), ["0", "1"])
    assert score["n"] == 2 and score["scored"] == score["unknown"] == 1
    assert score["ratio"] is None and score["baseline_median_absolute_error"] == 6
    assert score["descriptive_scored_subset"]["baseline_median_absolute_error"] == 2
    assert score["descriptive_scored_subset"]["ratio"] == 1
    assert score["unknown_by_reason"] == {"INSUFFICIENT_TRAINING_ROWS": 1}


def test_missing_target_prediction_is_counted_and_duplicate_target_is_rejected():
    result = scored_result([1.0])
    score = assess_cohort(result, ["0", "absent"])
    assert score["n"] == 2 and score["unknown_by_reason"] == {"MISSING_PREDICTION_ROW": 1}
    with pytest.raises(ValueError, match="duplicate target"):
        assess_cohort(result, ["0", "0"])
    assert assess_cohort(result, [])["reason"] == "EMPTY_COHORT"


def test_empty_prediction_population_and_constant_training_features_are_explicit():
    empty = predict_oof([])
    assert empty["n"] == empty["scored"] == empty["unknown"] == 0
    result = predict_oof([sample(f"q-{i}", [7, 7]) for i in range(50)])
    assert result["unknown_by_reason"] == {"NO_ACTIVE_FEATURES": 50}


def test_input_immutability_identity_width_and_config_validation():
    values = np.array([1.0, 2.0])
    row = sample("one", values)
    values[:] = 0
    assert row.features.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        row.features.setflags(write=True)
    with pytest.raises(ValueError, match="duplicate query"):
        predict_oof([row, row])
    with pytest.raises(ValueError, match="equal feature widths"):
        predict_oof([row, sample("two", [1.0])])
    for kwargs in ({"n_splits": 4}, {"min_train_samples": 0}, {"seed": True},
                   {"go_threshold": .1}, {"min_range": float("nan")}):
        with pytest.raises(ValueError):
            ProbeConfig(**kwargs)
    with pytest.raises(ValueError, match="configuration"):
        assess_cohort(scored_result([1.0]), ["0"], ProbeConfig(seed=7))
