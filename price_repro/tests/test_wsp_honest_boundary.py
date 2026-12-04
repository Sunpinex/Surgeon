import json

import numpy as np
import pytest
import torch

from wsp_card.core.honest_boundary import CleanPair, diagnose_cluster, diagnose_clusters
from wsp_card.core.subquery_data import SubQueryRecord


def _row(uid, truth=5.0, *, joins=4, group="shared", feature=0.1):
    return SubQueryRecord(
        uid, uid, "0", group, "filter", joins, 1, truth, np.array([feature]), None,
    )


def test_collision_uses_structurally_compatible_controls_outside_cluster():
    bad, outside = _row("bad", 5.0), _row("outside", 8.0, feature=0.12)
    predictions = {"bad": 9.0, "outside": 8.0}
    boundary, = diagnose_clusters([outside, bad], predictions)
    assert boundary.cluster_id == "over_est_join4plus"
    assert boundary.reason_code == "INPUT_FEATURE_BLINDSPOT"
    assert boundary.collision_uids == ("bad",)
    assert boundary.evidence["collision_index_III"] == 1.0
    assert boundary.evidence["top_conflicting_subgraphs"] == ["shared (cols: filter)"]
    assert '"bad"' not in json.dumps(boundary.as_report())
    assert '"outside"' not in json.dumps(boundary.as_report())

    manual = diagnose_cluster("negative", ["outside"], [bad, outside], predictions)
    assert manual.reason_code == "INPUT_FEATURE_BLINDSPOT"
    different_layout = diagnose_cluster(
        "negative", ["outside"], [bad, outside], predictions,
        alignment_layout_by_uid={"bad": "one", "outside": "two"},
    )
    assert different_layout.reason_code == "CLUSTER_NOT_HIGH_ERROR"
    assert different_layout.evidence["collision_index_III"] == 0.0


def test_collision_rate_boundary_distinguishes_strict_inequalities():
    errors = [_row(f"b{i}", 5.0, group=f"g{i}", feature=0.0) for i in range(4)]
    pair = _row("pair", 8.0, group="g0", feature=0.02)
    distance_equal = _row("distance_equal", 8.0, group="g1", feature=0.03)
    truth_equal = _row("truth_equal", 7.0, group="g2", feature=0.0)
    rest = [pair, distance_equal, truth_equal]
    preds = {row.uid: row.true_log_card for row in rest}
    preds.update({row.uid: row.true_log_card + 3.0 for row in errors})
    boundary, = diagnose_clusters([*errors, *rest], preds)
    assert boundary.reason_code == "NO_CLEAN_CONTROLS"
    assert boundary.evidence["collision_index_III"] == 0.25
    assert boundary.collision_uids == ("b0",)


def test_clusters_are_split_by_strict_error_and_join_depth():
    rows = [
        _row("a", joins=3), _row("b", joins=4), _row("c", joins=3),
        _row("d", joins=4), _row("exact", joins=4),
    ]
    pred = {"a": 2.0, "b": 1.0, "c": 8.0, "d": 9.0, "exact": 7.0}
    boundaries = diagnose_clusters(rows, pred)
    assert {item.cluster_id for item in boundaries} == {
        "under_est_join3orless", "under_est_join4plus", "over_est_join3orless", "over_est_join4plus",
    }
    assert all(item.evidence["cluster_size"] == 1 for item in boundaries)
    assert all(item.reason_code == "NO_CLEAN_CONTROLS" for item in boundaries)


def test_go_requires_concentration_and_causal_recovery(monkeypatch):
    a, b = _row("a", 5.0), _row("b", 5.0)
    first = _row("first", 5.0)
    second = _row("second", 5.25)
    third = _row("third", 4.75)
    threshold = _row("threshold", 5.5)
    rows = [third, a, threshold, b, second, first]
    pred = {"a": 9.0, "b": 9.0, "first": 5.0, "second": 5.0, "third": 4.75, "threshold": 5.5}
    # The two selected controls are first and second, by truth distance then UID.
    original_svd = np.linalg.svd

    def svd(matrix, **kwargs):
        assert not torch.is_grad_enabled()
        return original_svd(matrix, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", svd)
    tensor = torch.ones(12, requires_grad=True)
    activations = {"wide": {"a": tensor, "b": 2 * tensor, "first": tensor * 0, "second": tensor * 0}}
    expected_pairs = (
        CleanPair("a", "first"), CleanPair("a", "second"),
        CleanPair("b", "first"), CleanPair("b", "second"),
    )
    called = []

    def restore(layer, pairs):
        assert not torch.is_grad_enabled()
        assert pairs == expected_pairs
        called.append(layer)
        return {"s": [9.0, 9.0, 9.0, 9.0], "s'": [5.0, 9.0, 5.0, 9.0], "s''": [8.0] * 4}[layer]

    result = diagnose_cluster(
        "positive", ["b", "a"], rows, pred, activations, bottlenecks=("s", "s'", "s''"),
        restore_predictions=restore,
    )
    assert called == ["s", "s'", "s''"]
    assert result.decision == "GO"
    assert result.reason_code == "CAUSAL_DIRECTION_CONFIRMED"
    assert result.evidence["max_layer_E5"] == pytest.approx(1.0)
    assert result.evidence["restore_by_bottleneck"] == {"s": 0.0, "s'": 0.5, "s''": 0.25}
    assert result.directions_by_layer["wide"].shape == (12, 1)
    assert "directions_by_layer" not in json.dumps(result.as_report())

    diffuse = diagnose_cluster(
        "positive", ["a", "b"], rows, pred, activations, bottlenecks=("s''",), restore_predictions=restore,
    )
    assert diffuse.reason_code == "DIFFUSE_CAUSAL_EFFECT"
    assert diffuse.evidence["max_restore"] == 0.25


@pytest.mark.parametrize(("width", "reason"), [(48, "DISTRIBUTED_UNDERFITTING"), (20, "NO_CONCENTRATED_DIRECTION")])
def test_diffuse_or_ambiguous_activation_energy_rejects_before_causal_probe(width, reason):
    rows = [_row(f"bad{i}") for i in range(width)]
    preds = {row.uid: 8.0 for row in rows}
    rows.extend([_row("clean1"), _row("clean2")])
    preds.update(clean1=5.0, clean2=5.0)
    axes = np.eye(width)
    captures = {f"bad{i}": axes[i] for i in range(width)}
    captures.update(clean1=np.zeros(width), clean2=np.zeros(width))
    result, = diagnose_clusters(
        rows, preds, {"wide": captures}, bottlenecks=("s",),
        restore_predictions=lambda *_: pytest.fail("low energy must not run a causal probe"),
    )
    assert result.reason_code == reason
    assert result.evidence["layer_energies"]["wide"]["E5"] == pytest.approx(5 / width)
    assert result.evidence["layer_energies"]["wide"]["E10"] == pytest.approx(10 / width)


def test_fails_closed_with_incomplete_pairing_or_evidence():
    rows = [_row("bad1", 5.0), _row("bad2", 7.0), _row("clean1", 5.0), _row("clean2", 5.0)]
    pred = {"bad1": 9.0, "bad2": 11.0, "clean1": 5.0, "clean2": 5.0}
    both, = diagnose_clusters(rows, pred)
    assert both.reason_code == "NO_CLEAN_CONTROLS"
    assert both.evidence["matched_bad_count"] == 1
    assert both.evidence["unmatched_bad_count"] == 1
    missing = diagnose_cluster("one", ["bad1"], rows, pred, {"wide": {"bad1": np.zeros(12)}})
    assert missing.reason_code == "NO_LAYER_ACTIVATIONS"
    captures = {"bad1": np.zeros(12), "clean1": np.zeros(12), "clean2": np.zeros(12)}
    zero = diagnose_cluster("one", ["bad1"], rows, pred, {"wide": captures})
    assert zero.reason_code == "NO_NONZERO_ACTIVATION_DIRECTION"
    captures["bad1"] = np.ones(12)
    causal_missing = diagnose_cluster("one", ["bad1"], rows, pred, {"wide": captures})
    assert causal_missing.reason_code == "NO_RESTORATION_EVIDENCE"


def test_rejects_missing_baseline_malformed_activations_and_invalid_members():
    bad, one, two = _row("bad"), _row("one"), _row("two")
    rows = [bad, one, two]
    pred = {"bad": 8.0, "one": 5.0, "two": 5.0}
    with pytest.raises(ValueError, match="missing baseline"):
        diagnose_clusters(rows, {"bad": 8.0})
    with pytest.raises(ValueError, match="finite, aligned"):
        diagnose_clusters(rows, pred, {"wide": {uid: np.array([np.nan]) for uid in pred}})
    with pytest.raises(ValueError, match="distinct support"):
        diagnose_cluster("dup", ["bad", "bad"], rows, pred)


def test_min_control_coverage_and_shared_shift_restoration():
    bads = [_row(f"bad{i}", 5.0) for i in range(4)] + [_row("outlier", 12.0, feature=0.9)]
    cleans = [_row("clean1", 5.0), _row("clean2", 5.1)]
    rows = [*bads, *cleans]
    pred = {row.uid: row.true_log_card + 4.0 for row in bads}
    pred.update(clean1=5.0, clean2=5.1)
    vec = np.ones(12)
    activations = {"wide": {row.uid: (2.0 * vec if row.uid.startswith("bad") else 0.0 * vec) for row in rows}}

    strict = diagnose_cluster(
        "partial", [r.uid for r in bads], rows, pred, activations,
        bottlenecks=("s''",), restore_predictions=lambda _l, ps: [5.0] * len(ps),
    )
    assert strict.reason_code == "NO_CLEAN_CONTROLS"
    assert strict.evidence["matched_coverage"] == pytest.approx(0.8)

    # 80% coverage allows evaluation; bottleneck restoration fails (<0.30), but shared-shift succeeds (>=0.30).
    upgraded = diagnose_cluster(
        "partial", [r.uid for r in bads], rows, pred, activations,
        bottlenecks=("s''",),
        restore_predictions=lambda _l, ps: [8.5] * len(ps),
        min_control_coverage=0.80,
        shared_shift_layers=("final_linear2",),
        restore_shared_shift=lambda _l, ps: [6.0] * len(ps),
    )
    assert upgraded.decision == "GO"
    assert upgraded.reason_code == "CAUSAL_DIRECTION_CONFIRMED"
    assert upgraded.evidence["matched_bad_count"] == 4
    assert upgraded.evidence["unmatched_bad_count"] == 1
    assert upgraded.evidence["matched_coverage"] == pytest.approx(0.8)
    assert upgraded.evidence["restore_by_bottleneck"]["s''"] == pytest.approx(0.125)
    assert upgraded.evidence["shared_shift_restore_by_layer"]["final_linear2"] == pytest.approx(0.75)
    assert upgraded.evidence["causal_pathway"] == "shared_shift_head"
    assert upgraded.evidence["max_restore"] == pytest.approx(0.75)

    # When both bottleneck and shared-shift restoration fail (e.g. mixed-sign non-coherent cluster), reject.
    diffuse = diagnose_cluster(
        "mixed", [r.uid for r in bads], rows, pred, activations,
        bottlenecks=("s''",),
        restore_predictions=lambda _l, ps: [8.5] * len(ps),
        min_control_coverage=0.80,
        shared_shift_layers=("final_linear2",),
        restore_shared_shift=lambda _l, ps: [8.8] * len(ps),
    )
    assert diffuse.decision == "REJECT"
    assert diffuse.reason_code == "DIFFUSE_CAUSAL_EFFECT"
    assert diffuse.evidence["causal_pathway"] == "diffuse"

    # Coverage below threshold still fails closed.
    low_cov = diagnose_cluster(
        "partial", [r.uid for r in bads], rows, pred, activations,
        min_control_coverage=0.90,
    )
    assert low_cov.reason_code == "NO_CLEAN_CONTROLS"

    for invalid in (0.0, -0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="min_control_coverage"):
            diagnose_clusters(rows, pred, min_control_coverage=invalid)


def test_directional_coherence_rejects_collapsed_opposite_sign_differences():
    # Two bad queries have opposite activation differences on the SAME 1D axis:
    # raw E5 is 1.0 (collapsed subspace), yet directional coherence is 0.0!
    rows = [_row("b_pos", 5.0), _row("b_neg", 5.0), _row("c1", 5.0), _row("c2", 5.0)]
    pred = {"b_pos": 9.0, "b_neg": 1.0, "c1": 5.0, "c2": 5.0}
    axis = np.zeros(16)
    axis[0] = 1.0
    captures = {"wide": {"b_pos": axis, "b_neg": -axis, "c1": np.zeros(16), "c2": np.zeros(16)}}

    # Without directional coherence floor, raw E5=1.0 would pass Gate 2
    legacy = diagnose_cluster(
        "opposite", ["b_pos", "b_neg"], rows, pred, captures,
        shared_shift_layers=("s''",), restore_shared_shift=lambda _l, ps: [5.0] * len(ps),
    )
    assert legacy.evidence["max_layer_E5"] == pytest.approx(1.0)
    assert legacy.evidence["max_layer_directional_coherence"] == pytest.approx(0.0)
    assert legacy.decision == "GO"

    # With min_directional_coherence=0.15, Gate 2 rejects before causal probe
    guarded = diagnose_cluster(
        "opposite", ["b_pos", "b_neg"], rows, pred, captures,
        min_directional_coherence=0.15,
        shared_shift_layers=("s''",),
        restore_shared_shift=lambda *_: pytest.fail("incoherent cluster must be rejected at Gate 2"),
    )
    assert guarded.decision == "REJECT"
    assert guarded.reason_code == "NO_CONCENTRATED_DIRECTION"

    # Coherent same-sign shift yields directional_coherence=1.0 and passes Gate 2
    captures_same = {"wide": {"b_pos": axis, "b_neg": axis, "c1": np.zeros(16), "c2": np.zeros(16)}}
    coherent = diagnose_cluster(
        "coherent", ["b_pos", "b_neg"], rows, pred, captures_same,
        min_directional_coherence=0.15,
        shared_shift_layers=("s''",), restore_shared_shift=lambda _l, ps: [5.0] * len(ps),
    )
    assert coherent.decision == "GO"
    assert coherent.evidence["max_layer_directional_coherence"] == pytest.approx(1.0)
    assert coherent.evidence["causal_pathway"] == "shared_shift"

    for invalid in (-0.01, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="min_directional_coherence"):
            diagnose_clusters(rows, pred, min_directional_coherence=invalid)


    with pytest.raises(ValueError, match="support population"):
        diagnose_cluster("unknown", ["not-in-support"], rows, pred)
