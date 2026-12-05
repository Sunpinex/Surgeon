import numpy as np
import pytest
import math

from wsp_card.core.collision import CollisionSample, FrozenCollisionScale, assess_full_radius, fit_collision_scale


STRUCTURE = ("database", "join", "filters", "layout")


def sample(uid, value=0.0, truth=2.0, sources=None, structure=STRUCTURE):
    features = [value] if np.isscalar(value) else value
    return CollisionSample(uid, structure, features, truth,
                           frozenset({uid}) if sources is None else sources)


def test_full_radius_keeps_two_conflicts_when_nearer_agreements_are_added():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target")
    conflicts = [sample("a", .02, 5.0), sample("b", .025, 5.0)]
    initial = assess_full_radius(target, conflicts, scale, radius=.03)
    closer = [sample(f"near-{i}", i * .0001) for i in range(100)]
    combined = assess_full_radius(target, closer + conflicts, scale, radius=.03)
    reversed_order = assess_full_radius(target, reversed(closer + conflicts), scale, radius=.03)
    assert initial.collision and combined.collision
    assert initial.independent_witnesses == combined.independent_witnesses == ("a", "b")
    assert combined == reversed_order
    assert len(combined.neighbors) == 102


def test_witness_sources_must_be_disjoint_and_search_checks_every_pair():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target", sources={"root"})
    overlapping = [sample("a", .001, 5, {"u", "v"}),
                   sample("b", .002, 5, {"u"}), sample("c", .003, 5, {"v"})]
    result = assess_full_radius(target, overlapping, scale, radius=.03)
    assert result.independent_witnesses == ("b", "c")
    same_source = assess_full_radius(target, overlapping[:2], scale, radius=.03)
    assert same_source.collision is False
    with_target = assess_full_radius(target, [*overlapping[:2], sample("d", .001, 5, {"root"})],
                                    scale, radius=.03)
    assert with_target.collision is False and with_target.excluded_same_source == 1


def test_radius_and_truth_boundaries_are_strict():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target")
    result = assess_full_radius(target, [sample("a", .01, 5), sample("distance", .03, 5),
                                       sample("truth", .02, 4)], scale, radius=.03)
    assert result.collision is False
    assert [neighbor.uid for neighbor in result.neighbors] == ["a", "truth"]
    assert [neighbor.conflict for neighbor in result.neighbors] == [True, False]


def test_repeated_queries_from_one_source_cannot_create_independent_evidence():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target")
    duplicates = [sample(f"same-{i}", .01, 5, {"shared"}) for i in range(1000)]
    result = assess_full_radius(target, duplicates, scale, radius=.03)
    assert result.collision is False and len(result.neighbors) == 1000
    independent = sample("independent", .02, 5, {"other"})
    assert assess_full_radius(target, [*duplicates, independent], scale, radius=.03).collision


@pytest.mark.parametrize("part", range(4))
def test_incompatible_database_graph_filters_and_layout_are_excluded(part):
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    changed = list(STRUCTURE)
    changed[part] += "-different"
    result = assess_full_radius(sample("t"), [sample("a", .01, 5),
        sample("b", .01, 5, structure=tuple(changed))], scale, radius=.03)
    assert result.collision is False and result.incompatible_candidates == 1


def test_unknown_sources_and_new_inactive_coordinates_stay_unresolved():
    scale = fit_collision_scale(STRUCTURE, [[0, 7], [1, 7]])
    target = sample("t", [0, 7])
    missing = sample("missing", [0, 7], 5, frozenset())
    changed = sample("changed", [.01, 8], 5)
    result = assess_full_radius(target, [missing, changed], scale, radius=.03)
    assert result.collision is None and result.status == "INSUFFICIENT_EVIDENCE"
    assert result.unresolved_uids == ("changed", "missing")
    for unqualified in [missing, changed]:
        result = assess_full_radius(unqualified, [target], scale, radius=.03)
        assert result.collision is None
    actual = [sample("a", [.01, 7], 5), sample("b", [.02, 7], 5)]
    assert assess_full_radius(target, [missing, *actual], scale, radius=.03).collision


def test_frozen_ranges_scale_without_clipping_and_preserve_raw_distances():
    scale = fit_collision_scale(STRUCTURE, [[0, 7], [100, 7]])
    target = sample("t", [100, 7])
    candidates = [sample("a", [101, 7], 5), sample("b", [102, 7], 5)]
    normalized = assess_full_radius(target, candidates, scale, radius=.03)
    raw = assess_full_radius(target, candidates, scale, radius=.03, normalization="raw")
    assert normalized.collision and raw.collision is None
    assert normalized.neighbors[0].raw_distance == 1
    assert normalized.neighbors[0].normalized_distance == .01
    assert normalized.outside_reference_range_uids == ("a", "b")
    assert scale.maximum.tolist() == [100, 7]
    assert scale.fingerprint == FrozenCollisionScale(**{
        **scale.as_dict(), "structure": STRUCTURE}).fingerprint


def test_scale_cannot_be_mutated_via_inputs_or_writeable_flag():
    original = np.array([[0., 7.], [1., 7.]])
    scale = fit_collision_scale(STRUCTURE, original)
    item = sample("t", original[0])
    original[:] = 100
    assert scale.minimum.tolist() == [0, 7]
    assert item.features.tolist() == [0, 7]
    for array in [scale.minimum, scale.maximum, item.features]:
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_constant_reference_exact_inputs_and_empty_population():
    scale = fit_collision_scale(STRUCTURE, [[4, 7], [4, 7]])
    target = sample("t", [4, 7])
    result = assess_full_radius(target, [sample("a", [4, 7], 5), sample("b", [4, 7], 5)],
                                scale, radius=.03)
    assert result.collision and result.neighbors[0].distance == 0
    assert assess_full_radius(target, [], scale, radius=.03).reason == "EMPTY_RADIUS"


def test_layout_width_duplicate_identity_and_target_alias_fail_explicitly():
    scale = fit_collision_scale(STRUCTURE, [[0], [1]])
    target, neighbor = sample("t"), sample("a", .01, 5)
    for candidates, message in [([neighbor, neighbor], "duplicate"),
                                ([sample("t", .01)], "aliases"),
                                ([sample("wide", [0, 1])], "width")]:
        with pytest.raises(ValueError, match=message):
            assess_full_radius(target, candidates, scale, radius=.03)
    assert assess_full_radius(target, [target, neighbor], scale, radius=.03).collision is False
    other = fit_collision_scale(("other", *STRUCTURE[1:]), [[0], [1]])
    assert assess_full_radius(target, [], other, radius=.03).reason == "SCALE_NOT_APPLICABLE"


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_numeric_parameters_fail(value):
    with pytest.raises(ValueError):
        fit_collision_scale(STRUCTURE, [[0], [1]], min_range=value)
    scale = fit_collision_scale(STRUCTURE, [[0], [1]])
    with pytest.raises(ValueError):
        assess_full_radius(sample("t"), [], scale, radius=value)


def test_nonfinite_inputs_and_unknown_normalization_fail():
    with pytest.raises(ValueError):
        sample("bad", float("nan"))
    with pytest.raises(ValueError):
        fit_collision_scale(STRUCTURE, [[0], [float("inf")]])
    with pytest.raises(ValueError):
        assess_full_radius(sample("t"), [], fit_collision_scale(STRUCTURE, [[0], [1]]),
                           radius=.03, normalization="recalculated")


def test_auxiliary_mode_preserves_legacy_default_and_reports_sparse_coverage():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target")
    candidates = [sample("single", .01, 5)]
    legacy = assess_full_radius(target, candidates, scale, radius=.03)
    evidence = assess_full_radius(target, candidates, scale, radius=.03,
                                  evidence_only=True, truth_floor=10)
    assert legacy.collision is False and legacy.truth_floor == 1.0
    assert legacy.evidence_only is False
    assert evidence.status == "INSUFFICIENT_EVIDENCE" and evidence.collision is None
    assert evidence.reason == "FEWER_THAN_TWO_INDEPENDENT_NEIGHBORS"
    assert evidence.evidence_only is True and evidence.truth_floor == 10.0
    assert evidence.independent_neighbors == () and evidence.coverage_sufficient is False


def test_auxiliary_coverage_uses_independent_neighbors_including_truth_agreements():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target")
    candidates = [sample("agreement", .001), sample("conflict", .002, 6)]
    evidence = assess_full_radius(target, candidates, scale, radius=.03,
                                  evidence_only=True, truth_floor=10)
    assert evidence.status == "NO_COLLISION" and evidence.collision is False
    assert evidence.coverage_sufficient is True
    assert evidence.independent_neighbors == ("agreement", "conflict")
    assert evidence.independent_witnesses == ()


def test_auxiliary_same_or_overlapping_sources_do_not_supply_coverage():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target", sources={"root"})
    candidates = [sample("same", .001, 6, {"root"}),
                  sample("a", .002, 6, {"u", "v"}),
                  sample("b", .003, 6, {"u"})]
    evidence = assess_full_radius(target, candidates, scale, radius=.03,
                                  evidence_only=True, truth_floor=10)
    assert evidence.status == "INSUFFICIENT_EVIDENCE" and evidence.collision is None
    assert evidence.excluded_same_source == 1 and evidence.coverage_sufficient is False
    completed = assess_full_radius(target, [*candidates, sample("c", .004, 6, {"v"})],
                                    scale, radius=.03, evidence_only=True, truth_floor=10)
    assert completed.collision is True and completed.coverage_sufficient is True
    assert completed.independent_witnesses == ("b", "c")


def test_truth_floor_removes_zero_versus_eight_but_retains_large_count_conflicts():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("zero", truth=0)
    small = [sample("eight-a", .01, math.log(8)), sample("eight-b", .02, math.log(8))]
    legacy = assess_full_radius(target, small, scale, radius=.03)
    evidence = assess_full_radius(target, small, scale, radius=.03,
                                  evidence_only=True, truth_floor=10)
    assert legacy.collision is True
    assert evidence.collision is False and evidence.coverage_sufficient is True
    assert [neighbor.true_log_gap for neighbor in evidence.neighbors] == [0.0, 0.0]
    large = [sample("hundred-a", .01, math.log(100)),
             sample("hundred-b", .02, math.log(100))]
    result = assess_full_radius(target, large, scale, radius=.03,
                                evidence_only=True, truth_floor=10)
    assert result.collision is True
    assert result.neighbors[0].true_log_gap == pytest.approx(math.log(10))


def test_auxiliary_truth_and_radius_boundaries_remain_strict():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target", truth=4)
    candidates = [sample("conflict", .01, 7), sample("on-truth", .02, 6),
                  sample("on-radius", .03, 7)]
    result = assess_full_radius(target, candidates, scale, radius=.03,
                                evidence_only=True, truth_floor=10)
    assert result.coverage_sufficient and result.collision is False
    assert [neighbor.uid for neighbor in result.neighbors] == ["conflict", "on-truth"]
    assert [neighbor.conflict for neighbor in result.neighbors] == [True, False]
    candidates[1] = sample("on-truth", .02, np.nextafter(6.0, np.inf))
    assert assess_full_radius(target, candidates, scale, radius=.03,
                              evidence_only=True, truth_floor=10).collision is True


def test_auxiliary_conflicts_remain_detected_when_agreement_pool_is_enlarged():
    scale = fit_collision_scale(STRUCTURE, [[0.0], [1.0]])
    target = sample("target", truth=0)
    conflicts = [sample("a", .02, math.log(100)), sample("b", .025, math.log(100))]
    initial = assess_full_radius(target, conflicts, scale, radius=.03,
                                 evidence_only=True, truth_floor=10)
    agreements = [sample(f"near-{i}", i * .0001, math.log(8)) for i in range(100)]
    enlarged = assess_full_radius(target, [*agreements, *conflicts], scale, radius=.03,
                                  evidence_only=True, truth_floor=10)
    assert initial.collision and enlarged.collision
    assert initial.independent_witnesses == enlarged.independent_witnesses == ("a", "b")
    assert enlarged.coverage_sufficient and len(enlarged.neighbors) == 102


@pytest.mark.parametrize("truth_floor", [0, -1, .5, True, float("nan"), float("inf")])
def test_auxiliary_truth_floor_requires_finite_count_at_least_one(truth_floor):
    with pytest.raises(ValueError):
        assess_full_radius(sample("t"), [], fit_collision_scale(STRUCTURE, [[0], [1]]),
                           radius=.03, truth_floor=truth_floor, evidence_only=True)


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_auxiliary_mode_requires_boolean_flag(value):
    with pytest.raises(ValueError, match="evidence_only"):
        assess_full_radius(sample("t"), [], fit_collision_scale(STRUCTURE, [[0], [1]]),
                           radius=.03, evidence_only=value)
