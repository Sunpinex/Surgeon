from dataclasses import replace
import json
import math

import numpy as np
import pytest

from price.data import Example
from wsp_card.core.subquery_data import SubQueryRecord
from wsp_card.runs.gate1_data import ControlLabels, ControlPair, FitData, Gate1DataError, SupportRow
from wsp_card.runs.gate2_cohorts import build_blind_cohorts


def _row(sid, truth, baseline, layout, value):
    example = Example(([], [], [], []), baseline)
    graph = json.dumps(["test", ["a", "b"], [[['a', 'k'], ['b', 'k']]]])
    columns = json.dumps([['a', 'category'], ['b', 'status']])
    record = SubQueryRecord(sid, sid, '0', graph, columns, 1, 2, math.log(truth), [value], example)
    return SupportRow(sid, "test", record, example, layout, truth, baseline, baseline, 10_000, 2)


def _fit():
    rows = {
        "high": _row("high", 10, 150, "positive", 0.8),
        "low": _row("low", 1, 10, "negative", 0.15),
        "tall": _row("tall", 100, 10, "negative", 0.16),
    }
    for i in range(270):
        sid = f"clean-{i}"
        truth = (1, 10, 100)[i % 3]
        rows[sid] = _row(sid, truth, truth, sid, 0.2)
    controls = ControlLabels(("high",), (ControlPair("low", "tall", 0.01, math.log(100)),))
    return FitData(rows, (), (), (), controls, "fixture")


def test_blind_cohorts_keep_controls_local_and_align_pairwise_distances():
    fit = _fit()
    cohorts = build_blind_cohorts(fit)
    reversed_fit = replace(fit, support=dict(reversed(tuple(fit.support.items()))))
    repeat = build_blind_cohorts(reversed_fit)
    for name, cohort in cohorts.items():
        assert len(cohort.examples) == len(cohort.truth) == 256
        assert cohort.selection_sha256 == repeat[name].selection_sha256
        assert set(cohort.metadata) == {"aligned_features", "aligned_width", "mean_l1", "num_joins", "structure"}
        assert not any(array.flags.writeable for array in cohort.metadata.values())
        assert cohort.matched_target_count == cohort.target_count
        distance = cohort.metadata['mean_l1']
        assert distance.shape == (256, 256)
        np.testing.assert_array_equal(distance, distance.T)
        np.testing.assert_array_equal(np.diag(distance), 0.0)
        assert np.count_nonzero(distance == 2.0) == 256 * 255 - (2 if name == "negative" else 0)
    assert cohorts["positive"].expected_conflicts == ()
    assert cohorts["negative"].expected_conflicts == ((('a', 'b'), ('a.category', 'b.status')),)


def test_blind_cohorts_require_separate_signed_controls():
    fit = _fit()
    with pytest.raises(Gate1DataError, match="signed support controls"):
        build_blind_cohorts(replace(fit, controls=None))
    overlap = replace(fit.controls, positive=("low",))
    with pytest.raises(Gate1DataError, match="disjoint signed multi-table rows"):
        build_blind_cohorts(replace(fit, controls=overlap))


def test_default_ordered_fixture_hashes_are_unchanged():
    cohorts = build_blind_cohorts(_fit())
    assert {kind: cohort.selection_sha256 for kind, cohort in cohorts.items()} == {
        "positive": "e008fb618b4f67318091c3646da55c6693b6cb7d9c00cf288fca53fd2033eab0",
        "negative": "370fcf212e9873343a1efaaa47c1f043e872721b779c41db9e9b9e0f351490db",
    }


def test_balanced_cohort_expands_strata_and_retains_signed_negative_pairs():
    fit = _fit()
    rows = dict(fit.support)
    for index in range(540):
        sid = f"anchor-{index}"
        rows[sid] = _row(sid, 100, 100, "anchor", 0.3)
    for sign, baseline in (("over", 2000), ("under", 2)):
        for joins in (2, 4):
            for index in range(52):
                sid = f"{sign}-{joins}-{index}"
                row = _row(sid, 100, baseline, sid, 0.5)
                rows[sid] = replace(row, record=replace(row.record, num_joins=joins))
    # A high-error row with no clean anchor within the strict truth-gap bound.
    rows["unmatched"] = _row("unmatched", 1_000_000, 123, "solo", 0.5)
    fit = replace(fit, support=rows)
    cohorts = build_blind_cohorts(fit, mode="balanced")
    repeat = build_blind_cohorts(replace(fit, support=dict(reversed(rows.items()))), mode="balanced")
    for kind, cohort in cohorts.items():
        assert len(cohort.examples) == 512
        assert cohort.selection_sha256 == repeat[kind].selection_sha256
        assert set(cohort.metadata) == {"aligned_features", "aligned_width", "mean_l1", "num_joins", "structure"}
    positive, negative = cohorts["positive"], cohorts["negative"]
    assert list(positive.group_counts.values()) == [48] * 4
    assert positive.group_counts == positive.group_matched_counts
    assert positive.target_count == positive.matched_target_count == 192
    assert negative.target_count == negative.matched_target_count == 2
    pos_ids = set(map(id, positive.examples))
    neg_ids = set(map(id, negative.examples))
    assert id(rows["unmatched"].example) not in pos_ids
    for sid in ("low", "tall"):
        assert id(rows[sid].example) in neg_ids - pos_ids


def test_balanced_cohort_requires_sufficient_signed_paired_strata():
    with pytest.raises(Gate1DataError, match="fully paired targets"):
        build_blind_cohorts(_fit(), mode="balanced")
    with pytest.raises(Gate1DataError, match="unknown blinded cohort mode"):
        build_blind_cohorts(_fit(), mode="ambiguous")


def test_balanced_group_audit_requires_measured_restoration_and_correct_reference():
    from wsp_card.runs.gate2_balanced_mission import _group_evidence

    group = "under_est_join4plus"
    refs = {group: {"count": 48, "decision": "GO", "coverage": 1., "collision_index_III": 0.,
                    "E5": .91, "directional_coherence": .44, "shared_shift_restore": {"final_linear2": .79}}}
    tools = [
        {"call": 1, "name": "forward_capture",
         "arguments": {"split": "support", "intervention": {"layer": "final_linear2", "operation": "add"}},
         "result": {"status": "ok", "predictions": "h1"}},
        {"call": 2, "name": "run_python", "arguments": {
            "code": "print('observed', np.median(rest), 'constant', 0.4)", "handles": {"rest": "h1"}},
         "result": {"status": "ok", "output": "observed 0.79 constant 0.4"}},
    ]
    for value, expected_call, match in ((.79, 2, True), (.4, None, False)):
        line = f"GROUP {group} GO 48 0.0 1.0 0.91 0.44 {value} final_linear2"
        event = {"call": 3, "name": "run_python", "arguments": {"code": f"print({line!r})", "handles": {}},
                 "result": {"status": "ok", "output": line}}
        entry, = _group_evidence([*tools, event], refs)[group]
        assert entry["matches_reference"] is match
        assert entry["measurement_call"] == expected_call
        assert not entry["line_reads_restoration"]


def test_balanced_templates_fit_tool_limits_and_use_both_projected_solves():
    import ast
    from wsp_card.agent.analysis import _MAX_NODES, MAX_SCRIPT
    from wsp_card.runs import gate2_balanced_mission as mission

    for script in (mission._COLLISION, mission._MATCH, mission._JOIN, mission._RESTORE, mission._GROUP,
                   mission._FD, mission._FIT_FFN, mission._FIT_HEAD):
        assert len(list(ast.walk(ast.parse(script)))) <= _MAX_NODES
        assert len(script) <= MAX_SCRIPT
    assert mission._FIT_FFN.count("np.soft_project(cov,") == 2
    assert mission._FIT_HEAD.count("np.soft_project(cov,") == 2


def test_named_balanced_program_bounds_and_measured_go_or_reject():
    from wsp_card.agent.analysis import _Interpreter
    from wsp_card.runs.gate2_balanced_mission import expand_balanced_program

    for ref in ("@balanced/unknown", "@balanced/group/01", "@balanced/groups/012",
                "@balanced/join/11", "@balanced/join/20", "@balanced/fitrows/4",
                "@balanced/head .2 1 .026", "@balanced/ffn 1 0 .01", "@balanced/head nan 1 .001",
                "@balanced/head .02 2.5 .025\nimport os", "@balanced/head 1e999 1 .01"):
        with pytest.raises(ValueError):
            expand_balanced_program(ref)
    adjusted = expand_balanced_program("@balanced/head .07 2 .021")
    assert "lam=0.07*" in adjusted and "mu=2.0*" in adjusted and ".021/" in adjusted
    assert adjusted.count("np.soft_project(cov,") == 2

    a, b = np.arange(3), np.arange(3, 6)
    inputs = {"p": np.full(6, 3.), "z": np.ones(6), "ps": np.ones(6), "ph": np.full(6, 2.),
              "rows": np.arange(6), "k0": a, "k1": b}
    info = np.tile([3., .0, 1., .90, .40], (3, 1))
    weak = info.copy()
    weak[:, 4] = .05
    inputs.update(s0=info, s1=weak)
    out, arrays = _Interpreter(inputs, {}).run(expand_balanced_program("@balanced/groups/01"))
    assert "GROUP over_est_join3orless GO" in out and "GROUP over_est_join4plus REJECT" in out
    assert sum(line.startswith("GO ") for line in out.splitlines()) == 1
    np.testing.assert_array_equal(arrays["g0"], a)
    assert len(arrays["g1"]) == 0
    fit_inputs = {"rows": np.arange(6), "alla": np.arange(6), "allc": np.arange(6), **arrays}
    _, selected = _Interpreter(fit_inputs, {}).run(expand_balanced_program("@balanced/fitrows/01"))
    np.testing.assert_array_equal(selected["b"], a)
