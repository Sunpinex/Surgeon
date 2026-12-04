"""Construct two blinded, reproducible views of the signed support workload."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from types import MappingProxyType

import numpy as np

from price.data import Example
from wsp_card.runs.gate1_data import FitData, Gate1DataError
from wsp_card.runs.gate1_local_surgery import _clean, _rank


_MIN_ROWS = 256
_MAX_ANALYSIS_ELEMENTS = 2_000_000
_ORDER = "wsp-day5-blind-order-v1"
_BACKGROUND = "wsp-day5-clean-background-v1"
_BALANCED_ORDER = "wsp-day5-balanced-target-v1"
_PER_GROUP = 48
_BALANCED_ROWS = 512
GROUP_IDS = tuple(f"{sign}_{depth}" for sign in ("over_est", "under_est")
                  for depth in ("join3orless", "join4plus"))


@dataclass(frozen=True, repr=False)
class BlindCohort:
    examples: tuple[Example, ...]
    truth: tuple[int, ...]
    baseline: tuple[float, ...]
    metadata: Mapping[str, np.ndarray]
    structures: Mapping[int, Mapping[str, tuple[str, ...]]]
    expected_conflicts: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    selection_sha256: str
    target_count: int
    matched_target_count: int
    shared_clean_count: int
    group_counts: Mapping[str, int]
    group_matched_counts: Mapping[str, int]


def _structure(row):
    return row.record.join_subgraph_sig, row.record.filter_cols_sig, row.layout


def _relation_names(structure):
    graph, columns, _ = structure
    _, tables, _ = json.loads(graph)
    filters = tuple(f"{table}.{column}" for table, column in json.loads(columns))
    return tuple(tables), filters


def _materialize(rows, selected, expected, *, target_count, matched_target_count, shared_clean_count,
                 group_counts, group_matched_counts):
    ordered = _rank(selected, _ORDER)
    ordered_rows = [rows[sid] for sid in ordered]
    keys = [_structure(row) for row in ordered_rows]
    codes = {key: index for index, key in enumerate(sorted(set(keys)))}
    structures = {}
    for group, index in codes.items():
        tables, columns = _relation_names(group)
        structures[index] = MappingProxyType({"tables": tables, "filter_columns": columns})
    vectors = [row.record.aligned_feat_vec for row in ordered_rows]
    widths = np.array([vector.size for vector in vectors], dtype=np.int64)
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    if len(vectors) ** 2 > _MAX_ANALYSIS_ELEMENTS:
        raise Gate1DataError("blinded support distance matrix exceeds the analysis allowance")
    distances = np.full((len(vectors), len(vectors)), 2.0, dtype=np.float64)
    for indices in groups.values():
        if len(set(widths[indices])) != 1:
            raise Gate1DataError("comparable blinded rows have different aligned feature dimensions")
        group = np.stack([vectors[index] for index in indices])
        for index, vector in zip(indices, group, strict=True):
            distances[index, indices] = np.abs(group - vector).mean(axis=1)
    metadata = {
        "mean_l1": distances,
        "aligned_width": widths,
        "structure": np.array([codes[key] for key in keys], dtype=np.int64),
        "num_joins": np.array([row.record.num_joins for row in ordered_rows], dtype=np.int64),
    }
    max_width = int(widths.max())
    if max_width * len(vectors) <= _MAX_ANALYSIS_ELEMENTS:
        padded = np.zeros((len(vectors), max_width), dtype=np.float64)
        for index, vector in enumerate(vectors):
            padded[index, :len(vector)] = vector
        metadata["aligned_features"] = padded
    for values in metadata.values():
        values.setflags(write=False)
    selection = sha256("\0".join(ordered).encode()).hexdigest()
    return BlindCohort(tuple(row.example for row in ordered_rows), tuple(row.truth for row in ordered_rows),
                       tuple(row.baseline for row in ordered_rows),
                       MappingProxyType(metadata), MappingProxyType(structures), expected, selection,
                       target_count, matched_target_count, shared_clean_count,
                       MappingProxyType(group_counts), MappingProxyType(group_matched_counts))


def _clean_lookup(rows, clean):
    by_truth = sorted((rows[sid].record.true_log_card, sid) for sid in clean)
    return by_truth, [truth for truth, _ in by_truth]


def _matched_pair(truth, lookup):
    by_truth, truths = lookup
    start, stop = bisect_right(truths, truth - 0.5), bisect_left(truths, truth + 0.5)
    if stop - start < 2:
        return ()
    nearest = sorted(by_truth[start:stop], key=lambda other: (abs(other[0] - truth), other[1]))[:2]
    return tuple(sid for _, sid in nearest)


def _group(row):
    residual = math.log(max(1, row.baseline)) - row.record.true_log_card
    if abs(residual) <= 2.0:
        return None
    sign = "over_est" if residual > 0 else "under_est"
    depth = "join4plus" if row.record.num_joins >= 4 else "join3orless"
    return f"{sign}_{depth}"


def _balanced_targets(rows, negative, lookup):
    candidates = defaultdict(list)
    for sid, row in rows.items():
        group = _group(row)
        if sid not in negative and group is not None:
            candidates[group].append(sid)
    selected = set()
    controls = set()
    control_slots = _BALANCED_ROWS - len(GROUP_IDS) * _PER_GROUP
    for group in GROUP_IDS:
        count = 0
        for sid in _rank(candidates[group], _BALANCED_ORDER + ":" + group):
            pair = _matched_pair(rows[sid].record.true_log_card, lookup)
            if pair and len(controls | set(pair)) <= control_slots:
                selected.add(sid)
                controls.update(pair)
                count += 1
                if count == _PER_GROUP:
                    break
        if count != _PER_GROUP:
            raise Gate1DataError(f"balanced support requires {_PER_GROUP} fully paired targets in {group}")
    return selected


def build_blind_cohorts(fit: FitData, *, mode="default") -> dict[str, BlindCohort]:
    """Use operator labels only for sampling and later checks of the refusal report."""
    if fit.controls is None:
        raise Gate1DataError("signed support controls are required for the blinded experiment")
    rows = {sid: row for sid, row in fit.support.items() if row.table_count > 1}
    positive = set(fit.controls.positive)
    negative = {sid for pair in fit.controls.negative for sid in (pair.left_id, pair.right_id)}
    if not positive or not negative or positive & negative or not (positive | negative) <= rows.keys():
        raise Gate1DataError("both support pathology fixtures must identify disjoint signed multi-table rows")
    for pair in fit.controls.negative:
        left, right = rows[pair.left_id], rows[pair.right_id]
        if (_structure(left) != _structure(right)
                or left.record.aligned_feat_vec.shape != right.record.aligned_feat_vec.shape
                or np.abs(left.record.aligned_feat_vec - right.record.aligned_feat_vec).mean() >= 0.03
                or abs(left.record.true_log_card - right.record.true_log_card) <= 2.0):
            raise Gate1DataError("signed negative support rows no longer exhibit comparable feature collisions")
    if mode not in ("default", "balanced"):
        raise Gate1DataError("unknown blinded cohort mode")
    clean = {sid for sid, row in rows.items() if sid not in positive | negative and _clean(row)}
    lookup = _clean_lookup(rows, clean)
    if mode == "balanced":
        positive = _balanced_targets(rows, negative, lookup)
    target_rows = {"positive": positive, "negative": negative}
    background_order = _rank(clean, _BACKGROUND)
    selected, matched, counts, matched_counts = {}, {}, {}, {}
    for kind, targets in target_rows.items():
        pairs = {sid: _matched_pair(rows[sid].record.true_log_card, lookup) for sid in targets}
        selected[kind] = targets | {other for pair in pairs.values() for other in pair}
        matched[kind] = sum(bool(pair) for pair in pairs.values())
        counts[kind] = dict.fromkeys(GROUP_IDS, 0)
        matched_counts[kind] = dict.fromkeys(GROUP_IDS, 0)
        for sid, pair in pairs.items():
            group = _group(rows[sid])
            if group is not None:
                counts[kind][group] += 1
                matched_counts[kind][group] += bool(pair)
    size = max(_BALANCED_ROWS if mode == "balanced" else _MIN_ROWS, *(len(sids) for sids in selected.values()))
    for sids in selected.values():
        missing = size - len(sids)
        sids.update([sid for sid in background_order if sid not in sids][:missing])
        if len(sids) != size:
            raise Gate1DataError("insufficient signed clean controls for equal-size blinded views")
    shared = len(selected["positive"] & selected["negative"])
    conflicts = Counter(_relation_names(_structure(rows[sid])) for sid in negative)
    expected = tuple(signature for signature, _ in sorted(conflicts.items(), key=lambda item: (-item[1], item[0])))
    return {
        kind: _materialize(rows, selected[kind], expected if kind == "negative" else (),
                           target_count=len(targets), matched_target_count=matched[kind], shared_clean_count=shared,
                           group_counts=counts[kind], group_matched_counts=matched_counts[kind])
        for kind, targets in target_rows.items()
    }
