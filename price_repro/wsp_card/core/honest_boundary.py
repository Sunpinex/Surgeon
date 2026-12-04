"""Forward-only collision, concentration, and causality checks for support clusters."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math

import numpy as np
import torch

from .subquery_data import SubQueryRecord


_RECOMMENDATIONS = {
    "INPUT_FEATURE_BLINDSPOT": "检查冲突列的联合分布，并考虑多列统计或联合特征。",
    "EMPTY_CLUSTER": "指定有支持集证据的子簇。",
    "CLUSTER_NOT_HIGH_ERROR": "以高误差样本为目标，保留准确样本作为对照。",
    "NO_CLEAN_CONTROLS": "补充真实基数相近且预测准确的支持集对照。",
    "NO_LAYER_ACTIVATIONS": "先采集候选宽线性层的配对激活。",
    "NO_NONZERO_ACTIVATION_DIRECTION": "复核候选层和对照，确认可测的配对激活差异。",
    "DISTRIBUTED_UNDERFITTING": "检查全网分布式误差，保留原有权重。",
    "NO_CONCENTRATED_DIRECTION": "先复核配对激活和方向集中度，保留原有权重。",
    "NO_RESTORATION_EVIDENCE": "补充固定维度瓶颈的替换前向结果。",
    "DIFFUSE_CAUSAL_EFFECT": "复核误差在固定维度瓶颈之间的分布，保留原有权重。",
    "CAUSAL_DIRECTION_CONFIRMED": "用通过集中度检查的方向构造静态补丁，再交由裁判验收。",
}


@dataclass(frozen=True)
class CleanPair:
    bad_uid: str
    clean_uid: str


@dataclass(frozen=True)
class ClusterDiagnosis:
    cluster_id: str
    decision: str
    reason_code: str
    evidence: dict
    pairs: tuple[CleanPair, ...] = field(repr=False)
    collision_uids: tuple[str, ...] = field(repr=False)
    directions_by_layer: dict[str, np.ndarray] = field(repr=False)

    def as_report(self) -> dict:
        """Return aggregate evidence. Query identities and SVD directions stay local."""
        return {
            "cluster_id": self.cluster_id,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "evidence": self.evidence,
            "actionable_recommendation": _RECOMMENDATIONS[self.reason_code],
        }


RestorePredictions = Callable[[str, tuple[CleanPair, ...]], Sequence[float]]


def _array(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().to(device="cpu", dtype=torch.float64).numpy()
    return np.asarray(values, dtype=np.float64)


def _predictions(values, count):
    scores = _array(values)
    if scores.shape != (count,) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("expected one finite nonnegative log-cardinality prediction per query")
    return scores


class _SupportEvidence:
    def __init__(self, records, predicted_log_by_uid, alignment_layout_by_uid):
        self.records = {record.uid: record for record in sorted(records, key=lambda row: row.uid)}
        if len(self.records) != len(records):
            raise ValueError("duplicate support subquery identity")
        try:
            scores = _predictions([predicted_log_by_uid[uid] for uid in self.records], len(self.records))
        except KeyError as exc:
            raise ValueError("missing baseline prediction for a support subquery") from exc
        self.error = {
            uid: score - record.true_log_card
            for (uid, record), score in zip(self.records.items(), scores, strict=True)
        }
        groups = defaultdict(list)
        self.structure = {}
        for uid, record in self.records.items():
            layout = None if alignment_layout_by_uid is None else alignment_layout_by_uid.get(uid)
            if alignment_layout_by_uid is not None and not (isinstance(layout, str) and layout):
                raise ValueError("missing native alignment layout for a support subquery")
            key = (record.join_subgraph_sig, record.filter_cols_sig, layout)
            self.structure[uid] = key
            groups[key].append(record)
        self.collision_groups = {}
        for key, rows in groups.items():
            widths = {row.aligned_feat_vec.shape for row in rows}
            if len(widths) != 1:
                raise ValueError("comparable subqueries must share aligned feature dimensions")
            self.collision_groups[key] = (
                np.asarray([row.true_log_card for row in rows]),
                np.stack([row.aligned_feat_vec for row in rows]),
            )
        self.clean = sorted(
            (row for uid, row in self.records.items() if abs(self.error[uid]) < 0.3),
            key=lambda row: (row.true_log_card, row.uid),
        )
        self.clean_truths = [row.true_log_card for row in self.clean]

    def collides(self, uid):
        row = self.records[uid]
        truth, vectors = self.collision_groups[self.structure[uid]]
        distant = np.flatnonzero(np.abs(truth - row.true_log_card) > 2.0)
        for start in range(0, len(distant), 256):
            candidates = vectors[distant[start:start + 256]]
            if (np.abs(candidates - row.aligned_feat_vec).mean(axis=1) < 0.03).any():
                return True
        return False

    def controls(self, uid):
        truth = self.records[uid].true_log_card
        start = bisect_right(self.clean_truths, truth - 0.5)
        end = bisect_left(self.clean_truths, truth + 0.5)
        return sorted(self.clean[start:end], key=lambda other: (abs(truth - other.true_log_card), other.uid))[:2]


def _layer_directions(captures, pairs):
    required = {uid for pair in pairs for uid in (pair.bad_uid, pair.clean_uid)}
    vectors = {uid: _array(captures[uid]) for uid in required}
    first = next(iter(vectors.values()))
    if (first.ndim != 1 or not first.size
            or any(v.shape != first.shape or not np.isfinite(v).all() for v in vectors.values())):
        raise ValueError("paired layer activations must be finite, aligned one-dimensional vectors")
    differences = np.column_stack([vectors[pair.bad_uid] - vectors[pair.clean_uid] for pair in pairs])
    scale = np.max(np.abs(differences))
    if not np.isfinite(scale):
        raise ValueError("paired activation differences must be finite")
    if scale == 0:
        return {
            "width": first.size, "effective_rank": 0,
            "E5": None, "E10": None, "directional_coherence": None,
        }, None
    scaled = differences / scale
    directions, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    energy = np.square(singular)
    total = energy.sum()
    tolerance = singular[0] * max(differences.shape) * np.finfo(singular.dtype).eps
    rank = int(np.count_nonzero(singular > tolerance))
    mean_diff = np.mean(scaled, axis=1)
    mean_sq_energy = float(np.mean(np.sum(np.square(scaled), axis=0)))
    coherence = float(np.sum(np.square(mean_diff)) / mean_sq_energy) if mean_sq_energy > 0 else 0.0
    scores = {
        "width": first.size, "effective_rank": rank,
        "E5": float(energy[:5].sum() / total), "E10": float(energy[:10].sum() / total),
        "directional_coherence": min(1.0, max(0.0, coherence)),
    }
    return scores, directions[:, :min(5, rank)]


def _validate_coverage(min_control_coverage: float) -> float:
    if (isinstance(min_control_coverage, bool)
            or not isinstance(min_control_coverage, (int, float))
            or not math.isfinite(min_control_coverage)
            or not 0.0 < min_control_coverage <= 1.0):
        raise ValueError("min_control_coverage must be a finite number in (0, 1]")
    return float(min_control_coverage)


def _validate_coherence(min_directional_coherence: float) -> float:
    if (isinstance(min_directional_coherence, bool)
            or not isinstance(min_directional_coherence, (int, float))
            or not math.isfinite(min_directional_coherence)
            or not 0.0 <= min_directional_coherence <= 1.0):
        raise ValueError("min_directional_coherence must be a finite number in [0, 1]")
    return float(min_directional_coherence)


def _median_restoration(patched: np.ndarray, truths: np.ndarray, errors: np.ndarray) -> float:
    per_pair = (errors - np.abs(patched - truths)) / errors
    # Each bad query has equal weight after aggregating its two replacements.
    return float(np.median(np.median(per_pair.reshape(-1, 2), axis=1)))


def _diagnose(
    cluster_id, members, support, activations_by_layer, bottlenecks, restore_predictions,
    *, min_control_coverage=1.0, min_directional_coherence=0.0,
    shared_shift_layers=(), restore_shared_shift=None,
):
    min_control_coverage = _validate_coverage(min_control_coverage)
    min_directional_coherence = _validate_coherence(min_directional_coherence)
    evidence = {"cluster_size": len(members)}
    pairs = ()
    collision_uids = ()
    directions = {}

    def decision(reason_code):
        return ClusterDiagnosis(
            cluster_id, "GO" if reason_code == "CAUSAL_DIRECTION_CONFIRMED" else "REJECT",
            reason_code, evidence, pairs, collision_uids, directions,
        )

    if not members:
        return decision("EMPTY_CLUSTER")
    collision_uids = tuple(uid for uid in members if support.collides(uid))
    conflicts = Counter(support.structure[uid][:2] for uid in collision_uids)
    evidence.update(
        collision_index_III=len(collision_uids) / len(members),
        collision_count=len(collision_uids),
        top_conflicting_subgraphs=[
            f"{subgraph} (cols: {columns})"
            for (subgraph, columns), _ in sorted(conflicts.items(), key=lambda item: (-item[1], item[0]))[:5]
        ],
    )
    if evidence["collision_index_III"] > 0.25:
        return decision("INPUT_FEATURE_BLINDSPOT")
    if any(abs(support.error[uid]) <= 2.0 for uid in members):
        return decision("CLUSTER_NOT_HIGH_ERROR")

    matches = {uid: support.controls(uid) for uid in members}
    matched = [uid for uid in members if len(matches[uid]) == 2]
    pairs = tuple(CleanPair(uid, control.uid) for uid in matched for control in matches[uid])
    matched_coverage = len(matched) / len(members)
    evidence["matched_bad_count"] = len(matched)
    evidence["unmatched_bad_count"] = len(members) - len(matched)
    evidence["matched_coverage"] = matched_coverage
    if not matched or matched_coverage < min_control_coverage:
        return decision("NO_CLEAN_CONTROLS")
    if not activations_by_layer:
        return decision("NO_LAYER_ACTIVATIONS")

    required = {uid for pair in pairs for uid in (pair.bad_uid, pair.clean_uid)}
    energies = {}
    for layer, captures in activations_by_layer.items():
        if not required.issubset(captures):
            return decision("NO_LAYER_ACTIVATIONS")
        scores, axes = _layer_directions(captures, pairs)
        energies[layer] = scores
        if (axes is not None and scores["E5"] >= 0.45
                and scores["directional_coherence"] >= min_directional_coherence):
            directions[layer] = axes
    evidence["layer_energies"] = energies
    nonzero = [scores for scores in energies.values() if scores["E5"] is not None]
    evidence["max_layer_E5"] = max((scores["E5"] for scores in nonzero), default=None)
    evidence["max_layer_directional_coherence"] = max(
        (scores["directional_coherence"] for scores in nonzero), default=None,
    )
    if not nonzero:
        return decision("NO_NONZERO_ACTIVATION_DIRECTION")
    if not directions:
        distributed = len(nonzero) == len(energies) and all(scores["E10"] < 0.25 for scores in nonzero)
        return decision("DISTRIBUTED_UNDERFITTING" if distributed else "NO_CONCENTRATED_DIRECTION")
    has_bottleneck = restore_predictions is not None and bool(bottlenecks)
    has_shared_shift = restore_shared_shift is not None and bool(shared_shift_layers)
    if not has_bottleneck and not has_shared_shift:
        return decision("NO_RESTORATION_EVIDENCE")

    truths = np.asarray([support.records[pair.bad_uid].true_log_card for pair in pairs])
    errors = np.asarray([abs(support.error[pair.bad_uid]) for pair in pairs])
    restoration = {}
    if has_bottleneck:
        for layer in dict.fromkeys(bottlenecks):
            patched = _predictions(restore_predictions(layer, pairs), len(pairs))
            restoration[layer] = _median_restoration(patched, truths, errors)
        evidence["restore_by_bottleneck"] = restoration
    shared_restoration = {}
    if has_shared_shift:
        for layer in dict.fromkeys(shared_shift_layers):
            patched = _predictions(restore_shared_shift(layer, pairs), len(pairs))
            shared_restoration[layer] = _median_restoration(patched, truths, errors)
        evidence["shared_shift_restore_by_layer"] = shared_restoration
        bottleneck_go = bool(restoration) and max(restoration.values()) >= 0.30
        shared_go = max(shared_restoration.values()) >= 0.30
        if bottleneck_go and shared_go:
            evidence["causal_pathway"] = "both"
        elif bottleneck_go:
            evidence["causal_pathway"] = "bottleneck"
        elif shared_go:
            evidence["causal_pathway"] = "shared_shift_head" if restoration else "shared_shift"
        else:
            evidence["causal_pathway"] = "diffuse"
    all_scores = [*restoration.values(), *shared_restoration.values()]
    evidence["max_restore"] = max(all_scores)
    return decision("CAUSAL_DIRECTION_CONFIRMED" if evidence["max_restore"] >= 0.30 else "DIFFUSE_CAUSAL_EFFECT")


@torch.no_grad()
def diagnose_clusters(
    records: Iterable[SubQueryRecord], predicted_log_by_uid: Mapping[str, float],
    activations_by_layer: Mapping[str, Mapping[str, object]] | None = None, *,
    bottlenecks: Sequence[str] = (), restore_predictions: RestorePredictions | None = None,
    alignment_layout_by_uid: Mapping[str, str] | None = None,
    min_control_coverage: float = 1.0,
    min_directional_coherence: float = 0.0,
    shared_shift_layers: Sequence[str] = (),
    restore_shared_shift: RestorePredictions | None = None,
) -> tuple[ClusterDiagnosis, ...]:
    """Diagnose the up to four sign/depth bins of high-error support queries."""
    _validate_coverage(min_control_coverage)
    _validate_coherence(min_directional_coherence)
    support = _SupportEvidence(tuple(records), predicted_log_by_uid, alignment_layout_by_uid)
    clusters = defaultdict(list)
    for uid, row in support.records.items():
        error = support.error[uid]
        if abs(error) > 2.0:
            sign = "over_est" if error > 0 else "under_est"
            depth = "join3orless" if row.num_joins <= 3 else "join4plus"
            clusters[f"{sign}_{depth}"].append(uid)
    return tuple(
        _diagnose(
            name, members, support, activations_by_layer, bottlenecks, restore_predictions,
            min_control_coverage=min_control_coverage,
            min_directional_coherence=min_directional_coherence,
            shared_shift_layers=shared_shift_layers,
            restore_shared_shift=restore_shared_shift,
        )
        for name, members in sorted(clusters.items())
    )


@torch.no_grad()
def diagnose_cluster(
    cluster_id: str, member_uids: Iterable[str],
    records: Iterable[SubQueryRecord], predicted_log_by_uid: Mapping[str, float],
    activations_by_layer: Mapping[str, Mapping[str, object]] | None = None, *,
    bottlenecks: Sequence[str] = (), restore_predictions: RestorePredictions | None = None,
    alignment_layout_by_uid: Mapping[str, str] | None = None,
    min_control_coverage: float = 1.0,
    min_directional_coherence: float = 0.0,
    shared_shift_layers: Sequence[str] = (),
    restore_shared_shift: RestorePredictions | None = None,
) -> ClusterDiagnosis:
    """Evaluate a fixed support endpoint with the same three diagnostic checks."""
    _validate_coverage(min_control_coverage)
    _validate_coherence(min_directional_coherence)
    support = _SupportEvidence(tuple(records), predicted_log_by_uid, alignment_layout_by_uid)
    members = tuple(sorted(member_uids))
    if not isinstance(cluster_id, str) or not cluster_id or len(set(members)) != len(members):
        raise ValueError("expected a named cluster of distinct support subqueries")
    if any(uid not in support.records for uid in members):
        raise ValueError("cluster members must come from the supplied support population")
    return _diagnose(
        cluster_id, members, support, activations_by_layer, bottlenecks, restore_predictions,
        min_control_coverage=min_control_coverage,
        min_directional_coherence=min_directional_coherence,
        shared_shift_layers=shared_shift_layers,
        restore_shared_shift=restore_shared_shift,
    )
