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
    "NONLINEAR_COUPLING_BOTTLENECK": "输入特征包含可预测信息，但候选线性层存在高阶非线性耦合或正常锚点漂移，保留原有权重并考虑前置高维层或结构化特征。",
    "INSUFFICIENT_PROBE_SIGNAL": "折外探针未达到明确恢复水平，补充独立样本或复核输入特征覆盖后再决策。",
    "INSUFFICIENT_DATA": "布局内独立父查询数不足最小统计门槛（默认 30），暂不强制路由，需先补充独立观测样本。",
    "EMPTY_CLUSTER": "指定有支持集证据的子簇。",
    "CLUSTER_NOT_HIGH_ERROR": "以高误差样本为目标，保留准确样本作为对照。",
    "NO_CLEAN_CONTROLS": "补充真实基数相近且预测准确的支持集对照。",
    "NO_LAYER_ACTIVATIONS": "先采集候选宽线性层的配对激活。",
    "NO_NONZERO_ACTIVATION_DIRECTION": "复核候选层和对照，确认可测的配对激活差异。",
    "DISTRIBUTED_UNDERFITTING": "检查全网分布式误差，保留原有权重。",
    "NO_CONCENTRATED_DIRECTION": "先复核配对激活和方向集中度，保留原有权重。",
    "NO_RESTORATION_EVIDENCE": "补充固定维度瓶颈或高维读出层的替换前向结果。",
    "DIFFUSE_CAUSAL_EFFECT": "复核误差在瓶颈与高维读出层之间的分布，保留原有权重。",
    "CAUSAL_DIRECTION_CONFIRMED": "用通过三级诊断门禁的层和方向构造静态补丁，再交由裁判验收。",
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
        self.active_collision_groups = {}
        for key, rows in groups.items():
            widths = {row.aligned_feat_vec.shape for row in rows}
            if len(widths) != 1:
                raise ValueError("comparable subqueries must share aligned feature dimensions")
            truths = np.asarray([row.true_log_card for row in rows], dtype=np.float64)
            vectors = np.stack([row.aligned_feat_vec for row in rows]).astype(np.float64, copy=False)
            self.collision_groups[key] = (truths, vectors)
            mins = vectors.min(axis=0)
            maxs = vectors.max(axis=0)
            spans = maxs - mins
            active = spans >= 1e-6
            if active.any():
                normed = (vectors[:, active] - mins[active]) / spans[active]
            else:
                normed = np.zeros((len(rows), 0), dtype=np.float64)
            self.active_collision_groups[key] = (truths, normed, active, mins, spans)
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

    def active_collides(self, uid, *, threshold: float = 0.03) -> bool:
        """Check collision strictly on active (non-constant) normalized feature coordinates."""
        row = self.records[uid]
        truth, normed, active, mins, spans = self.active_collision_groups[self.structure[uid]]
        distant = np.flatnonzero(np.abs(truth - row.true_log_card) > 2.0)
        if not len(distant):
            return False
        if not active.any():
            # Every feature coordinate is constant across the group while truths differ by > 2.0.
            return True
        vec = (np.asarray(row.aligned_feat_vec, dtype=np.float64)[active] - mins[active]) / spans[active]
        for start in range(0, len(distant), 256):
            candidates = normed[distant[start:start + 256]]
            if (np.abs(candidates - vec).mean(axis=1) < threshold).any():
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


@torch.no_grad()
def evaluate_linear_editability(
    layer_inputs_by_layer: Mapping[str, Mapping[str, object]],
    error_by_uid: Mapping[str, float],
    member_uids: Sequence[str],
    clean_uids: Sequence[str],
    *,
    lam_rel: float = 1e-3,
    ridge_rel: float = 0.05,
    anchor_weight: float = 5.0,
    min_linear_recovery: float = 0.15,
    max_clean_anchor_drift: float = 0.35,
) -> dict[str, dict]:
    """Tier-2 forward-only out-of-fold linear editability and clean-anchor drift check.

    Splits cluster members and clean anchors deterministically into two halves, fits a
    soft-nullspace ridge linear readout with zero-target clean anchors on one half, and
    measures out-of-fold residual recovery alongside clean-anchor P95 drift on the other.
    """
    members = tuple(member_uids)
    cleans = tuple(clean_uids)
    results: dict[str, dict] = {}
    if len(members) < 2 or len(cleans) < 2:
        return results

    err_vec = np.asarray([float(error_by_uid[uid]) for uid in members], dtype=np.float64)
    target_vec = -err_vec  # desired additive shift in log-cardinality space

    for layer, inputs_map in layer_inputs_by_layer.items():
        if not all(uid in inputs_map for uid in members) or not all(uid in inputs_map for uid in cleans):
            continue
        x_bad = np.stack([_array(inputs_map[uid]).reshape(-1) for uid in members], axis=0)
        x_cln = np.stack([_array(inputs_map[uid]).reshape(-1) for uid in cleans], axis=0)
        if x_bad.shape[1] != x_cln.shape[1] or not np.isfinite(x_bad).all() or not np.isfinite(x_cln).all():
            raise ValueError(f"layer {layer} inputs must be finite and aligned for linear editability")
        width = x_bad.shape[1]
        oof_shift = np.zeros(len(members), dtype=np.float64)
        oof_clean_drift = np.zeros(len(cleans), dtype=np.float64)

        for parity in (0, 1):
            bad_val = np.arange(len(members)) % 2 == parity
            bad_tr = ~bad_val
            cln_val = np.arange(len(cleans)) % 2 == parity
            cln_tr = ~cln_val
            if not bad_tr.any() or not bad_val.any() or not cln_tr.any() or not cln_val.any():
                continue
            xb_tr, yb_tr = x_bad[bad_tr], target_vec[bad_tr]
            xc_tr = x_cln[cln_tr]
            c0 = (xc_tr.T @ xc_tr) / float(len(xc_tr))
            md = float(np.mean(np.diag(c0)))
            lam = max(1e-8, lam_rel * (md if md > 0.0 else 1.0))
            eye_d = np.eye(width, dtype=np.float64)
            p_mat = lam * np.linalg.solve(c0 + lam * eye_d, eye_d)
            p_mat = 0.5 * (p_mat + p_mat.T)

            sqrt_a = math.sqrt(max(0.0, anchor_weight))
            if sqrt_a > 0.0:
                k_tr = np.concatenate([xb_tr.T, sqrt_a * xc_tr.T], axis=1)
                y_tr = np.concatenate([yb_tr, np.zeros(len(xc_tr), dtype=np.float64)], axis=0)
            else:
                k_tr, y_tr = xb_tr.T, yb_tr
            pk = p_mat @ k_tr
            tr_g = float(np.sum(pk * pk))
            mu = max(1e-8, ridge_rel * (tr_g if tr_g > 0.0 else 1.0))
            if pk.shape[1] < width:
                rhs = pk.T @ p_mat
                sol = np.linalg.solve(pk.T @ pk + mu * np.eye(pk.shape[1], dtype=np.float64), rhs)
                w = y_tr @ sol
            else:
                sol = np.linalg.solve(pk @ pk.T + mu * eye_d, p_mat)
                w = (y_tr @ pk.T) @ sol

            oof_shift[bad_val] = x_bad[bad_val] @ w
            oof_clean_drift[cln_val] = np.abs(x_cln[cln_val] @ w)

        abs_before = np.maximum(1e-12, np.abs(err_vec))
        abs_after = np.abs(err_vec + oof_shift)
        oof_recovery = float(np.median(1.0 - abs_after / abs_before))
        drift_p95 = float(np.percentile(oof_clean_drift, 95))
        median_signal = float(np.median(np.abs(oof_shift)))
        snr = float(median_signal / (drift_p95 + 1e-6))
        passed = bool(oof_recovery >= min_linear_recovery and drift_p95 <= max_clean_anchor_drift)
        results[layer] = {
            "width": int(width),
            "oof_linear_recovery": oof_recovery,
            "clean_anchor_drift_p95": drift_p95,
            "projection_snr": snr,
            "passed": passed,
        }
    return results


@torch.no_grad()
def _diagnose_three_tier(
    cluster_id: str,
    members: Sequence[str],
    support: _SupportEvidence,
    activations_by_layer: Mapping[str, Mapping[str, object]] | None,
    bottlenecks: Sequence[str],
    restore_predictions: RestorePredictions | None,
    *,
    probe_result: dict | None = None,
    probe_config=None,
    layer_inputs_by_layer: Mapping[str, Mapping[str, object]] | None = None,
    min_control_coverage: float = 0.80,
    min_directional_coherence: float = 0.15,
    min_linear_recovery: float = 0.15,
    max_clean_anchor_drift: float = 0.35,
    shared_shift_layers: Sequence[str] = (),
    restore_shared_shift: RestorePredictions | None = None,
    allow_intermediate_probe: bool = True,
) -> ClusterDiagnosis:
    """Three-tier honest boundary gate replacing full-vector mean-L1 collision screening.

    Tier 1: Active-dimension normalized collision + out-of-fold tree probe R_1D.
    Tier 2: Candidate-layer activation concentration, directional coherence, and
            out-of-fold linear editability / clean-anchor drift check.
    Tier 3: Cluster-level causal restoration >= 0.30 at s'' or pre-fusion readout layers.
    """
    from .predictability import ProbeConfig, assess_cohort

    min_control_coverage = _validate_coverage(min_control_coverage)
    min_directional_coherence = _validate_coherence(min_directional_coherence)
    cfg = ProbeConfig() if probe_config is None else probe_config
    evidence: dict = {"boundary_version": "three_tier_v2", "cluster_size": len(members)}
    pairs: tuple[CleanPair, ...] = ()
    collision_uids: tuple[str, ...] = ()
    directions: dict[str, np.ndarray] = {}

    def decision(reason_code: str) -> ClusterDiagnosis:
        return ClusterDiagnosis(
            cluster_id, "GO" if reason_code == "CAUSAL_DIRECTION_CONFIRMED" else "REJECT",
            reason_code, evidence, pairs, collision_uids, directions,
        )

    if not members:
        return decision("EMPTY_CLUSTER")

    # ---- Tier 1: Active-dimension collision + out-of-fold tree probe R_1D ----
    collision_uids = tuple(uid for uid in members if support.active_collides(uid))
    conflicts = Counter(support.structure[uid][:2] for uid in collision_uids)
    active_iii = len(collision_uids) / len(members)
    evidence.update(
        active_collision_index_III=active_iii,
        collision_index_III=active_iii,
        collision_count=len(collision_uids),
        top_conflicting_subgraphs=[
            f"{subgraph} (cols: {columns})"
            for (subgraph, columns), _ in sorted(conflicts.items(), key=lambda item: (-item[1], item[0]))[:5]
        ],
    )

    probe_ratio = None
    probe_has_info = False
    if probe_result is not None:
        cohort = assess_cohort(probe_result, members, cfg)
        probe_cov = cohort["scored"] / max(1, cohort["n"])
        probe_ratio = cohort.get("ratio")
        subset = cohort.get("descriptive_scored_subset") or {}
        if probe_ratio is None and probe_cov >= 0.80 and subset.get("ratio") is not None:
            probe_ratio = float(subset["ratio"])
        evidence["tier1_probe"] = {
            "status": cohort["status"],
            "reason": cohort["reason"],
            "ratio_R1D": probe_ratio,
            "coverage": probe_cov,
            "scored": cohort["scored"],
            "n": cohort["n"],
            "baseline_mae": cohort.get("baseline_median_absolute_error") or subset.get("baseline_median_absolute_error"),
            "probe_mae": cohort.get("probe_median_absolute_error") or subset.get("probe_median_absolute_error"),
        }
        if cohort["status"] == "REJECT" or (probe_ratio is not None and probe_ratio <= cfg.reject_threshold):
            return decision("INPUT_FEATURE_BLINDSPOT")
        if cohort["status"] == "GO" or (probe_ratio is not None and probe_ratio >= cfg.go_threshold):
            probe_has_info = True
        elif probe_ratio is not None:
            if active_iii > 0.25:
                return decision("INPUT_FEATURE_BLINDSPOT")
            if not allow_intermediate_probe:
                return decision("INSUFFICIENT_PROBE_SIGNAL")
        else:
            if active_iii > 0.25:
                return decision("INPUT_FEATURE_BLINDSPOT")
    else:
        if active_iii > 0.25:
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

    # ---- Tier 2: Activation concentration, directional coherence & linear editability ----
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

    linear_eval = {}
    if layer_inputs_by_layer:
        clean_uids = [row.uid for row in support.clean]
        linear_eval = evaluate_linear_editability(
            layer_inputs_by_layer, support.error, matched, clean_uids,
            min_linear_recovery=min_linear_recovery,
            max_clean_anchor_drift=max_clean_anchor_drift,
        )
        evidence["tier2_linear_editability"] = linear_eval
        editable_layers = [layer for layer, stats in linear_eval.items() if stats["passed"]]
        evidence["editable_layers"] = editable_layers
    else:
        editable_layers = list(directions.keys())

    if not directions:
        if probe_has_info:
            return decision("NONLINEAR_COUPLING_BOTTLENECK")
        distributed = len(nonzero) == len(energies) and all(scores["E10"] < 0.25 for scores in nonzero)
        return decision("DISTRIBUTED_UNDERFITTING" if distributed else "NO_CONCENTRATED_DIRECTION")

    if layer_inputs_by_layer and linear_eval and not editable_layers:
        return decision("NONLINEAR_COUPLING_BOTTLENECK")

    # ---- Tier 3: Cluster causal restoration at s'' or pre-fusion readout layers ----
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
    all_scores = [*restoration.values(), *shared_restoration.values()]
    evidence["max_restore"] = max(all_scores)
    evidence["recommended_layers"] = [
        layer for layer in editable_layers if layer in directions
    ] or list(editable_layers) or list(directions.keys())
    return decision("CAUSAL_DIRECTION_CONFIRMED" if evidence["max_restore"] >= 0.30 else "DIFFUSE_CAUSAL_EFFECT")


def _build_probe_samples(
    support: _SupportEvidence,
    predicted_log_by_uid: Mapping[str, float],
    sources_by_uid: Mapping[str, Iterable[str]] | None,
):
    from .predictability import ProbeSample

    samples = []
    for uid, row in support.records.items():
        join_sig, filter_sig, layout = support.structure[uid]
        db_name = getattr(row, "database", None) or "support"
        structure = (str(db_name), join_sig or "none", filter_sig or "none", layout or "default")
        sources = (
            frozenset(sources_by_uid[uid])
            if sources_by_uid is not None and uid in sources_by_uid
            else frozenset((row.root_sql_id or uid,))
        )
        samples.append(ProbeSample(
            uid=uid,
            structure=structure,
            features=row.aligned_feat_vec,
            true_log_card=row.true_log_card,
            price_log_card=float(predicted_log_by_uid[uid]),
            sources=sources,
        ))
    return samples


@torch.no_grad()
def diagnose_clusters_v2(
    records: Iterable[SubQueryRecord],
    predicted_log_by_uid: Mapping[str, float],
    activations_by_layer: Mapping[str, Mapping[str, object]] | None = None,
    *,
    layer_inputs_by_layer: Mapping[str, Mapping[str, object]] | None = None,
    bottlenecks: Sequence[str] = (),
    restore_predictions: RestorePredictions | None = None,
    alignment_layout_by_uid: Mapping[str, str] | None = None,
    sources_by_uid: Mapping[str, Iterable[str]] | None = None,
    probe_result: dict | None = None,
    run_tree_probe: bool = False,
    probe_config=None,
    min_control_coverage: float = 0.80,
    min_directional_coherence: float = 0.15,
    min_linear_recovery: float = 0.15,
    max_clean_anchor_drift: float = 0.35,
    shared_shift_layers: Sequence[str] = (),
    restore_shared_shift: RestorePredictions | None = None,
    allow_intermediate_probe: bool = True,
) -> tuple[ClusterDiagnosis, ...]:
    """Run the official three-tier honest diagnostic gate across sign/depth clusters."""
    from .predictability import ProbeConfig, predict_oof

    support = _SupportEvidence(tuple(records), predicted_log_by_uid, alignment_layout_by_uid)
    cfg = ProbeConfig() if probe_config is None else probe_config
    if probe_result is None and run_tree_probe:
        probe_result = predict_oof(_build_probe_samples(support, predicted_log_by_uid, sources_by_uid), cfg)

    clusters = defaultdict(list)
    for uid, row in support.records.items():
        error = support.error[uid]
        if abs(error) > 2.0:
            sign = "over_est" if error > 0 else "under_est"
            depth = "join3orless" if row.num_joins <= 3 else "join4plus"
            clusters[f"{sign}_{depth}"].append(uid)
    return tuple(
        _diagnose_three_tier(
            name, members, support, activations_by_layer, bottlenecks, restore_predictions,
            probe_result=probe_result,
            probe_config=cfg,
            layer_inputs_by_layer=layer_inputs_by_layer,
            min_control_coverage=min_control_coverage,
            min_directional_coherence=min_directional_coherence,
            min_linear_recovery=min_linear_recovery,
            max_clean_anchor_drift=max_clean_anchor_drift,
            shared_shift_layers=shared_shift_layers,
            restore_shared_shift=restore_shared_shift,
            allow_intermediate_probe=allow_intermediate_probe,
        )
        for name, members in sorted(clusters.items())
    )


@torch.no_grad()
def diagnose_cluster_v2(
    cluster_id: str,
    member_uids: Iterable[str],
    records: Iterable[SubQueryRecord],
    predicted_log_by_uid: Mapping[str, float],
    activations_by_layer: Mapping[str, Mapping[str, object]] | None = None,
    *,
    layer_inputs_by_layer: Mapping[str, Mapping[str, object]] | None = None,
    bottlenecks: Sequence[str] = (),
    restore_predictions: RestorePredictions | None = None,
    alignment_layout_by_uid: Mapping[str, str] | None = None,
    sources_by_uid: Mapping[str, Iterable[str]] | None = None,
    probe_result: dict | None = None,
    run_tree_probe: bool = False,
    probe_config=None,
    min_control_coverage: float = 0.80,
    min_directional_coherence: float = 0.15,
    min_linear_recovery: float = 0.15,
    max_clean_anchor_drift: float = 0.35,
    shared_shift_layers: Sequence[str] = (),
    restore_shared_shift: RestorePredictions | None = None,
    allow_intermediate_probe: bool = True,
) -> ClusterDiagnosis:
    """Run the official three-tier honest diagnostic gate on a single named cluster."""
    from .predictability import ProbeConfig, predict_oof

    support = _SupportEvidence(tuple(records), predicted_log_by_uid, alignment_layout_by_uid)
    members = tuple(sorted(member_uids))
    if not isinstance(cluster_id, str) or not cluster_id or len(set(members)) != len(members):
        raise ValueError("expected a named cluster of distinct support subqueries")
    if any(uid not in support.records for uid in members):
        raise ValueError("cluster members must come from the supplied support population")
    cfg = ProbeConfig() if probe_config is None else probe_config
    if probe_result is None and run_tree_probe:
        probe_result = predict_oof(_build_probe_samples(support, predicted_log_by_uid, sources_by_uid), cfg)
    return _diagnose_three_tier(
        cluster_id, members, support, activations_by_layer, bottlenecks, restore_predictions,
        probe_result=probe_result,
        probe_config=cfg,
        layer_inputs_by_layer=layer_inputs_by_layer,
        min_control_coverage=min_control_coverage,
        min_directional_coherence=min_directional_coherence,
        min_linear_recovery=min_linear_recovery,
        max_clean_anchor_drift=max_clean_anchor_drift,
        shared_shift_layers=shared_shift_layers,
        restore_shared_shift=restore_shared_shift,
        allow_intermediate_probe=allow_intermediate_probe,
    )


def _quantile_normalize_active(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove zero-variance dimensions and quantile-normalize active 1-D columns into [0, 1]."""
    mat = np.asarray(features, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((mat.shape[0] if mat.ndim == 2 else 0, 0), dtype=np.float64), np.zeros(0, dtype=bool)
    spans = mat.max(axis=0) - mat.min(axis=0)
    active = spans >= 1e-9
    if not active.any():
        return np.zeros((mat.shape[0], 0), dtype=np.float64), active
    act_mat = mat[:, active]
    n, d = act_mat.shape
    out = np.empty((n, d), dtype=np.float64)
    denom = float(max(1, n - 1))
    for j in range(d):
        col = act_mat[:, j]
        order = np.argsort(col, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        # Assign average rank to ties so identical literals receive identical quantile coordinates
        sorted_col = col[order]
        start = 0
        while start < n:
            end = start + 1
            while end < n and sorted_col[end] == sorted_col[start]:
                end += 1
            avg_rank = 0.5 * (start + end - 1) / denom
            ranks[order[start:end]] = avg_rank
            start = end
        out[:, j] = ranks
    return out, active


@torch.no_grad()
def evaluate_nonparametric_1d_probe(
    features: np.ndarray,
    true_log_cards: np.ndarray,
    base_log_preds: np.ndarray,
    parent_ids: Sequence[str],
    *,
    min_independent_parents: int = 30,
    go_threshold: float = 0.45,
    reject_threshold: float = 0.25,
    max_abs_err: float = 1.0,
    k_neighbors: int | None = None,
    ridge_alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
) -> dict:
    """Pure zero-gradient Leave-One-Parent-Out nonparametric 1-D predictability probe (Gate 1).

    Replaces gradient/tree probes with exact nonparametric local kernel / adaptive k-NN
    regression (plus closed-form active-feature ridge regression) on quantile-normalized
    active 1-D coordinates, strictly excluding all sibling subqueries sharing a parent ID.
    """
    feat_arr = np.asarray(features, dtype=np.float64)
    y_true = np.asarray(true_log_cards, dtype=np.float64)
    y_base = np.asarray(base_log_preds, dtype=np.float64)
    parents = np.asarray([str(p) for p in parent_ids], dtype=object)
    n = len(y_true)
    if feat_arr.ndim != 2 or feat_arr.shape[0] != n or len(y_base) != n or len(parents) != n:
        raise ValueError("features, true_log_cards, base_log_preds, and parent_ids must align")

    uniq_parents = sorted(set(parents.tolist()))
    n_parents = len(uniq_parents)
    base_mae_med = float(np.median(np.abs(y_base - y_true))) if n > 0 else 0.0

    if n_parents < int(min_independent_parents):
        return {
            "status": "INSUFFICIENT_DATA",
            "reason_code": "INSUFFICIENT_DATA",
            "n_samples": int(n),
            "n_independent_parents": int(n_parents),
            "min_independent_parents": int(min_independent_parents),
            "active_dim_count": 0,
            "e_base": base_mae_med,
            "e_1d": None,
            "R_1D": None,
            "best_estimator": None,
            "uses_backprop": False,
        }

    q_feat, active = _quantile_normalize_active(feat_arr)
    d_act = int(q_feat.shape[1])
    if d_act == 0:
        # Every 1-D coordinate is constant across >=30 independent parents: optimal 1-D predictor is median
        loo_const = np.empty(n, dtype=np.float64)
        for i in range(n):
            mask = parents != parents[i]
            loo_const[i] = float(np.median(y_true[mask])) if mask.any() else float(np.median(y_true))
        e_1d = float(np.median(np.abs(loo_const - y_true)))
        r_1d = float(1.0 - e_1d / max(1e-9, base_mae_med))
        status = "INPUT_FEATURE_BLINDSPOT" if r_1d <= reject_threshold else ("IDENTIFIABLE" if (r_1d >= go_threshold and e_1d <= max_abs_err) else "BORDERLINE")
        return {
            "status": status,
            "reason_code": "INPUT_FEATURE_BLINDSPOT" if status == "INPUT_FEATURE_BLINDSPOT" else status,
            "n_samples": int(n),
            "n_independent_parents": int(n_parents),
            "min_independent_parents": int(min_independent_parents),
            "active_dim_count": 0,
            "e_base": base_mae_med,
            "e_1d": e_1d,
            "R_1D": r_1d,
            "best_estimator": "constant_zero_active_dims",
            "uses_backprop": False,
        }

    # 1. Leave-One-Parent-Out adaptive k-NN + Gaussian Nadaraya-Watson kernel regression
    # Compute normalized RMS distance via BLAS (||a-b||^2 = ||a||^2 + ||b||^2 - 2 a b^T)
    # avoiding O(n^2 * d) 3D broadcast memory blowup on large pools.
    sq_norm = np.sum(q_feat * q_feat, axis=1, keepdims=True)
    sq_dists = np.maximum(0.0, sq_norm + sq_norm.T - 2.0 * (q_feat @ q_feat.T))
    dists = np.sqrt(sq_dists / float(d_act))  # normalized RMS distance in [0, 1]
    same_parent = parents[:, None] == parents[None, :]
    dists_masked = np.where(same_parent, np.inf, dists)

    k = int(k_neighbors) if k_neighbors is not None else max(5, min(15, int(round(math.sqrt(n)))))
    nw_pred = np.empty(n, dtype=np.float64)
    knn_pred = np.empty(n, dtype=np.float64)
    for i in range(n):
        row_d = dists_masked[i]
        finite_cnt = int(np.isfinite(row_d).sum())
        if finite_cnt == 0:
            nw_pred[i] = float(np.median(y_true))
            knn_pred[i] = nw_pred[i]
            continue
        k_eff = min(k, finite_cnt)
        part_idx = np.argpartition(row_d, k_eff - 1)[:k_eff]
        d_k = row_d[part_idx]
        y_k = y_true[part_idx]
        knn_pred[i] = float(np.mean(y_k))
        # Adaptive Gaussian kernel bandwidth = max(median neighbor distance, 0.05)
        bw = max(0.05, float(np.median(d_k)))
        w = np.exp(-0.5 * (d_k / bw) ** 2)
        w_sum = float(w.sum())
        nw_pred[i] = float(np.dot(w, y_k) / w_sum) if w_sum > 1e-12 else knn_pred[i]

    e_nw = float(np.median(np.abs(nw_pred - y_true)))
    e_knn = float(np.median(np.abs(knn_pred - y_true)))

    # 2. Auxiliary Leave-One-Parent-Group-Out closed-form Ridge on active quantile features
    # Group parents into 5 deterministic folds for O(d^3) closed-form OOF ridge
    n_folds = min(5, n_parents)
    parent_to_fold = {p: idx % n_folds for idx, p in enumerate(uniq_parents)}
    folds = np.asarray([parent_to_fold[p] for p in parents], dtype=np.int64)
    x_aug = np.hstack([np.ones((n, 1), dtype=np.float64), q_feat])
    d_aug = x_aug.shape[1]
    best_ridge_e = math.inf
    for alpha in ridge_alphas:
        pred_r = np.empty(n, dtype=np.float64)
        reg = np.eye(d_aug, dtype=np.float64) * float(alpha)
        reg[0, 0] = min(1e-4, float(alpha))
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            if not tr.any() or not va.any():
                continue
            w_r = np.linalg.solve(x_aug[tr].T @ x_aug[tr] + reg, x_aug[tr].T @ y_true[tr])
            pred_r[va] = x_aug[va] @ w_r
        err_r = float(np.median(np.abs(pred_r - y_true)))
        if err_r < best_ridge_e:
            best_ridge_e = err_r

    est_scores = {
        "nadaraya_watson_lopo": e_nw,
        "adaptive_knn_lopo": e_knn,
        "closed_form_ridge_lopo": best_ridge_e,
    }
    best_est = min(est_scores, key=lambda name: est_scores[name])
    e_1d = float(est_scores[best_est])
    r_1d = float(1.0 - e_1d / max(1e-9, base_mae_med))

    if r_1d <= reject_threshold:
        status = "INPUT_FEATURE_BLINDSPOT"
        reason = "INPUT_FEATURE_BLINDSPOT"
    elif r_1d >= go_threshold and e_1d <= max_abs_err:
        status = "IDENTIFIABLE"
        reason = "INPUT_IDENTIFIABLE"
    else:
        status = "BORDERLINE"
        reason = "INSUFFICIENT_PROBE_SIGNAL"

    return {
        "status": status,
        "reason_code": reason,
        "n_samples": int(n),
        "n_independent_parents": int(n_parents),
        "min_independent_parents": int(min_independent_parents),
        "active_dim_count": int(d_act),
        "e_base": base_mae_med,
        "e_1d": e_1d,
        "R_1D": r_1d,
        "best_estimator": best_est,
        "estimator_median_abs_errors": est_scores,
        "uses_backprop": False,
    }


@torch.no_grad()
def evaluate_tristate_dual_witness(
    features: np.ndarray,
    true_cards: np.ndarray,
    parent_ids: Sequence[str],
    *,
    radius: float = 0.05,
    conflict_log_gap: float = 2.0,
    min_card_floor: float = 10.0,
    min_clean_neighbors: int = 2,
) -> dict:
    """Tri-state active-dimension dual witness eliminating sparse-pool false zeros.

    Uses ``|ln(max(y1, 10)) - ln(max(y2, 10))| > 2.0`` to filter tiny-cardinality noise
    and separates every sample strictly into ``COLLIDING``, ``VERIFIED_CLEAN`` (>=2
    cross-source neighbors within ``radius`` without conflict), or ``LOW_COVERAGE``.
    """
    feat_arr = np.asarray(features, dtype=np.float64)
    cards = np.asarray(true_cards, dtype=np.float64)
    parents = np.asarray([str(p) for p in parent_ids], dtype=object)
    n = len(cards)
    if feat_arr.ndim != 2 or feat_arr.shape[0] != n or len(parents) != n:
        raise ValueError("features, true_cards, and parent_ids must align")
    if n == 0:
        return {
            "state": "LOW_COVERAGE",
            "n": 0,
            "colliding_count": 0,
            "verified_clean_count": 0,
            "low_coverage_count": 0,
            "colliding_frac": 0.0,
            "verified_clean_frac": 0.0,
            "low_coverage_frac": 1.0,
            "per_sample_states": [],
        }

    floored_logs = np.log(np.maximum(float(min_card_floor), np.maximum(0.0, cards)))
    spans = feat_arr.max(axis=0) - feat_arr.min(axis=0)
    active = spans >= 1e-6
    d_act = int(active.sum())
    normed = (
        (feat_arr[:, active] - feat_arr[:, active].min(axis=0)) / spans[active]
        if d_act > 0 else None
    )

    states: list[str] = []
    colliding = 0
    verified_clean = 0
    low_cov = 0
    # Chunked row evaluation avoids O(n^2 * d) memory allocation on large pools
    chunk = 256
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        if normed is not None:
            l1_blk = np.abs(normed[start:end, None, :] - normed[None, :, :]).mean(axis=2)
        else:
            l1_blk = np.zeros((end - start, n), dtype=np.float64)
        same_blk = parents[start:end, None] == parents[None, :]
        within_blk = (l1_blk < float(radius)) & (~same_blk)
        gap_blk = np.abs(floored_logs[start:end, None] - floored_logs[None, :]) > float(conflict_log_gap)
        has_conflict = (within_blk & gap_blk).any(axis=1)
        nbr_counts = within_blk.sum(axis=1)
        for j in range(end - start):
            if has_conflict[j]:
                states.append("COLLIDING")
                colliding += 1
            elif int(nbr_counts[j]) >= int(min_clean_neighbors):
                states.append("VERIFIED_CLEAN")
                verified_clean += 1
            else:
                states.append("LOW_COVERAGE")
                low_cov += 1

    col_frac = colliding / n
    clean_frac = verified_clean / n
    low_frac = low_cov / n
    if col_frac > 0.25:
        overall = "COLLIDING"
    elif clean_frac >= 0.30:
        overall = "VERIFIED_CLEAN"
    else:
        overall = "LOW_COVERAGE"

    return {
        "state": overall,
        "n": int(n),
        "active_dim_count": int(active.sum()),
        "colliding_count": int(colliding),
        "verified_clean_count": int(verified_clean),
        "low_coverage_count": int(low_cov),
        "colliding_frac": float(col_frac),
        "verified_clean_frac": float(clean_frac),
        "low_coverage_frac": float(low_frac),
        "per_sample_states": states,
    }


def extract_common_mode_stripped_directions(
    bad_activations: np.ndarray,
    clean_activations: np.ndarray,
    *,
    max_rank: int = 5,
) -> dict:
    """Strip the normal-set common-mode mean before SVD when extracting anomaly directions.

    Addresses representation collapse (e.g., PRICE ``blocks.4/5`` where raw top-5 energy
    is 0.999+ due to a shared mean offset) without centering the protection covariance ``C_0``.
    """
    bad = np.asarray(bad_activations, dtype=np.float64)
    clean = np.asarray(clean_activations, dtype=np.float64)
    if bad.ndim != 2 or clean.ndim != 2 or bad.shape[1] != clean.shape[1]:
        raise ValueError("bad_activations and clean_activations must be 2D matrices of matching width")
    if bad.shape[0] == 0:
        return {"effective_rank": 0, "E5": 0.0, "E10": 0.0, "directions": np.zeros((bad.shape[1], 0))}
    common_mean = clean.mean(axis=0, keepdims=True) if clean.shape[0] > 0 else bad.mean(axis=0, keepdims=True)
    stripped = bad - common_mean
    scale = float(np.max(np.abs(stripped)))
    if scale <= 1e-12:
        return {"effective_rank": 0, "E5": 0.0, "E10": 0.0, "directions": np.zeros((bad.shape[1], 0))}
    _, s, vh = np.linalg.svd(stripped / scale, full_matrices=False)
    energy = np.square(s)
    total = float(energy.sum())
    tol = float(s[0]) * max(stripped.shape) * float(np.finfo(np.float64).eps)
    eff_rank = int(np.count_nonzero(s > tol))
    k = min(int(max_rank), eff_rank, vh.shape[0])
    return {
        "effective_rank": eff_rank,
        "E5": float(energy[:5].sum() / total) if total > 0 else 0.0,
        "E10": float(energy[:10].sum() / total) if total > 0 else 0.0,
        "directions": vh[:k].T.copy(),
    }
