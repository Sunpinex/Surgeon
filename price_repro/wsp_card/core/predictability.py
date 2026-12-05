"""Source-isolated prediction probes for the information in PRICE inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from numbers import Real

import numpy as np
import torch


def _json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _finite(value, name, *, minimum=0.0):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < minimum):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return float(value)


@dataclass(frozen=True, eq=False)
class ProbeSample:
    uid: str
    structure: tuple[str, str, str, str]
    features: np.ndarray = field(repr=False)
    true_log_card: float
    price_log_card: float
    sources: frozenset[str] | None = None

    def __post_init__(self):
        if not isinstance(self.uid, str) or not self.uid:
            raise ValueError("sample uid must be a nonempty string")
        if (not isinstance(self.structure, tuple) or len(self.structure) != 4
                or any(not isinstance(item, str) or not item for item in self.structure)):
            raise ValueError("structure must contain database, join graph, filter columns and layout")
        values = np.asarray(self.features, dtype="<f8")
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("features must be a nonempty finite vector")
        object.__setattr__(self, "features", np.frombuffer(values.tobytes(), dtype="<f8"))
        for name in ("true_log_card", "price_log_card"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if self.sources is not None:
            if isinstance(self.sources, str):
                raise ValueError("sources must be a collection of source identities")
            sources = frozenset(self.sources)
            if any(not isinstance(item, str) or not item for item in sources):
                raise ValueError("source identities must be nonempty strings")
            object.__setattr__(self, "sources", sources or None)


@dataclass(frozen=True)
class ProbeConfig:
    n_splits: int = 5
    min_train_samples: int = 40
    min_train_groups: int = 4
    min_range: float = 1e-6
    go_threshold: float = 0.50
    reject_threshold: float = 0.10
    denominator_epsilon: float = 1e-8
    min_price_error: float = 0.30
    seed: int = 20261205

    def __post_init__(self):
        if type(self.n_splits) is not int or self.n_splits != 5:
            raise ValueError("the registered probe uses five folds")
        for name in ("min_train_samples", "min_train_groups"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("min_range", "denominator_epsilon"):
            if _finite(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("go_threshold", "reject_threshold", "min_price_error"):
            _finite(getattr(self, name), name)
        if not self.reject_threshold < self.go_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= reject < go <= 1")
        if self.min_price_error <= self.denominator_epsilon:
            raise ValueError("the baseline accuracy threshold must exceed its zero tolerance")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")

    @property
    def model_parameters(self):
        return {
            "loss": "absolute_error", "learning_rate": 0.05, "max_iter": 200,
            "max_leaf_nodes": 15, "min_samples_leaf": 20,
            "l2_regularization": 1.0, "max_bins": 255,
            "early_stopping": False, "random_state": self.seed,
        }

    def as_dict(self):
        return {
            **asdict(self), "model": "HistGradientBoostingRegressor",
            "model_parameters": self.model_parameters, "threads": 1,
            "split": "GroupKFold over source-overlap components within each layout",
            "target": "log(max(1, true_cardinality))",
        }

    @property
    def fingerprint(self):
        return _json_hash(self.as_dict())


def _components(rows):
    """Join overlapping source sets, including transitive overlaps."""
    parent = {}
    rank = {}

    def find(value):
        parent.setdefault(value, value)
        rank.setdefault(value, 0)
        root = value
        while parent[root] != root:
            root = parent[root]
        while parent[value] != value:
            next_value = parent[value]
            parent[value] = root
            value = next_value
        return root

    def union(left, right):
        left, right = find(left), find(right)
        if left == right:
            return
        if rank[left] < rank[right]:
            left, right = right, left
        parent[right] = left
        if rank[left] == rank[right]:
            rank[left] += 1

    for row in rows:
        values = sorted(row.sources)
        for value in values:
            find(value)
            union(values[0], value)
    members = defaultdict(list)
    for source in parent:
        members[find(source)].append(source)
    identities = {root: _json_hash(sorted(values)) for root, values in members.items()}
    return [identities[find(min(row.sources))] for row in rows]


def _input_fingerprint(rows):
    digest = sha256()
    for row in rows:
        metadata = [row.uid, row.structure, row.true_log_card, row.price_log_card,
                    sorted(row.sources) if row.sources else None, len(row.features)]
        digest.update(json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode())
        digest.update(b"\0")
        digest.update(row.features.tobytes())
    return digest.hexdigest()


def _unknown(row, layout_id, reason):
    return {
        "status": "INSUFFICIENT_EVIDENCE", "reason": reason, "prediction": None,
        "true_log_card": row.true_log_card, "price_log_card": row.price_log_card,
        "layout_id": layout_id, "fold": None, "source_component": None,
        "outside_training_range": None, "new_inactive_variation": None,
    }


@torch.no_grad()
def predict_oof(samples: Iterable[ProbeSample], config: ProbeConfig = ProbeConfig()) -> dict:
    """Predict each query from other source components in its own input layout.

    Missing sources and inadequate training folds remain explicit unscored rows.
    PRICE predictions, identities and sources never enter the feature matrix.
    """
    if not isinstance(config, ProbeConfig):
        raise ValueError("config must be a ProbeConfig")
    rows = list(samples)
    if any(not isinstance(row, ProbeSample) for row in rows):
        raise ValueError("samples must contain ProbeSample objects")
    rows.sort(key=lambda row: row.uid)
    if len({row.uid for row in rows}) != len(rows):
        raise ValueError("duplicate query uid")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.structure].append(row)
    result = {
        "schema": 1, "config": config.as_dict(), "config_fingerprint": config.fingerprint,
        "input_fingerprint": _input_fingerprint(rows), "n": len(rows),
        "rows_by_uid": {}, "layouts": {}, "scored": 0, "unknown": 0, "unknown_by_reason": {},
    }
    if not rows:
        return result
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    from threadpoolctl import threadpool_limits

    for structure, layout_rows in sorted(grouped.items()):
        layout_id = _json_hash(structure)
        if len({len(row.features) for row in layout_rows}) != 1:
            raise ValueError("rows in one layout must have equal feature widths")
        valid = [row for row in layout_rows if row.sources]
        metadata = {
            "structure": list(structure), "rows": len(layout_rows),
            "known_source_rows": len(valid), "dimensions": len(layout_rows[0].features),
            "source_groups": 0, "folds": [],
        }
        result["layouts"][layout_id] = metadata
        for row in layout_rows:
            result["rows_by_uid"][row.uid] = _unknown(row, layout_id, "MISSING_SOURCES")
        if not valid:
            continue
        groups = np.asarray(_components(valid))
        metadata["source_groups"] = len(set(groups))
        for row, group in zip(valid, groups, strict=True):
            record = _unknown(row, layout_id, "INSUFFICIENT_SOURCE_GROUPS")
            record["source_component"] = str(group)
            result["rows_by_uid"][row.uid] = record
        if metadata["source_groups"] < config.n_splits:
            continue
        matrix = np.stack([row.features for row in valid])
        truth = np.asarray([row.true_log_card for row in valid])
        splitter = GroupKFold(n_splits=config.n_splits)
        for fold, (train, test) in enumerate(splitter.split(matrix, truth, groups)):
            train_sources = set().union(*(valid[index].sources for index in train))
            test_sources = set().union(*(valid[index].sources for index in test))
            if train_sources & test_sources:
                raise RuntimeError("source overlap remained across a probe fold")
            entry = {
                "fold": fold, "train_rows": len(train), "test_rows": len(test),
                "train_groups": len(set(groups[train])), "test_groups": len(set(groups[test])),
                "train_uids": [valid[index].uid for index in train],
                "test_uids": [valid[index].uid for index in test], "source_overlap_count": 0,
            }
            metadata["folds"].append(entry)
            reason = None
            if len(train) < config.min_train_samples:
                reason = "INSUFFICIENT_TRAINING_ROWS"
            elif entry["train_groups"] < config.min_train_groups:
                reason = "INSUFFICIENT_TRAINING_GROUPS"
            for index in test:
                result["rows_by_uid"][valid[index].uid]["fold"] = fold
            if reason:
                entry.update(status="INSUFFICIENT_EVIDENCE", reason=reason)
                for index in test:
                    result["rows_by_uid"][valid[index].uid]["reason"] = reason
                continue
            train_matrix = matrix[train]
            minimum, maximum = train_matrix.min(axis=0), train_matrix.max(axis=0)
            active = maximum - minimum >= config.min_range
            entry["active_indices"] = np.flatnonzero(active).tolist()
            entry["training_minimum"] = minimum.tolist()
            entry["training_maximum"] = maximum.tolist()
            if not active.any():
                entry.update(status="INSUFFICIENT_EVIDENCE", reason="NO_ACTIVE_FEATURES")
                for index in test:
                    result["rows_by_uid"][valid[index].uid]["reason"] = "NO_ACTIVE_FEATURES"
                continue
            test_matrix = matrix[test]
            outside = np.any((test_matrix < minimum) | (test_matrix > maximum), axis=1)
            extended = np.maximum(maximum, test_matrix) - np.minimum(minimum, test_matrix)
            new_variation = np.any(extended[:, ~active] >= config.min_range, axis=1)
            entry["outside_training_range_rows"] = int(outside.sum())
            entry["new_inactive_variation_rows"] = int(new_variation.sum())
            model = HistGradientBoostingRegressor(**config.model_parameters)
            try:
                with threadpool_limits(limits=1):
                    model.fit(train_matrix[:, active], truth[train])
                    predictions = np.asarray(model.predict(test_matrix[:, active]), dtype=float)
                if predictions.shape != (len(test),) or not np.isfinite(predictions).all():
                    raise ValueError("probe predictions must be finite and match the test fold")
            except Exception as error:
                entry.update(status="INSUFFICIENT_EVIDENCE", reason="MODEL_FIT_FAILED",
                             error_type=type(error).__name__)
                for index in test:
                    result["rows_by_uid"][valid[index].uid]["reason"] = "MODEL_FIT_FAILED"
                continue
            entry.update(status="PREDICTED", reason="SOURCE_ISOLATED_PREDICTION")
            for position, (index, prediction) in enumerate(zip(test, predictions, strict=True)):
                result["rows_by_uid"][valid[index].uid].update(
                    status="PREDICTED", reason="SOURCE_ISOLATED_PREDICTION",
                    prediction=float(prediction), outside_training_range=bool(outside[position]),
                    new_inactive_variation=bool(new_variation[position]),
                )
    result["scored"] = sum(row["prediction"] is not None for row in result["rows_by_uid"].values())
    result["unknown"] = result["n"] - result["scored"]
    result["unknown_by_reason"] = dict(sorted(Counter(
        row["reason"] for row in result["rows_by_uid"].values() if row["prediction"] is None).items()))
    return result


def _error_summary(rows, config):
    if not rows:
        return {"n": 0, "baseline_median_absolute_error": None,
                "probe_median_absolute_error": None, "ratio": None}
    baseline = float(np.median([abs(row["price_log_card"] - row["true_log_card"]) for row in rows]))
    probe = float(np.median([abs(row["prediction"] - row["true_log_card"]) for row in rows]))
    return {
        "n": len(rows), "baseline_median_absolute_error": baseline,
        "probe_median_absolute_error": probe,
        "ratio": None if baseline <= config.denominator_epsilon else 1 - probe / baseline,
    }


def assess_cohort(result: dict, target_uids: Sequence[str], config: ProbeConfig = ProbeConfig()) -> dict:
    """Score a fixed cohort without silently dropping unpredicted targets.

    Low recovery is a property of this registered probe, not proof of information
    loss. The existing concentration and causal checks remain separate.
    """
    if not isinstance(config, ProbeConfig) or result.get("config_fingerprint") != config.fingerprint:
        raise ValueError("cohort scoring must use the prediction configuration")
    targets = list(target_uids)
    if any(not isinstance(uid, str) or not uid for uid in targets):
        raise ValueError("target identities must be nonempty strings")
    if len(set(targets)) != len(targets):
        raise ValueError("duplicate target uid")
    rows = result["rows_by_uid"]
    predicted = []
    unknown = []
    reasons = Counter()
    for uid in targets:
        row = rows.get(uid)
        prediction = None if row is None else row.get("prediction")
        if (row is not None and row.get("status") == "PREDICTED"
                and isinstance(prediction, Real) and not isinstance(prediction, bool)
                and math.isfinite(prediction)):
            predicted.append(row)
        else:
            unknown.append(uid)
            reasons["MISSING_PREDICTION_ROW" if row is None else row.get("reason", "MISSING_PREDICTION")] += 1
    answer = {
        "config_fingerprint": config.fingerprint, "n": len(targets), "scored": len(predicted),
        "unknown": len(unknown), "unknown_uids": unknown,
        "unknown_by_reason": dict(sorted(reasons.items())),
        "status": "INSUFFICIENT_EVIDENCE", "reason": "INCOMPLETE_OUT_OF_FOLD_COVERAGE",
        "ratio": None, "baseline_median_absolute_error": None,
        "probe_median_absolute_error": None,
        "descriptive_scored_subset": _error_summary(predicted, config),
        "decision_scope": "registered probe recovery; concentration and causal checks remain required",
    }
    if not targets:
        answer["reason"] = "EMPTY_COHORT"
        return answer
    if unknown:
        if all(uid in rows for uid in targets):
            answer["baseline_median_absolute_error"] = float(np.median([
                abs(rows[uid]["price_log_card"] - rows[uid]["true_log_card"]) for uid in targets]))
        return answer
    summary = answer["descriptive_scored_subset"]
    answer.update({key: summary[key] for key in (
        "ratio", "baseline_median_absolute_error", "probe_median_absolute_error")})
    baseline = answer["baseline_median_absolute_error"]
    if baseline <= config.denominator_epsilon:
        answer["reason"] = "BASELINE_ERROR_INSUFFICIENT"
    elif baseline <= config.min_price_error:
        answer["reason"] = "BASELINE_ALREADY_ACCURATE"
    elif answer["ratio"] >= config.go_threshold:
        answer.update(status="GO", reason="PROBE_RECOVERED_ERROR")
    elif answer["ratio"] <= config.reject_threshold:
        answer.update(status="REJECT", reason="PROBE_DID_NOT_RECOVER")
    else:
        answer["reason"] = "INTERMEDIATE_PROBE_RECOVERY"
    return answer
