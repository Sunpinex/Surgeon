"""Full-radius collision evidence with fixed input scales and source provenance."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from numbers import Real

import numpy as np


def _structure(value):
    if (not isinstance(value, tuple) or len(value) != 4
            or any(not isinstance(part, str) or not part for part in value)):
        raise ValueError("structure must contain database, join signature, filter signature and layout")
    return value


def _positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _immutable_array(value, dimensions, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != dimensions or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite {dimensions}-dimensional array")
    # A bytes owner also prevents callers from re-enabling the writeable flag.
    return np.frombuffer(array.astype("<f8").tobytes(), dtype="<f8").reshape(array.shape)


@dataclass(frozen=True, eq=False)
class CollisionSample:
    uid: str
    structure: tuple[str, str, str, str]
    features: np.ndarray = field(repr=False)
    true_log_card: float
    sources: frozenset[str] | None = None

    def __post_init__(self):
        if not isinstance(self.uid, str) or not self.uid:
            raise ValueError("sample uid must be a nonempty string")
        _structure(self.structure)
        object.__setattr__(self, "features", _immutable_array(self.features, 1, "features"))
        if (isinstance(self.true_log_card, bool) or not isinstance(self.true_log_card, Real)
                or not math.isfinite(self.true_log_card) or self.true_log_card < 0):
            raise ValueError("true_log_card must be a finite nonnegative natural logarithm")
        object.__setattr__(self, "true_log_card", float(self.true_log_card))
        if self.sources is not None:
            if isinstance(self.sources, str):
                raise ValueError("sources must be a collection of source identities")
            sources = frozenset(self.sources)
            if any(not isinstance(source, str) or not source for source in sources):
                raise ValueError("source identities must be nonempty strings")
            object.__setattr__(self, "sources", sources or None)


@dataclass(frozen=True, eq=False)
class FrozenCollisionScale:
    structure: tuple[str, str, str, str]
    minimum: np.ndarray = field(repr=False)
    maximum: np.ndarray = field(repr=False)
    reference_rows: int
    min_range: float = 1e-6

    def __post_init__(self):
        _structure(self.structure)
        minimum = _immutable_array(self.minimum, 1, "minimum")
        maximum = _immutable_array(self.maximum, 1, "maximum")
        if minimum.shape != maximum.shape or np.any(maximum < minimum):
            raise ValueError("reference bounds must have equal widths and ordered values")
        if not np.isfinite(maximum - minimum).all():
            raise ValueError("reference ranges must be finite")
        if type(self.reference_rows) is not int or self.reference_rows < 1:
            raise ValueError("reference_rows must be a positive integer")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "min_range", _positive(self.min_range, "min_range"))

    @property
    def active(self) -> np.ndarray:
        return self.maximum - self.minimum >= self.min_range

    def as_dict(self) -> dict:
        """Return a portable descriptor; labels and truth never enter the scale."""
        return {
            "structure": list(self.structure), "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(), "reference_rows": self.reference_rows,
            "min_range": self.min_range,
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(payload.encode()).hexdigest()


def fit_collision_scale(structure, reference_features, *, min_range=1e-6) -> FrozenCollisionScale:
    """Fit per-coordinate ranges from a designated, label-free reference matrix.

    Reuse the returned scale for separate batches and their union. Active coordinates
    are frozen by reference range. Active-coordinate extrapolation is measured without
    clipping and reported; new variation in an inactive coordinate is unresolved.
    """
    features = _immutable_array(reference_features, 2, "reference_features")
    return FrozenCollisionScale(
        structure, features.min(axis=0), features.max(axis=0), len(features), min_range,
    )


@dataclass(frozen=True)
class RadiusNeighbor:
    uid: str
    sources: frozenset[str]
    distance: float
    raw_distance: float
    normalized_distance: float
    true_log_gap: float
    conflict: bool


@dataclass(frozen=True)
class CollisionAssessment:
    target_uid: str
    status: str
    reason: str
    collision: bool | None
    scale_fingerprint: str
    radius: float
    normalization: str
    truth_gap: float
    neighbors: tuple[RadiusNeighbor, ...] = ()
    independent_witnesses: tuple[str, ...] = ()
    unresolved_uids: tuple[str, ...] = ()
    outside_reference_range_uids: tuple[str, ...] = ()
    excluded_same_source: int = 0
    incompatible_candidates: int = 0
    evidence_only: bool = False
    truth_floor: float = 1.0
    independent_neighbors: tuple[str, ...] = ()
    coverage_sufficient: bool = False


def _new_inactive_variation(features, scale):
    inactive = ~scale.active
    extended = np.maximum(scale.maximum, features) - np.minimum(scale.minimum, features)
    return bool(np.any(extended[inactive] >= scale.min_range))


def _independent_pair(neighbors, *, conflicts_only=True):
    by_sources = {}
    for neighbor in neighbors:
        if not conflicts_only or neighbor.conflict:
            by_sources.setdefault(neighbor.sources, neighbor)
    conflicts = list(by_sources.values())
    for index, first in enumerate(conflicts):
        for second in conflicts[index + 1:]:
            if first.sources.isdisjoint(second.sources):
                return first.uid, second.uid
    return ()


def assess_full_radius(
    target: CollisionSample, candidates: Iterable[CollisionSample], scale: FrozenCollisionScale,
    *, radius: float, normalization: str = "range", truth_gap: float = 2.0,
    evidence_only: bool = False, truth_floor: float = 1.0,
) -> CollisionAssessment:
    """Find two conflicting neighbors with pairwise-disjoint provenance sets.

    Membership requires distance strictly below radius and truth gap strictly above
    truth_gap. Candidates are compared within the exact four-part structure only.
    Missing provenance and newly active coordinates produce unresolved evidence.
    A positive assessment requires two verified independent witnesses even when other
    candidates are unresolved. A negative assessment describes this supplied population.
    In evidence-only mode, two independent in-radius neighbors are required before
    reporting that no conflict pair was found. These neighbors may agree in truth.
    truth_floor applies to log-cardinality gaps, leaving distance and provenance intact.
    """
    radius = _positive(radius, "radius")
    truth_gap = _positive(truth_gap, "truth_gap")
    truth_floor = _positive(truth_floor, "truth_floor")
    if truth_floor < 1:
        raise ValueError("truth_floor must be at least one")
    if type(evidence_only) is not bool:
        raise ValueError("evidence_only must be a bool")
    if normalization not in {"raw", "range"}:
        raise ValueError("normalization must be 'raw' or 'range'")
    common = dict(target_uid=target.uid, scale_fingerprint=scale.fingerprint,
                  radius=radius, normalization=normalization, truth_gap=truth_gap,
                  evidence_only=evidence_only, truth_floor=truth_floor)
    if target.structure != scale.structure:
        return CollisionAssessment(**common, status="INSUFFICIENT_EVIDENCE",
                                   reason="SCALE_NOT_APPLICABLE", collision=None)
    if target.features.shape != scale.minimum.shape:
        raise ValueError("target feature width differs from the frozen layout")
    if not target.sources:
        return CollisionAssessment(**common, status="INSUFFICIENT_EVIDENCE",
                                   reason="MISSING_TARGET_SOURCES", collision=None,
                                   unresolved_uids=(target.uid,))
    if _new_inactive_variation(target.features, scale):
        return CollisionAssessment(**common, status="INSUFFICIENT_EVIDENCE",
                                   reason="NEW_INACTIVE_VARIATION", collision=None,
                                   unresolved_uids=(target.uid,))

    active = scale.active
    ranges = (scale.maximum - scale.minimum)[active]
    neighbors, unresolved, outside = [], [], set()
    if np.any((target.features < scale.minimum) | (target.features > scale.maximum)):
        outside.add(target.uid)
    excluded = incompatible = 0
    log_floor = math.log(truth_floor)
    target_truth = max(target.true_log_card, log_floor)
    seen = set()
    for candidate in candidates:
        if candidate.uid in seen:
            raise ValueError("duplicate candidate uid")
        seen.add(candidate.uid)
        if candidate.uid == target.uid:
            if (candidate.structure != target.structure or candidate.sources != target.sources
                    or candidate.true_log_card != target.true_log_card
                    or not np.array_equal(candidate.features, target.features)):
                raise ValueError("target uid aliases a different sample")
            continue
        if candidate.structure != scale.structure:
            incompatible += 1
            continue
        if candidate.features.shape != scale.minimum.shape:
            raise ValueError("candidate feature width differs from the frozen layout")
        if candidate.sources and not target.sources.isdisjoint(candidate.sources):
            excluded += 1
            continue
        delta = np.abs(candidate.features[active] - target.features[active])
        raw = float(delta.max()) if delta.size else 0.0
        normalized = float((delta / ranges).max()) if delta.size else 0.0
        if not math.isfinite(raw) or not math.isfinite(normalized):
            raise ValueError("pair distances exceed the finite numeric range")
        distance = normalized if normalization == "range" else raw
        if np.any((candidate.features < scale.minimum) | (candidate.features > scale.maximum)):
            outside.add(candidate.uid)
        if distance >= radius:
            continue
        if not candidate.sources or _new_inactive_variation(candidate.features, scale):
            unresolved.append(candidate.uid)
            continue
        gap = abs(max(candidate.true_log_card, log_floor) - target_truth)
        neighbors.append(RadiusNeighbor(candidate.uid, candidate.sources, distance, raw,
                                        normalized, gap, gap > truth_gap))
    neighbors.sort(key=lambda neighbor: (neighbor.distance, neighbor.uid))
    witnesses = _independent_pair(neighbors)
    independent_neighbors = _independent_pair(neighbors, conflicts_only=False)
    if witnesses:
        status, reason, collision = "COLLISION", "TWO_INDEPENDENT_CONFLICTS", True
    elif unresolved:
        status, reason, collision = "INSUFFICIENT_EVIDENCE", "UNRESOLVED_NEIGHBORS", None
    elif not neighbors:
        status, reason, collision = "INSUFFICIENT_EVIDENCE", "EMPTY_RADIUS", None
    elif evidence_only and not independent_neighbors:
        status, reason, collision = ("INSUFFICIENT_EVIDENCE",
                                     "FEWER_THAN_TWO_INDEPENDENT_NEIGHBORS", None)
    else:
        status, reason, collision = "NO_COLLISION", "FEWER_THAN_TWO_INDEPENDENT_CONFLICTS", False
    return CollisionAssessment(
        **common, status=status, reason=reason, collision=collision,
        neighbors=tuple(neighbors), independent_witnesses=witnesses,
        unresolved_uids=tuple(sorted(unresolved)), outside_reference_range_uids=tuple(sorted(outside)),
        excluded_same_source=excluded, incompatible_candidates=incompatible,
        independent_neighbors=independent_neighbors, coverage_sufficient=bool(independent_neighbors),
    )
