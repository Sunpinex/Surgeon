"""Float64 ridge regression with two-sided guards on linear predictions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import torch
from torch import Tensor


_FEASIBILITY_TOL = 1e-8
_MAX_ITERATIONS = 1024
_MAX_FACE_PASSES = 12
_FAST_FACE_PASSES = 3
_FAST_FACES_PER_PASS = 6


@dataclass(frozen=True)
class PredictionConstraintResult:
    coefficients: Tensor
    feasible: bool
    converged: bool
    iterations: int
    guard_max_violation: float
    unconstrained_guard_max_violation: float
    fallback_scale: float
    active_guards: int
    objective: float
    unconstrained_objective: float
    zero_objective: float
    repaired_zero_faces: int = 0


def _array(value, name, dimensions, *, device=None, finite=True):
    if isinstance(value, Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"{name} must contain real numbers")
        tensor = value.detach().to(device=device, dtype=torch.float64)
    else:
        array = np.asarray(value)
        if array.dtype.kind not in "fiu":
            raise ValueError(f"{name} must contain real numbers")
        tensor = torch.as_tensor(np.array(array, dtype=np.float64, copy=True, order="C"), device=device)
    if tensor.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if finite and not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


def _fit_system(features, targets, ridge):
    # H = AᵀA + λI. A thin QR confines the dense solve to span(Aᵀ).
    span, upper = torch.linalg.qr(features.mT, mode="reduced")
    system = upper @ upper.mT
    system.diagonal().add_(ridge)
    factor, info = torch.linalg.cholesky_ex(system)
    if info.item() != 0 or not torch.isfinite(factor).all():
        raise ValueError("the regularized edit system is not numerically positive definite")
    optimum = span @ torch.cholesky_solve((upper @ targets)[:, None], factor)[:, 0]
    return optimum, span, factor


def _violation(predicted, lower, upper):
    if not predicted.numel():
        return 0.0
    return float(torch.maximum(lower - predicted, predicted - upper).clamp_min(0).max())


def _objective(features, targets, ridge, coefficients):
    residual = features @ coefficients - targets
    result = float(0.5 * (residual.square().sum() + ridge * coefficients.square().sum()))
    if not math.isfinite(result):
        raise ValueError("the regularized objective exceeds the finite float64 range")
    return result


def _without_equalities(features, guards, lower, upper):
    exact = (lower == 0) & (upper == 0)
    if not exact.any():
        return features, guards, lower, upper, None
    _, singular, right = torch.linalg.svd(guards[exact], full_matrices=False)
    cutoff = singular[0] * max(guards.shape) * torch.finfo(guards.dtype).eps
    directions = right[singular > cutoff].mT
    if directions.shape[1]:
        features = features - (features @ directions) @ directions.mT
        guards = guards - (guards @ directions) @ directions.mT
    return features, guards[~exact], lower[~exact], upper[~exact], directions


def _proximal_update(value, lower, upper, step):
    return (value - step * upper).clamp_min(0) + (value - step * lower).clamp_max(0)


def _dual_weights(gram, center, lower, upper, scale):
    # Solve the two-sided dual with one signed multiplier per guard. The
    # nonsmooth term is the support function of its prediction interval.
    step = 1.0 / float(gram.abs().sum(dim=1).max())
    weights = torch.zeros_like(center)
    extrapolated = weights
    momentum = 1.0
    converged = False
    for iteration in range(1, _MAX_ITERATIONS + 1):
        gradient = gram @ extrapolated - center
        revised = _proximal_update(extrapolated - step * gradient, lower, upper, step)
        next_momentum = (1 + math.sqrt(1 + 4 * momentum * momentum)) / 2
        extrapolated = revised + ((momentum - 1) / next_momentum) * (revised - weights)
        weights, momentum = revised, next_momentum
        if iteration % 16 == 0:
            predicted = center - gram @ weights
            fixed = _proximal_update(weights + step * predicted, lower, upper, step)
            violation = torch.maximum(lower - predicted, predicted - upper).clamp_min(0) * scale
            if float(violation.max()) <= _FEASIBILITY_TOL and float((fixed - weights).abs().max()) <= 1e-9:
                converged = True
                break

    # The dual often exposes a small active set before full convergence.
    # Solve its exact equalities and accept the polish only if it meets KKT.
    active = weights.abs() > 1e-9
    if not converged and active.any():
        signs = weights[active].sign()
        block = gram[active][:, active]
        target = torch.where(signs > 0, upper[active], lower[active])
        corrected = torch.linalg.pinv(block, hermitian=True) @ (center[active] - target)
        if torch.isfinite(corrected).all() and (corrected * signs >= -1e-9).all():
            polished = torch.zeros_like(weights)
            polished[active] = corrected
            predicted = center - gram @ polished
            violation = torch.maximum(lower - predicted, predicted - upper).clamp_min(0) * scale
            equality_error = ((predicted[active] - target) * scale[active]).abs()
            if float(violation.max()) <= _FEASIBILITY_TOL and float(equality_error.max()) <= _FEASIBILITY_TOL:
                weights, converged = polished, True
    return weights, iteration, converged


def _repair_zero_faces(gram, center, weights, lower, upper, scale):
    """Project onto violated zero faces in the ridge Hessian metric."""
    original = center - gram @ weights
    predicted = original
    active = torch.zeros_like(weights, dtype=torch.bool)
    repaired = weights
    for _ in range(_MAX_FACE_PASSES):
        actual = predicted * scale
        violated = (((upper == 0) & (actual > _FEASIBILITY_TOL))
                    | ((lower == 0) & (actual < -_FEASIBILITY_TOL)))
        added = violated & ~active
        if not added.any():
            break
        active |= added
        block = gram[active][:, active]
        correction = torch.linalg.pinv(block, hermitian=True) @ original[active]
        if not torch.isfinite(correction).all():
            break
        repaired = weights.clone()
        repaired[active] += correction
        predicted = center - gram @ repaired
    return repaired, int(active.sum()) if repaired is not weights else 0


def _verified_coefficients(coefficients, guards, lower, upper):
    predicted = guards @ coefficients
    if not torch.isfinite(predicted).all() or not torch.isfinite(coefficients).all():
        return torch.zeros_like(coefficients), 0.0, 0.0
    violation = _violation(predicted, lower, upper)
    if violation <= _FEASIBILITY_TOL:
        return coefficients, 1.0, violation

    # Moving toward zero cannot enlarge a violation of an interval that
    # contains zero. Sub-tolerance roundoff need not block this move.
    over = predicted - upper > _FEASIBILITY_TOL
    under = lower - predicted > _FEASIBILITY_TOL
    caps = torch.cat((upper[over] / predicted[over], lower[under] / predicted[under]))
    scale = float(caps.min().clamp(0., 1.)) * (1.0 - 8.0 * torch.finfo(coefficients.dtype).eps)
    coefficients = scale * coefficients
    violation = _violation(guards @ coefficients, lower, upper)
    if violation <= _FEASIBILITY_TOL:
        return coefficients, scale, violation
    return torch.zeros_like(coefficients), 0.0, 0.0


@torch.no_grad()
def solve_prediction_constraints(
    features, desired, guard_features, lower, upper, *, ridge: float,
) -> PredictionConstraintResult:
    """Minimize ½(||Ax-y||²+ridge·||x||²) under lower <= Gx <= upper.

    A and G hold feature rows, y holds one desired scalar per edit, and the
    bounds hold one value per guard. Every interval must include zero and can
    be one-sided using infinity. The returned feasible coefficients are
    checked on the original guard rows to an absolute tolerance of 1e-8.
    Zero-face repair and ray scaling preserve the intervals. They can
    produce feasible approximations when the dual solver has not converged.
    """
    features = _array(features, "edit features", 2)
    device = features.device
    desired = _array(desired, "desired shifts", 1, device=device)
    guards = _array(guard_features, "guard features", 2, device=device)
    lower = _array(lower, "lower bounds", 1, device=device, finite=False)
    upper = _array(upper, "upper bounds", 1, device=device, finite=False)
    n, width = features.shape
    if not n or not width or desired.shape != (n,) or guards.shape[1] != width:
        raise ValueError("edit and guard feature widths and target count must agree")
    if lower.shape != upper.shape or lower.shape != (len(guards),):
        raise ValueError("expected one lower and upper bound per guard")
    if not (lower <= 0).all() or not (upper >= 0).all():
        raise ValueError("every guard interval must include zero")
    if isinstance(ridge, bool) or not isinstance(ridge, Real) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be a finite positive scalar")

    optimum, span, factor = _fit_system(features, desired, ridge)
    zero_objective = _objective(features, desired, ridge, torch.zeros_like(optimum))
    unconstrained_objective = _objective(features, desired, ridge, optimum)
    initial_violation = _violation(guards @ optimum, lower, upper)
    iterations, converged, repaired_faces = 0, True, 0
    if initial_violation > _FEASIBILITY_TOL:
        edit, guarded, lo, hi, equalities = _without_equalities(features, guards, lower, upper)
        if edit is not features:
            optimum, span, factor = _fit_system(edit, desired, ridge)
        bounded = (torch.isfinite(lo) | torch.isfinite(hi)) & (guarded != 0).any(dim=1)
        guarded, lo, hi = guarded[bounded], lo[bounded], hi[bounded]
        if _violation(guarded @ optimum, lo, hi) > _FEASIBILITY_TOL:
            along = guarded @ span
            perpendicular = guarded - along @ span.mT
            solved = torch.cholesky_solve(along.mT, factor)
            gram = (perpendicular @ perpendicular.mT) / ridge + along @ solved
            scale = gram.diagonal().sqrt()
            if not torch.isfinite(gram).all() or not (scale > 0).all():
                raise ValueError("the guard system is outside the finite float64 range")
            gram = (gram / scale[:, None]) / scale[None, :]
            gram = (gram + gram.mT) * 0.5
            center = (guarded @ optimum) / scale
            normalized_lower, normalized_upper = lo / scale, hi / scale
            weights, iterations, converged = _dual_weights(gram, center, normalized_lower, normalized_upper, scale)
            if not converged:
                weights, repaired_faces = _repair_zero_faces(gram, center, weights, lo, hi, scale)
            weights = weights / scale
            optimum = optimum - (perpendicular.mT @ weights) / ridge - span @ (solved @ weights)
        if equalities is not None:
            optimum = optimum - equalities @ (equalities.mT @ optimum)

    coefficients, fallback_scale, violation = _verified_coefficients(optimum, guards, lower, upper)
    objective = _objective(features, desired, ridge, coefficients)
    if objective > zero_objective:
        coefficients, fallback_scale, violation, objective = torch.zeros_like(coefficients), 0.0, 0.0, zero_objective
    predicted = guards @ coefficients
    active = ((predicted - lower).abs() <= _FEASIBILITY_TOL) | ((predicted - upper).abs() <= _FEASIBILITY_TOL)
    return PredictionConstraintResult(coefficients, violation <= _FEASIBILITY_TOL, converged and fallback_scale == 1.0,
                                      iterations, violation, initial_violation, fallback_scale, int(active.sum()),
                                      objective, unconstrained_objective, zero_objective, repaired_faces)


def _row_products(keys, directions):
    return (directions[:, :, None] * keys[:, None, :]).flatten(1)


def _product_gram(keys, directions, other_keys, other_directions):
    return (keys @ other_keys.mT) * (directions @ other_directions.mT)


def _face_factor(matrix, ridge):
    matrix = (matrix + matrix.mT) * 0.5
    matrix.diagonal().add_(ridge)
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info.item() != 0:
        return None
    return factor


def _face_ray(coords, guards, lower, upper):
    predictions = guards @ coords
    # Keep numerical headroom for the last independent feasibility check.
    slack = _FEASIBILITY_TOL * 0.5
    infinity = torch.inf
    caps = torch.minimum(torch.where(predictions > 0, (upper + slack) / predictions, infinity),
                         torch.where(predictions < 0, (lower - slack) / predictions, infinity))
    scale = float(caps.min().clamp(0.0, 1.0)) if len(caps) else 1.0
    return coords * scale, scale, caps, predictions


@torch.no_grad()
def solve_fast_prediction_constraints(edit_keys, edit_dirs, desired, guard_keys, guard_dirs, lower, upper,
                                      *, ridge: float) -> PredictionConstraintResult:
    """Find a checked feasible edit using the separable feature geometry.

    The feature row for key k and sensitivity s is s ⊗ k. The Gram product
    therefore factors into two smaller dot products. Protect zero-boundary
    faces first, then solve a bounded number of small equality systems for
    the most restrictive remaining guards. Each proposal is checked on the
    complete original feature rows. The returned edit is a feasible
    approximation and the objective is never worse than the no-edit value.
    """
    keys = _array(edit_keys, "edit keys", 2)
    opts = {"device": keys.device}
    dirs = _array(edit_dirs, "edit sensitivities", 2, **opts)
    target = _array(desired, "desired shifts", 1, **opts)
    gkeys = _array(guard_keys, "guard keys", 2, **opts)
    gdirs = _array(guard_dirs, "guard sensitivities", 2, **opts)
    lower = _array(lower, "lower bounds", 1, finite=False, **opts)
    upper = _array(upper, "upper bounds", 1, finite=False, **opts)
    if (not keys.numel() or not dirs.numel() or len(keys) != len(dirs) or target.shape != (len(keys),)
            or len(gkeys) != len(gdirs) or keys.shape[1] != gkeys.shape[1] or dirs.shape[1] != gdirs.shape[1]):
        raise ValueError("key and sensitivity factors must match their target or guard rows")
    if lower.shape != upper.shape or lower.shape != (len(gkeys),):
        raise ValueError("expected one lower and upper bound per guard")
    if not (lower <= 0).all() or not (upper >= 0).all():
        raise ValueError("every guard interval must include zero")
    if isinstance(ridge, bool) or not isinstance(ridge, Real) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be a finite positive scalar")
    edits, guards = _row_products(keys, dirs), _row_products(gkeys, gdirs)
    zero = keys.new_zeros(edits.shape[1])
    zero_objective = _objective(edits, target, ridge, zero)
    protected = ((lower.abs() <= _FEASIBILITY_TOL) | (upper.abs() <= _FEASIBILITY_TOL)) & (guards != 0).any(1)
    indices = torch.where(protected)[0]
    protected_rows = guards[indices]
    protected_keys, protected_dirs = gkeys[indices], gdirs[indices]
    k, d = torch.cat((keys, protected_keys)), torch.cat((dirs, protected_dirs))
    joint = _product_gram(k, d, k, d)
    count = len(keys)
    aa, az, zz = joint[:count, :count], joint[:count, count:], joint[count:, count:]
    factor = _face_factor(aa, ridge)
    if factor is None:
        raise ValueError("the regularized edit system is not numerically positive definite")
    unguarded = (edits.mT @ torch.cholesky_solve(target[:, None], factor)).squeeze(1)
    unguarded_predictions = guards @ unguarded
    initial = _violation(unguarded_predictions, lower, upper)
    objective0 = _objective(edits, target, ridge, unguarded)
    if initial <= _FEASIBILITY_TOL and objective0 <= zero_objective:
        active = (((unguarded_predictions - lower).abs() <= _FEASIBILITY_TOL)
                  | ((unguarded_predictions - upper).abs() <= _FEASIBILITY_TOL))
        return PredictionConstraintResult(unguarded, True, True, 0, initial, initial, 1.0, int(active.sum()),
                                          objective0, objective0, zero_objective)
    best = zero
    best_score, best_scale, best_violation = zero_objective, 0.0, 0.0
    if len(indices):
        zfactor = _face_factor(zz, float(zz.diagonal().max()) * 2e-15)
        if zfactor is None:
            zfactor = _face_factor(zz, float(zz.diagonal().max()) * 1e-12)
        if zfactor is None:
            return PredictionConstraintResult(zero, True, False, 0, 0.0, initial, 0.0, 0,
                                              zero_objective, objective0, zero_objective)
        zproject = torch.cholesky_solve(az.mT, zfactor)
        restricted = _face_factor(aa - az @ zproject, ridge)
        if restricted is None:
            return PredictionConstraintResult(zero, True, False, 0, 0.0, initial, 0.0, 0,
                                              zero_objective, objective0, zero_objective)
        fit = torch.cholesky_solve(target[:, None], restricted)
        center = (edits.mT @ fit - protected_rows.mT @ (zproject @ fit)).squeeze(1)
    else:
        restricted = factor
        center = unguarded

    available = ~protected
    selected = indices[:0]
    boundary = lower[:0]
    proposal = center
    for iteration in range(_FAST_FACE_PASSES + 1):
        if len(indices):
            residue = torch.cholesky_solve((protected_rows @ proposal)[:, None], zfactor)
            proposal = proposal - (protected_rows.mT @ residue).squeeze(1)
        # Compare the selected solutions using the original objective and bounds.
        coords, scale, caps, predicted = _face_ray(proposal, guards, lower, upper)
        violation = _violation(guards @ coords, lower, upper)
        if violation <= _FEASIBILITY_TOL and torch.isfinite(coords).all():
            objective = _objective(edits, target, ridge, coords)
            if objective < best_score:
                best, best_score, best_scale, best_violation = coords, objective, scale, violation
        if iteration == _FAST_FACE_PASSES or not len(guards):
            break
        values, next_faces = torch.topk(caps.masked_fill(~available, torch.inf),
                                        min(_FAST_FACES_PER_PASS, len(guards)), largest=False, sorted=False)
        next_faces = next_faces[values < 0.95]
        if not len(next_faces):
            break
        available[next_faces] = False
        selected = torch.cat((selected, next_faces))
        bounds = torch.where(predicted[next_faces] > 0, upper[next_faces], lower[next_faces])
        boundary = torch.cat((boundary, 0.9 * bounds))
        ck, cd = gkeys[selected], gdirs[selected]
        ac = _product_gram(keys, dirs, ck, cd)
        cc = _product_gram(ck, cd, ck, cd)
        if len(indices):
            zc = _product_gram(protected_keys, protected_dirs, ck, cd)
            zmap = torch.cholesky_solve(zc, zfactor)
            ac = ac - az @ zmap
            cc = cc - zc.mT @ zmap
        mapped = torch.cholesky_solve(ac, restricted)
        system = (cc - ac.mT @ mapped) / ridge
        small = _face_factor(system, float(system.diagonal().abs().max()) * 2e-12)
        if small is None:
            break
        multiplier = torch.cholesky_solve((guards[selected] @ center - boundary)[:, None], small)
        correction = guards[selected].mT @ multiplier - edits.mT @ (mapped @ multiplier)
        if len(indices):
            correction = correction - protected_rows.mT @ ((zmap - zproject @ mapped) @ multiplier)
        proposal = center - correction.squeeze(1) / ridge

    predicted = guards @ best
    active = ((predicted - lower).abs() <= _FEASIBILITY_TOL) | ((predicted - upper).abs() <= _FEASIBILITY_TOL)
    return PredictionConstraintResult(best, True, False, iteration, best_violation, initial, best_scale,
                                      int(active.sum()), best_score, objective0, zero_objective)
