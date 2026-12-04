"""Forward-only float64 solvers for static weight-space surgery."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class FiniteDifferenceResult:
    residual: Tensor
    valid_samples: Tensor
    valid_directions: Tensor
    curvature: Tensor
    slopes: Tensor
    step_size: float


def _finite(tensor: Tensor, name: str) -> Tensor:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


def _matrix(value: Tensor, name: str, *, device=None) -> Tensor:
    if not isinstance(value, Tensor) or not value.is_floating_point() or value.ndim != 2 or value.numel() == 0:
        raise ValueError(f"{name} must be a nonempty real floating-point matrix")
    return _finite(value.detach().to(dtype=torch.float64, device=device), name)


def _real(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar")
    if value < 0 or positive and value == 0:
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _symmetric(value: Tensor, name: str, *, width: int | None = None, device=None) -> Tensor:
    value = _matrix(value, name, device=device)
    if width is not None and value.shape != (width, width):
        raise ValueError(f"{name} must have shape ({width}, {width})")
    if value.shape[0] != value.shape[1] or not torch.allclose(value, value.mT, atol=1e-10, rtol=1e-7):
        raise ValueError(f"{name} must be square and symmetric")
    return (value + value.mT) * 0.5


def _directions(value: Tensor, width: int, device: torch.device) -> Tensor:
    value = _matrix(value, "directions", device=device)
    if value.shape[0] != width or value.shape[1] > width:
        raise ValueError("directions must have shape (output features, rank) with rank <= output features")
    identity = torch.eye(value.shape[1], dtype=value.dtype, device=value.device)
    if not torch.allclose(value.mT @ value, identity, atol=1e-6, rtol=1e-6):
        raise ValueError("direction columns must be orthonormal")
    return value


def _solve_positive(matrix: Tensor, rhs: Tensor, name: str) -> Tensor:
    factor, info = torch.linalg.cholesky_ex(_finite(matrix, name))
    if info.item() != 0:
        raise ValueError(f"{name} must be positive definite")
    return _finite(torch.cholesky_solve(rhs, factor), f"{name} solution")


@torch.no_grad()
def uncentered_covariance(K0: Tensor) -> Tensor:
    """Compute K0 K0ᵀ / n for Golden keys stored as [input features, samples]."""
    keys = _matrix(K0, "Golden keys")
    return _finite((keys @ keys.mT) / keys.shape[1], "uncentered covariance")


@torch.no_grad()
def soft_nullspace(C0: Tensor, lam: float) -> Tensor:
    """Compute λ(C0 + λI)⁻¹ from the uncentered Golden covariance."""
    covariance = _symmetric(C0, "Golden covariance")
    lam = _real(lam, "lambda", positive=True)
    identity = torch.eye(covariance.shape[0], dtype=covariance.dtype, device=covariance.device)
    projection = _solve_positive(covariance + lam * identity, lam * identity, "regularized Golden covariance")
    return (projection + projection.mT) * 0.5


@torch.no_grad()
def ablation_delta(W: Tensor, directions: Tensor, P: Tensor, alpha: float) -> Tensor:
    """Cut the supplied output directions through the protected input space."""
    weight = _matrix(W, "layer weight")
    basis = _directions(directions, weight.shape[0], weight.device)
    projection = _symmetric(P, "nullspace projection", width=weight.shape[1], device=weight.device)
    alpha = _real(alpha, "alpha")
    return _finite(-alpha * (basis @ ((basis.mT @ weight) @ projection)), "ablation delta")


@torch.no_grad()
def kv_delta(K1: Tensor, R: Tensor, P: Tensor, mu: float) -> Tensor:
    """Solve the regularized WSP injection for column keys and output residuals."""
    keys = _matrix(K1, "edit keys")
    residual = _matrix(R, "edit residuals", device=keys.device)
    projection = _symmetric(P, "nullspace projection", width=keys.shape[0], device=keys.device)
    if keys.shape[1] != residual.shape[1]:
        raise ValueError("edit keys and residuals need the same sample count")
    mu = _real(mu, "mu", positive=True)
    projected = _finite(projection @ keys, "projected edit keys")
    width, samples = projected.shape

    # The two ridge systems are algebraically equivalent. Use the smaller one.
    if samples < width:
        identity = torch.eye(samples, dtype=keys.dtype, device=keys.device)
        solved = _solve_positive(projected.mT @ projected + mu * identity,
                                 projected.mT @ projection, "dual edit ridge system")
        delta = residual @ solved
    else:
        identity = torch.eye(width, dtype=keys.dtype, device=keys.device)
        solved = _solve_positive(projected @ projected.mT + mu * identity, projection, "edit ridge system")
        delta = (residual @ projected.mT) @ solved
    return _finite(delta, "injection delta")


@torch.no_grad()
def finite_difference_residual(
    activations: Tensor,
    directions: Tensor,
    desired_output_delta: Tensor,
    tail: Callable[[Tensor, Tensor], object],
    *,
    curvature_limit: float = 0.25,
    slope_floor: float = 1e-8,
) -> FiniteDifferenceResult:
    """Recover the minimum-norm residual in orthonormal directions using one forward call.

    Activations are [samples, output features]; directions are [output features,
    rank]. ``tail(rows, source_indices)`` returns one scalar per row. Rows are
    all negative probes, then centers, then positive probes. Probes are in
    sample-major and direction-minor order, and source indices bind each probe
    to its corresponding model input. A model adapter may cast these float64
    rows to its inference dtype. The scores and desired shifts use the same
    output coordinate. Returned residual columns align with input samples.
    """
    activations = _matrix(activations, "layer activations")
    samples, width = activations.shape
    directions = _directions(directions, width, activations.device)
    rank = directions.shape[1]
    if (not isinstance(desired_output_delta, Tensor) or not desired_output_delta.is_floating_point()
            or desired_output_delta.shape != (samples,)):
        raise ValueError("desired shifts must contain one real floating-point value per sample")
    desired = _finite(desired_output_delta.detach().to(activations), "desired shifts")
    curvature_limit = _real(curvature_limit, "curvature limit")
    slope_floor = _real(slope_floor, "minimum usable slope", positive=True)
    if not callable(tail):
        raise ValueError("tail must be a callable forward pass")

    peak = activations.abs().max()
    scaled = activations / peak.clamp_min(torch.finfo(activations.dtype).tiny)
    step = ((0.01 * peak) * (torch.linalg.vector_norm(scaled) / math.sqrt(activations.numel()))).item()
    if step == 0:
        zero = activations.new_zeros((samples, rank))
        return FiniteDifferenceResult(activations.new_zeros((width, samples)),
                                      torch.zeros(samples, dtype=torch.bool, device=activations.device),
                                      zero.bool(), zero, zero, 0.0)

    offsets = step * directions.mT
    centers = activations[:, None, :]
    probes = _finite(torch.cat(((centers - offsets).flatten(0, 1), activations,
                               (centers + offsets).flatten(0, 1))), "finite-difference probes")
    indexes = torch.arange(samples, device=activations.device)
    expanded = indexes.repeat_interleave(rank)
    raw_scores = tail(probes, torch.cat((expanded, indexes, expanded)))
    if not isinstance(raw_scores, Tensor):
        array = np.asarray(raw_scores)
        if array.dtype.kind != "f":
            raise ValueError("tail must return one real floating-point score per probe row")
        raw_scores = torch.as_tensor(np.ascontiguousarray(array, dtype=np.float64), device=activations.device)
    if raw_scores.shape != (samples * (2 * rank + 1),) or not raw_scores.is_floating_point():
        raise ValueError("tail must return one real floating-point score per probe row")
    scores = _finite(raw_scores.detach().to(activations), "tail scores")
    minus, center, plus = scores.split((samples * rank, samples, samples * rank))
    minus, center, plus = minus.reshape(samples, rank), center[:, None], plus.reshape(samples, rank)
    difference = _finite(plus - minus, "two-sided score difference")
    curvature = _finite(((plus - center) + (minus - center)).abs() / (difference.abs() + 1e-6), "curvature")
    slopes = _finite(difference / (2 * step), "finite-difference slopes")
    valid_directions = curvature <= curvature_limit
    retained_slopes = slopes.masked_fill(~valid_directions, 0)
    slope_norms = _finite(torch.linalg.vector_norm(retained_slopes, dim=1), "slope norms")
    valid_samples = slope_norms > slope_floor
    normalizer = slope_norms.clamp_min(slope_floor)
    coefficients = (retained_slopes / normalizer[:, None]) * ((desired / normalizer)[:, None])
    coefficients.masked_fill_(~valid_samples[:, None], 0)
    residual = _finite(directions @ coefficients.mT, "recovered residuals")
    return FiniteDifferenceResult(residual, valid_samples, valid_directions, curvature, slopes, step)
