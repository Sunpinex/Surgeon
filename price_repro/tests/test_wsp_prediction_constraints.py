from itertools import combinations, product

import numpy as np
import pytest
import torch

from wsp_card.core import prediction_constraints as constraints
from wsp_card.core.prediction_constraints import solve_prediction_constraints


def _direct_optimum(edit, desired, guards, lower, upper, ridge):
    """Enumerate small, independent active sets for a NumPy reference solution."""
    H = edit.T @ edit + ridge * np.eye(edit.shape[1])
    solution = np.linalg.solve(H, edit.T @ desired)
    solutions = []
    for count in range(min(guards.shape) + 1):
        for rows in combinations(range(len(guards)), count):
            active = guards[list(rows)]
            inverse_columns = np.linalg.solve(H, active.T)
            for signs in product((-1, 1), repeat=count):
                boundary = np.asarray([upper[row] if sign == 1 else lower[row] for row, sign in zip(rows, signs)])
                try:
                    weights = np.linalg.solve(active @ inverse_columns, active @ solution - boundary)
                except np.linalg.LinAlgError:
                    continue
                if np.min(weights * signs, initial=0) < -1e-10:
                    continue
                coefficients = solution - inverse_columns @ weights
                predicted = guards @ coefficients
                if (predicted >= lower - 1e-10).all() and (predicted <= upper + 1e-10).all():
                    score = np.linalg.norm(edit @ coefficients - desired)**2 + ridge*np.linalg.norm(coefficients)**2
                    solutions.append((score, coefficients))
    return min(solutions, key=lambda pair: pair[0])[1]


def test_unconstrained_result_is_float64_and_forward_only_with_empty_guard_set():
    A = torch.tensor([[1., 0., 2.], [0., 3., -1.]], requires_grad=True)
    y = torch.tensor([2., -4.], requires_grad=True)
    with torch.enable_grad():
        result = solve_prediction_constraints(A, y, torch.empty(0, 3), [], [], ridge=0.5)
    A = A.detach().double()
    expected = torch.linalg.solve(A.mT @ A + 0.5 * torch.eye(3), A.mT @ y.detach().double())
    torch.testing.assert_close(result.coefficients, expected)
    assert not result.coefficients.requires_grad
    assert result.feasible and result.converged and result.iterations == 0
    assert result.guard_max_violation == 0 and result.fallback_scale == 1


def test_both_bound_orientations_and_one_sided_infinite_endpoints():
    result = solve_prediction_constraints(np.eye(2), [3, -4], np.eye(2),
                                          [-np.inf, -1], [1, np.inf], ridge=1)
    torch.testing.assert_close(result.coefficients, torch.tensor([1., -1.], dtype=torch.float64))
    assert result.feasible and result.converged and result.active_guards == 2
    assert result.unconstrained_guard_max_violation == pytest.approx(1.0)
    assert result.unconstrained_objective < result.objective < result.zero_objective


def test_rank_deficient_exact_zero_guards_preserve_the_remaining_edit_directions():
    result = solve_prediction_constraints([[1, 0], [0, 1]], [3, -1], [[1, 1], [2, 2], [0, 0], [1, 0]],
                                          [0, 0, -1, -2], [0, 0, 1, 0.4], ridge=1.)
    torch.testing.assert_close(result.coefficients, torch.tensor([0.4, -0.4], dtype=torch.float64))
    assert result.feasible and result.converged and result.fallback_scale == 1.0
    assert result.guard_max_violation < 1e-10


@pytest.mark.parametrize('seed', (4, 6, 8, 12, 21))
def test_coupled_guards_match_the_small_exact_active_set_solution(seed):
    rng = np.random.default_rng(seed)
    edit, guards = rng.normal(size=(4, 3)), rng.normal(size=(5, 3))
    desired = rng.normal(size=4) * 4
    lower, upper = -rng.uniform(0.1, 0.7, size=5), rng.uniform(0.1, 0.7, size=5)
    expected = _direct_optimum(edit, desired, guards, lower, upper, ridge=0.3)
    result = solve_prediction_constraints(edit, desired, guards, lower, upper, ridge=0.3)
    np.testing.assert_allclose(result.coefficients.numpy(), expected, rtol=2e-7, atol=2e-7)
    assert result.feasible and result.converged and result.guard_max_violation <= 1e-8


def test_conflicting_nonzero_directions_yield_the_known_feasible_zero():
    result = solve_prediction_constraints([[1.]], [4.], [[1.], [1.]], [0., -2.], [3., 0.], ridge=0.1)
    assert result.feasible and result.active_guards == 2
    torch.testing.assert_close(result.coefficients, torch.zeros(1, dtype=torch.float64), atol=1e-8, rtol=0.)
    assert result.objective == pytest.approx(result.zero_objective)


def test_zero_face_backup_accumulates_newly_violated_faces_and_keeps_a_nonzero_edit(monkeypatch):
    def unfinished(gram, center, lower, upper, scale):
        return torch.zeros_like(center), 1, False

    monkeypatch.setattr(constraints, '_dual_weights', unfinished)
    guards = np.array([[1., 0., 0.], [-2., 1., 0.], [0., 0., 1.]])
    lower, upper = np.full(3, -np.inf), np.array([0., 0., 0.7])
    result = solve_prediction_constraints(np.eye(3), [4., 4., 4.], guards, lower, upper, ridge=1.)
    assert result.feasible and not result.converged and result.repaired_zero_faces == 2
    assert 0 < result.fallback_scale < 1 and result.objective < result.zero_objective
    torch.testing.assert_close(result.coefficients, torch.tensor([0., 0., 0.7], dtype=torch.float64))


def test_sub_tolerance_zero_face_roundoff_does_not_zero_the_safe_ray():
    identity = torch.eye(2, dtype=torch.float64)
    lower = torch.tensor([-torch.inf, -torch.inf], dtype=torch.float64)
    upper = torch.tensor([0., 1.], dtype=torch.float64)
    coefficients, scale, violation = constraints._verified_coefficients(
        torch.tensor([1e-9, 2.], dtype=torch.float64), identity, lower, upper,
    )
    assert scale == pytest.approx(0.5)
    assert 0 < violation < 1e-8
    torch.testing.assert_close(coefficients, torch.tensor([5e-10, 1.], dtype=torch.float64))


def test_input_validation_requires_zero_feasible_intervals_and_matching_shapes():
    with pytest.raises(ValueError, match='interval must include zero'):
        solve_prediction_constraints([[1., 0.]], [1.], [[1., 0.]], [0.05], [1.], ridge=1.)
    with pytest.raises(ValueError, match='interval must include zero'):
        solve_prediction_constraints([[1., 0.]], [1.], [[1., 0.]], [np.nan], [1.], ridge=1.)
    with pytest.raises(ValueError, match='finite positive'):
        solve_prediction_constraints([[1., 0.]], [1.], [[1., 0.]], [-1.], [1.], ridge=0.)
