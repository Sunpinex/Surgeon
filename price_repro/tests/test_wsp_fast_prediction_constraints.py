import numpy as np
import pytest
import torch

from wsp_card.core.prediction_constraints import solve_fast_prediction_constraints


def _dense_rows(keys, directions):
    width = keys.shape[1] * directions.shape[1]
    return np.array([np.kron(direction, key) for key, direction in zip(keys, directions, strict=True)]).reshape(-1, width)


def test_unconstrained_separable_result_matches_dense_ridge_without_gradients():
    keys = np.array([[1., 2., 0.], [0., -1., 3.]])
    directions = np.array([[1., -2.], [3., 1.]])
    desired = np.array([2., -4.])
    ridge = 0.5
    with torch.enable_grad():
        result = solve_fast_prediction_constraints(
            torch.tensor(keys, requires_grad=True), torch.tensor(directions, requires_grad=True), desired,
            np.empty((0, 3)), np.empty((0, 2)), [], [], ridge=ridge,
        )
    dense = _dense_rows(keys, directions)
    expected = np.linalg.solve(dense.T @ dense + ridge * np.eye(dense.shape[1]), dense.T @ desired)
    np.testing.assert_allclose(result.coefficients.numpy(), expected, rtol=1e-10, atol=1e-12)
    assert result.coefficients.dtype == torch.float64
    assert not result.coefficients.requires_grad
    assert result.feasible and result.converged and result.iterations == 0
    assert result.objective < result.zero_objective


def test_dependent_exact_faces_and_one_sided_bounds_are_checked_on_dense_rows():
    keys = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    directions = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    desired = np.array([3., 2., -4., -4.])
    guard_keys = np.vstack((keys, 2 * keys[0], [0., 0.]))
    guard_directions = np.vstack((directions, directions[0], [0., 1.]))
    lower = np.array([0., -np.inf, -0.7, 0., 0., -np.inf])
    upper = np.array([0., 0.4, np.inf, np.inf, 0., np.inf])
    ridge = 1.
    result = solve_fast_prediction_constraints(keys, directions, desired, guard_keys, guard_directions,
                                               lower, upper, ridge=ridge)
    actual = result.coefficients.numpy()
    prediction = _dense_rows(guard_keys, guard_directions) @ actual
    residual = _dense_rows(keys, directions) @ actual - desired
    violation = max(0., np.maximum(lower - prediction, prediction - upper).max())
    objective = 0.5 * (residual @ residual + ridge * (actual @ actual))
    assert result.feasible and not result.converged
    assert violation <= 1e-8
    assert result.guard_max_violation == pytest.approx(violation, abs=1e-12)
    assert result.objective == pytest.approx(objective)
    assert result.unconstrained_objective < objective < result.zero_objective
    assert abs(actual[0]) <= 1e-8
    assert 0. < actual[1] <= 0.4 + 1e-8
    assert -0.7 - 1e-8 <= actual[2] < 0.
    assert abs(actual[3]) <= 1e-8


def test_conflicting_one_sided_faces_return_the_no_edit_solution():
    result = solve_fast_prediction_constraints([[1.]], [[1.]], [4.], [[1.], [2.]], [[1.], [1.]],
                                               [0., -np.inf], [np.inf, 0.], ridge=0.1)
    assert result.feasible
    assert result.guard_max_violation == 0.
    assert result.fallback_scale == 0.
    assert result.objective == result.zero_objective == 8.
    torch.testing.assert_close(result.coefficients, torch.zeros(1, dtype=torch.float64), rtol=0., atol=0.)


@pytest.mark.parametrize(("lower", "upper"), [([0.05], [1.]), ([-1.], [-0.05]), ([np.nan], [1.])])
def test_invalid_intervals_fail_closed(lower, upper):
    with pytest.raises(ValueError, match="interval must include zero"):
        solve_fast_prediction_constraints([[1.]], [[1.]], [1.], [[1.]], [[1.]], lower, upper, ridge=1.)


def test_factor_width_and_ridge_are_validated():
    with pytest.raises(ValueError, match="factors must match"):
        solve_fast_prediction_constraints([[1.]], [[1.]], [1.], [[1., 0.]], [[1.]], [-1.], [1.], ridge=1.)
    with pytest.raises(ValueError, match="finite positive"):
        solve_fast_prediction_constraints([[1.]], [[1.]], [1.], [[1.]], [[1.]], [-1.], [1.], ridge=0.)
