import numpy as np
import pytest
import torch

from wsp_card.core.nullspace_ops import (
    ablation_delta,
    finite_difference_residual,
    kv_delta,
    soft_nullspace,
    uncentered_covariance,
)


def test_uncentered_golden_mean_direction_is_protected_without_gradients():
    keys = torch.tensor([[2., 2., 2.], [0., 0., 0.]], requires_grad=True)
    with torch.enable_grad():
        covariance = uncentered_covariance(keys)
        projection = soft_nullspace(covariance, 1.)
    torch.testing.assert_close(covariance, torch.diag(torch.tensor([4., 0.], dtype=torch.float64)))
    torch.testing.assert_close(projection, torch.diag(torch.tensor([0.2, 1.], dtype=torch.float64)))
    assert not covariance.requires_grad and not projection.requires_grad
    assert keys.grad is None
    assert torch.linalg.vector_norm(projection @ keys.detach().double().mean(dim=1)) == pytest.approx(0.4)


def test_ablation_uses_orthonormal_output_directions_and_protected_input_axes():
    weight = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, requires_grad=True)
    direction = torch.tensor([[0.], [1.]])
    projector = torch.diag(torch.tensor([0.2, 1.], dtype=torch.float64))
    result = ablation_delta(weight, direction, projector, alpha=0.5)
    torch.testing.assert_close(result, torch.tensor([[0., 0.], [-0.3, -2.]], dtype=torch.float64))
    assert not result.requires_grad and weight.grad is None
    torch.testing.assert_close(weight, torch.tensor([[1., 2.], [3., 4.]]))
    with pytest.raises(ValueError, match="orthonormal"):
        ablation_delta(weight, torch.ones((2, 1)), projector, alpha=0.5)


@pytest.mark.parametrize("width,samples", [(5, 2), (2, 5), (3, 3)])
def test_injection_matches_literal_formula_in_primal_and_dual_spaces(width, samples):
    random = torch.Generator().manual_seed(16)
    keys = torch.randn(width, samples, dtype=torch.float64, generator=random, requires_grad=True)
    golden = torch.randn(width, 4, dtype=torch.float64, generator=random)
    residual = torch.randn(3, samples, dtype=torch.float64, generator=random)
    projector = soft_nullspace(uncentered_covariance(golden), 0.7)
    with torch.no_grad():
        lhs = projector @ keys @ keys.mT @ projector + 0.2 * torch.eye(width, dtype=torch.float64)
        expected = residual @ keys.mT @ projector @ torch.linalg.solve(lhs, projector)
    result = kv_delta(keys, residual, projector, mu=0.2)
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
    assert result.shape == (3, width) and not result.requires_grad and keys.grad is None


def test_one_batched_forward_recovers_the_minimum_norm_linear_residual():
    activations = torch.tensor([[3., 4., 1.], [2., 1., 4.]], requires_grad=True)
    directions = torch.eye(3)[:, :2]
    shift = torch.tensor([10., 4.], requires_grad=True)
    multipliers = torch.tensor([[3., 4., 5.], [-1., 0., 2.]], dtype=torch.float64)
    calls = []

    def tail(rows, sources):
        assert not torch.is_grad_enabled() and not rows.requires_grad
        calls.append((rows, sources))
        return (rows * multipliers[sources]).sum(dim=-1).cpu().numpy()

    with torch.enable_grad():
        result = finite_difference_residual(activations, directions, shift, tail)
    assert len(calls) == 1
    assert calls[0][1].tolist() == [0, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    torch.testing.assert_close(calls[0][0][4:6], activations.detach().double())
    assert result.step_size == pytest.approx(0.01 * np.sqrt((activations.detach().numpy() ** 2).mean()))
    assert result.valid_samples.tolist() == [True, True]
    assert result.valid_directions.all()
    expected = torch.tensor([[1.2, -4.], [1.6, 0.], [0., 0.]], dtype=torch.float64)
    torch.testing.assert_close(result.residual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close((result.residual.mT * multipliers).sum(dim=1), shift.detach().double())
    assert not result.residual.requires_grad


def test_curved_directions_are_masked_and_rankless_samples_stay_zero():
    activations = torch.tensor([[0., 2.], [0., 1.]])

    def tail(rows, sources):
        return (rows[:, 0].clamp(min=0.) + 2 * rows[:, 1]).masked_fill(sources == 1, 0.)

    result = finite_difference_residual(activations, torch.eye(2), torch.tensor([4., 3.]), tail)
    assert result.curvature[0, 0] > 0.25
    assert result.valid_directions.tolist() == [[False, True], [True, True]]
    assert result.valid_samples.tolist() == [True, False]
    torch.testing.assert_close(result.residual, torch.tensor([[0., 0.], [2., 0.]], dtype=torch.float64))

    zero = finite_difference_residual(torch.zeros(2, 2), torch.eye(2), torch.ones(2),
                                      lambda *_: pytest.fail("zero RMS must skip forward probing"))
    assert zero.step_size == 0 and not zero.valid_samples.any() and not zero.valid_directions.any()
    assert not zero.residual.any()


def test_python_float_tail_preserves_precision_before_differencing():
    def tail(rows, _):
        return (1e9 + rows[:, 0]).tolist()

    result = finite_difference_residual(torch.ones(1, 1), torch.eye(1), torch.tensor([0.5]), tail)
    assert result.valid_samples.tolist() == [True]
    torch.testing.assert_close(result.residual, torch.tensor([[0.5]], dtype=torch.float64), atol=3e-6, rtol=0.)


def test_operators_refuse_invalid_shapes_bounds_and_nonfinite_scores():
    with pytest.raises(ValueError, match="must be finite"):
        uncentered_covariance(torch.tensor([[float("nan")]]))
    with pytest.raises(ValueError, match="lambda must be positive"):
        soft_nullspace(torch.eye(2), 0.)
    with pytest.raises(ValueError, match="square and symmetric"):
        soft_nullspace(torch.tensor([[1., 3.], [0., 1.]]), 1.)
    with pytest.raises(ValueError, match="same sample count"):
        kv_delta(torch.ones(2, 3), torch.ones(1, 2), torch.eye(2), 1.)
    with pytest.raises(ValueError, match="one real floating-point score per probe row"):
        finite_difference_residual(torch.ones(2, 2), torch.eye(2), torch.ones(2), lambda *_: torch.zeros(2))
    with pytest.raises(ValueError, match="tail scores must be finite"):
        finite_difference_residual(torch.ones(2, 2), torch.eye(2), torch.ones(2),
                                   lambda rows, _: torch.full((len(rows),), float("inf")))
