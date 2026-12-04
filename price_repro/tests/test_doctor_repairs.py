import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from cardest_doctor.framework.adapter_base import TorchAdapter
from cardest_doctor.framework.repairs import build_candidate
from cardest_doctor.framework.repairs.l1_weight_surgery import L1CaptureCache, build_l1, capture
from cardest_doctor.framework.repairs.ops import clamp_activation, validate_patch


@dataclass(frozen=True)
class Row:
    x: tuple
    cardinality: float


class LinearAdapter(TorchAdapter):
    capabilities = TorchAdapter.capabilities + ("cartesian",)
    residual_dim = 2

    def __init__(self, device="cpu"):
        model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 1, bias=False))
        with torch.no_grad():
            model[0].weight.copy_(torch.diag(torch.tensor([1., 2.])))
            model[1].weight.copy_(torch.tensor([[1., 0.25]]))
        super().__init__(model, device=device)

    def describe_model(self):
        return {"capabilities": self.capabilities}

    def _encode_forward(self, rows, *, want_aux, grad_inputs):
        x = torch.tensor([r.x for r in rows], dtype=torch.float32, device=self.device, requires_grad=grad_inputs)
        return self.model(x).flatten(), x, {"x": x}

    def repair_batch_key(self, row):
        return 2

    def raw_log_bounds(self, rows):
        return torch.full((len(rows),), 1., device=self.device)


@pytest.fixture
def splits():
    # Orthogonal support and Golden keys make Golden protection directly testable.
    return ([Row((float(v), 0.), np.expm1(0.5 * v)) for v in [1, 2, 3, 4]],
            [Row((0., float(v)), np.expm1(0.5 * v)) for v in [1, 2, 3, 4]])


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
)])
@pytest.mark.parametrize("kind,layer,cfg", [
    ("L1_ablate", "0", {"rank": 1}),
    ("L1_kv_inject", "1", {"alpha": 1., "mu": .01}),
    ("L1_tau_norm", "0", {"tau": 1.}),
    ("L2_residual", "0", {"steps": 5, "seconds": 20., "seed": 42}),
    ("L2_lora", "0", {"steps": 5, "seconds": 20., "second_layer": "1", "rank": 1}),
    ("L3_clamp", "0", {"quantile": .5, "rank": 1, "alpha": 1.}),
    ("L3_guard", None, {}),
])
def test_each_candidate_is_inert_until_staged_reversible_and_serializable(kind, layer, cfg, splits, device):
    support, golden = splits
    adapter = LinearAdapter(device=device)
    adapter.model[1].weight.requires_grad_(False)
    baseline = adapter.predict(support)
    weights = [p.detach().clone() for p in adapter.model.parameters()]
    flags = [p.requires_grad for p in adapter.model.parameters()]
    if kind == "L1_kv_inject":
        module = adapter.get_named_linear_modules()[layer]
        keys, values, corrections = capture(adapter, support, module, jacobian=True)
        for tensor in (keys, values, corrections):
            assert tensor.device == module.weight.device and tensor.dtype == torch.float64
    spec, info = build_candidate(adapter, support, golden, kind, layer, cfg)
    assert info["level"] == kind and info["spec_bytes"] > 0
    assert [p.requires_grad for p in adapter.model.parameters()] == flags
    for weight, initial in zip(adapter.model.parameters(), weights):
        torch.testing.assert_close(weight, initial, rtol=0, atol=0)
    np.testing.assert_array_equal(adapter.predict(support), baseline)
    adapter.apply_patch(json.loads(json.dumps(spec, allow_nan=False)))
    assert np.any(adapter.predict(support) != baseline)
    if kind == "L1_kv_inject":
        np.testing.assert_allclose(adapter.predict(support), [0.5, 1, 1.5, 2], atol=.01)
        np.testing.assert_array_equal(adapter.predict(golden), [0.5, 1, 1.5, 2])
    if kind.startswith("L2"):
        assert info["steps"] == 5 and 0 < info["fit_seconds"] <= 20.
    if kind == "L3_guard":
        assert adapter.predict(support).max() <= 1.
    adapter.rollback()
    np.testing.assert_array_equal(adapter.predict(support), baseline)


def test_jacobian_capture_freezes_backbone_and_restores_flags_on_error(splits):
    adapter = LinearAdapter()
    module, output = adapter.model
    output.weight.requires_grad_(False)
    seen = []
    def record_flags(*_args):
        seen.append(tuple(weight.requires_grad for weight in adapter.model.parameters()))

    handle = module.register_forward_pre_hook(record_flags)
    try:
        support, _ = splits
        _, _, corrections = capture(adapter, support, module, jacobian=True)
        expected = -0.5 * torch.arange(1., 5., dtype=torch.float64)[:, None]
        expected = expected * torch.tensor([1., .25], dtype=torch.float64) / 1.0625
        torch.testing.assert_close(corrections, expected, rtol=1e-6, atol=1e-7)
        assert module.weight.requires_grad and not output.weight.requires_grad

        with pytest.raises(ValueError, match="requires support labels"):
            capture(adapter, [Row((3., 0.), None)], module, jacobian=True)
        assert module.weight.requires_grad and not output.weight.requires_grad
        assert seen == [(False, False), (False, False)]
    finally:
        handle.remove()


def test_jacobian_capture_reports_a_detached_prediction(splits, monkeypatch):
    adapter = LinearAdapter()
    predict = adapter.forward_tensor
    monkeypatch.setattr(adapter, "forward_tensor", lambda rows: predict(rows).detach())
    with pytest.raises(ValueError, match="target activation does not influence model output"):
        capture(adapter, splits[0], adapter.model[0], jacobian=True)
    assert all(weight.requires_grad for weight in adapter.model.parameters())


def test_l1_capture_cache_binds_split_jacobian_layer_and_clear(splits):
    adapter = LinearAdapter()
    support, golden = splits
    first, second = adapter.model
    cache = L1CaptureCache(adapter, support, golden)

    plain = cache.capture(adapter, support, first)
    jacobian = cache.capture(adapter, support, first, jacobian=True)
    anchor = cache.capture(adapter, golden, first)
    assert plain[2] is None and jacobian[2] is not None
    assert cache.capture(adapter, support, first) is plain
    assert cache.capture(adapter, support, first, jacobian=True) is jacobian
    assert cache.capture(adapter, golden, first) is anchor

    cache.capture(adapter, support, second)
    new = cache.capture(adapter, support, first)
    assert new is not plain
    cache.clear()
    assert cache.capture(adapter, support, first) is not new

    with pytest.raises(ValueError, match="different estimator"):
        cache.capture(LinearAdapter(), support, first)
    with pytest.raises(ValueError, match="bound support and Golden"):
        cache.capture(adapter, list(support), first)
    support[0] = Row(support[0].x, support[0].cardinality)
    with pytest.raises(ValueError, match="split rows have changed"):
        cache.capture(adapter, support, first)


def test_l1_capture_cache_respects_aggregate_capacity(splits):
    adapter = LinearAdapter()
    support, golden = splits
    layer = adapter.model[0]
    # Each split has four rows of two float64 input and two float64 output values.
    cache = L1CaptureCache(adapter, support, golden, max_bytes=128)
    retained = cache.capture(adapter, support, layer)
    uncached = cache.capture(adapter, golden, layer)
    assert cache.capture(adapter, golden, layer) is not uncached
    assert cache.capture(adapter, support, layer) is retained

    too_small = L1CaptureCache(adapter, support, golden, max_bytes=127)
    result = too_small.capture(adapter, support, layer)
    assert too_small.capture(adapter, support, layer) is not result


def test_cached_l1_solver_matches_uncached_candidate(splits):
    adapter = LinearAdapter()
    support, golden = splits
    cache = L1CaptureCache(adapter, support, golden)
    args = (adapter, support, golden, "L1_kv_inject", "1", {"mu": .01})
    original = build_l1(*args)
    assert build_l1(*args, capture_inputs=cache.capture) == original
    assert build_l1(*args, capture_inputs=cache.capture) == original


def test_centered_clamp_and_invalid_patch():
    spec = {"kind": "activation_clamp", "layer": "0", "directions": [[1.,0.]],
            "center": [4., 5.], "threshold": [1.], "alpha": 1.}
    out = clamp_activation(torch.tensor([[3.5,9.],[10., 8.],[-1.,6.]]), spec)
    torch.testing.assert_close(out, torch.tensor([[3.5,9.],[5.,8.],[3.,6.]]))
    with pytest.raises(ValueError, match="orthonormal"):
        validate_patch({**spec, "directions": [[3., 0.]]}, LinearAdapter().get_named_linear_modules())


def test_cap_and_adapter_restoration(splits, monkeypatch):
    from cardest_doctor.framework.repairs import l2_lightweight_train as mod
    adapter = LinearAdapter()
    initial = adapter.predict(splits[0])
    with pytest.raises(ValueError, match="seconds"):
        build_candidate(adapter, *splits, "L2_lora", "1", {"seconds": 121})
    # Force expiry at preparation, with parameter flags already temporarily frozen.
    ticks = iter([0., 1., 3., 4.])
    monkeypatch.setattr(mod.time, "monotonic", lambda: next(ticks, 10.))
    with pytest.raises(TimeoutError):
        build_candidate(adapter, *splits, "L2_residual", "1", {"seconds": .1})
    assert all(p.requires_grad for p in adapter.model.parameters())
    np.testing.assert_array_equal(adapter.predict(splits[0]), initial)
