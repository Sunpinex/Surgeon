from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from cardest_doctor.adapters.mscn_adapter import smoke
from cardest_doctor.adapters.price_adapter import PRICEAdapter
from cardest_doctor.framework.repairs import build_candidate
from price.data import Example, collate
from price.model import PRICE, ModelConfig


@pytest.fixture
def price_case():
    torch.manual_seed(11)
    model = PRICE(ModelConfig.tiny(bins=4))
    hist = [[.25,.25,.25,.25]]
    sample = Example((hist, [[1,2,1,0]], [[np.log(10),.65,.65,.65]],
                      [[*hist[0],.05,.7,.65]]),3,8)
    none = Example(([],[],[[np.log(3),1,1,1]],[]),2,2)
    return PRICEAdapter(model), [sample,none]


def test_price_matches_baseline_and_diagnostics(price_case):
    adapter, rows = price_case
    z = adapter.predict(rows)
    with torch.no_grad():
        expected = adapter.model(*collate(rows,4)) - 1
    np.testing.assert_allclose(z, expected.numpy())
    assert adapter.hook_activations(rows,['final_linear1'])['final_linear1'].shape == (2,32)
    summary, local = adapter.grad_attribution(rows)
    assert set(summary['input_gradient_mean_abs']) == {'join_hist','fanout','table','filter','pg_est'}
    assert torch.isfinite(local['grad_x_activation.filter_encoder']).all()
    np.testing.assert_array_equal(adapter.predict(rows),z)
    assert all(p.grad is None for p in adapter.model.parameters())
    # Native log1p bounds recover the integer counts in these float32 log features.
    np.testing.assert_allclose(adapter.raw_log_bounds(rows), np.log1p([10,3]), rtol=1e-7)
    widened = adapter.perturb_features(rows,{'probe_type':'monotonicity','delta':.1})
    np.testing.assert_allclose(widened[0].features[3][0,-3:],[0,.8,.8])
    np.testing.assert_allclose(widened[0].features[2][0,1:],[.8,.8,.8])
    assert widened[1] is rows[1]
    for kind in adapter.probe_types:
        assert adapter.counterfactual_probe(rows,kind)['n'] == 2
    assert adapter.counterfactual_probe(rows,'monotonicity')['eligible'] == 1


def test_patches_restore_exact_committed_state(price_case):
    adapter, rows = price_case
    module = adapter.model.final_linear2
    baseline_w = module.weight.detach().clone()
    baseline = adapter.predict(rows)
    adapter.apply_patch({'kind':'weight_delta','layer':'final_linear2','delta':[[.125]*32]})
    committed = adapter.predict(rows)
    assert not np.array_equal(baseline, committed)
    adapter.commit('one')
    w = module.weight.detach().clone()
    adapter.apply_patch({'kind':'lora','layers':[{'layer':'final_linear2','a':[[.3]*32],'b':[[.2]]}]})
    adapter.apply_patch({'kind':'activation_clamp','layer':'final_linear2','directions':[[1]],
                         'threshold':[.1],'center':[5],'alpha':1.})
    adapter.apply_patch({'kind':'cartesian'})
    assert (adapter.predict(rows) <= adapter.raw_log_bounds(rows).numpy()+1e-6).all()
    adapter.rollback()
    assert torch.equal(module.weight, w) and not torch.equal(w,baseline_w)
    np.testing.assert_array_equal(adapter.predict(rows),committed)
    assert len(adapter.export_patches()) == 1
    dim = adapter.residual_dim
    residual = {'kind':'residual', 'mean':[0]*dim, 'scale':[1]*dim,
                'w1':[[0]*dim], 'b1':[0], 'w2':[[0],[0]], 'b2':[2,0]}
    adapter.apply_patch(residual)
    np.testing.assert_allclose(adapter.predict(rows),committed+1,atol=5e-7)
    with pytest.raises(ValueError):
        adapter.apply_patch(residual)
    np.testing.assert_allclose(adapter.predict(rows),committed+1,atol=5e-7)
    adapter.rollback()
    np.testing.assert_array_equal(adapter.predict(rows),committed)


def test_filtered_guard_has_exact_cardinality_limit_and_preserves_legacy_patch(price_case, monkeypatch):
    adapter, rows = price_case
    monkeypatch.setattr(adapter, '_encode_forward',
                        lambda batch, **kwargs: (torch.full((len(batch),), 45.), None, {}))
    tight = [replace(rows[0], filtered_cartesian_bound=7),
             replace(rows[1], filtered_cartesian_bound=0)]
    large_bound = 2**54 + 3
    huge = replace(rows[0], filtered_cartesian_bound=large_bound)
    spec, _ = build_candidate(adapter, tight[:1], tight[1:], 'L3_guard')
    assert spec == {'kind': 'filtered_cartesian'}
    old, _ = build_candidate(adapter, tight[:1], rows[1:], 'L3_guard')
    assert old == {'kind': 'cartesian'}
    adapter.apply_patch(old)
    np.testing.assert_allclose(adapter.predict(tight, return_raw_log=False), [10., 3.], rtol=1e-6)
    adapter.rollback()
    adapter.apply_patch(spec)
    logs = adapter.predict(tight)
    assert logs[0] >= math.log1p(7) and logs[1] == 0
    np.testing.assert_array_equal(adapter.predict(tight, return_raw_log=False), [7., 0.])
    assert float(adapter.predict([huge], return_raw_log=False)[0]) <= large_bound
    with pytest.raises(ValueError, match='requires a certified bound'):
        adapter.predict(rows)
    adapter.rollback()
    np.testing.assert_array_equal(adapter.predict(rows), [45., 45.])


def test_filtered_probe_coverage_and_counterfactual_bound_invalidation(price_case):
    adapter, rows = price_case
    mixed = [replace(rows[0], filtered_cartesian_bound=7), rows[1]]
    stats = adapter.counterfactual_probe(mixed, 'upper_bound')
    assert stats['filtered_bound_count'] == stats['full_table_bound_count'] == 1
    assert adapter.perturb_features(mixed, {'probe_type': 'pg_sensitivity'})[0].filtered_cartesian_bound == 7
    assert adapter.perturb_features(mixed, {'probe_type': 'monotonicity'})[0].filtered_cartesian_bound is None
    assert adapter.perturb_features(mixed, {'probe_type': 'join_extrapolation'})[0].filtered_cartesian_bound is None
    with pytest.raises(ValueError, match='exact nonnegative integer'):
        replace(rows[0], filtered_cartesian_bound=True)


def test_independent_mscn_model_uses_same_diagnosis_and_transactions():
    result = smoke()
    assert result['fit_queries'] == result['heldout_queries'] == 8
    assert result['rollback_exact']
    assert all(value>0 for value in result['input_gradient_mean_abs'].values())


def test_mscn_checkpoint_binds_verified_bitmap_encoding():
    from dataclasses import asdict
    from types import SimpleNamespace

    from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNAdapter
    from cardest_doctor.experiment import freeze_id
    from cardest_doctor.integration.mscn_imdb import FROZEN_SOURCE, _load_checkpoint

    model = MSCN(4, 3, 2, hidden=4, log_max=4, encoding_id="verified")
    checkpoint = {"format": "mscn-doctor-v1", "source_sha256": FROZEN_SOURCE,
                  "config": asdict(model.config), "state_dict": model.state_dict()}
    encoder = SimpleNamespace(encoding_id="verified", widths=(4, 3, 2))
    assert freeze_id(_load_checkpoint(checkpoint, encoder)) == freeze_id(MSCNAdapter(model))
    with pytest.raises(ValueError, match="data snapshot"):
        _load_checkpoint({**checkpoint, "source_sha256": "other"}, encoder)
    encoder.encoding_id = "different"
    with pytest.raises(ValueError, match="feature encoding"):
        _load_checkpoint(checkpoint, encoder)
