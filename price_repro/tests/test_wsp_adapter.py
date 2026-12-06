from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from price.data import Example, collate
from price.engine import save_checkpoint
from price.features import featurize
from price.model import ModelConfig, PRICE
from price.sql import Column, parse_sql
from price.stats import ColumnStats, DatabaseStats
from wsp_card.adapters.price_adapter import PRICEAdapter, aligned_price_features, price_pg_log_estimate


@pytest.fixture
def price_case():
    torch.manual_seed(7)
    model = PRICE(ModelConfig.tiny(bins=4))
    hist = [[.25, .25, .25, .25]]
    rows = [
        Example((hist, hist * 2, [[2., .3, .7, .6]],
                 [[.25, .25, .25, .25, .1, .6, .4]]), 9.),
        Example(([], [], [[3., 1., 1., 1.]], []), 25.),
    ]
    return model, rows


def test_native_scores_decode_before_wsp_log_floor(price_case):
    model, rows = price_case
    adapter = PRICEAdapter(model)
    with torch.no_grad():
        native = model(*collate(rows, 4)).double().numpy()
    expected = np.expm1(native - 1.)
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), expected)
    logs, captures = adapter.forward_with_hooks(rows, [])
    np.testing.assert_array_equal(logs, np.log(np.maximum(1., expected)))
    assert captures == {}

    with torch.no_grad():
        model.final_linear2.weight.zero_()
        model.final_linear2.bias.fill_(0.5)
    assert (adapter.predict_cardinalities(rows) < 0).all()
    np.testing.assert_array_equal(adapter.forward_with_hooks(rows, [])[0], [0., 0.])


def test_fixed_virtual_bottlenecks_and_surgical_token_masks(price_case):
    model, rows = price_case
    adapter = PRICEAdapter(model)
    ff = "filter_encoder.blocks.0.feed_forward.net.2"
    assert list(adapter.get_surgical_targets()) == [ff, "final_linear2"]
    assert adapter.get_surgical_targets()[ff].weight.shape == (32, 128)
    assert adapter.get_patchable_bottlenecks() == ["s", "s'", "s''"]
    _, captures = adapter.forward_with_hooks(rows, ["s", "s'", "s''", ff, "final_linear2"])
    for name in adapter.get_patchable_bottlenecks():
        assert captures[name]["output"].shape == (2, 32)
        assert captures[name]["valid_mask"].tolist() == [True, True]
    torch.testing.assert_close(*captures["s"]["output"])
    assert captures["s"]["input"] is None
    torch.testing.assert_close(captures["s'"]["input"], captures["s"]["output"])
    torch.testing.assert_close(captures["s''"]["input"], captures["s'"]["output"])
    torch.testing.assert_close(captures[ff]["valid_mask"], collate(rows, 4)[-2])
    assert captures[ff]["input"].shape[-1] == 128
    assert captures["final_linear2"]["output"].shape == (2, 1)


def test_pre_fusion_high_dim_surgical_targets_capture_edit_and_rollback(price_case):
    model, rows = price_case
    adapter = PRICEAdapter(model, include_pre_fusion_targets=True)
    ff = "filter_encoder.blocks.0.feed_forward.net.2"
    expected = [ff, "filter_encoder.output", "linear", "output", "final_linear2"]
    assert list(adapter.get_surgical_targets()) == expected
    baseline = adapter.predict_cardinalities(rows)
    _, captures = adapter.forward_with_hooks(rows, ["filter_encoder.output", "linear", "output"])
    assert captures["filter_encoder.output"]["output"].shape[-1] == 32
    assert captures["filter_encoder.output"]["input"].shape[-1] == 128
    assert captures["linear"]["output"].shape == (2, 32)
    assert captures["linear"]["input"].shape == (2, 48)
    assert captures["output"]["output"].shape == (2, 1)
    assert captures["output"]["input"].shape == (2, 32)
    initial = {name: layer.weight.detach().clone() for name, layer in adapter.get_surgical_targets().items()}
    for name in ("filter_encoder.output", "linear", "output"):
        layer = adapter.get_surgical_targets()[name]
        adapter.apply_delta(name, torch.full_like(layer.weight, 0.05, dtype=torch.float64))
    assert not np.array_equal(adapter.predict_cardinalities(rows), baseline)
    adapter.rollback()
    for name, layer in adapter.get_surgical_targets().items():
        torch.testing.assert_close(layer.weight, initial[name])
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), baseline)


def test_hooks_are_forward_only_and_removed_after_invalid_replacement(price_case):
    model, rows = price_case
    adapter = PRICEAdapter(model)
    reference = adapter.predict_cardinalities(rows)
    _, prior = adapter.forward_with_hooks(rows, ["s''"])
    replacement = prior["s''"]["output"].flip(0)

    def intervene(output):
        assert not torch.is_grad_enabled() and not output.requires_grad
        return replacement

    def set_native_score(output):
        assert not torch.is_grad_enabled() and not output.requires_grad
        return output.new_tensor([0.75, 1.25]).reshape(output.shape)

    with torch.enable_grad():
        _, changed = adapter.forward_with_hooks(rows, ["s''"], {"s''": intervene})
        changed_native = adapter.predict_cardinalities(rows, hook_fns={"final_linear2": set_native_score})
    torch.testing.assert_close(changed["s''"]["output"], replacement)
    np.testing.assert_array_equal(changed_native, np.expm1([-0.25, 0.25]))
    assert all(param.grad is None for param in model.parameters())
    with pytest.raises(ValueError, match="matching the layer output"):
        adapter.forward_with_hooks(rows, [], {"s''": lambda output: output[..., :-1]})
    with pytest.raises(ValueError, match="nonfinite"):
        adapter.forward_with_hooks(rows, [], {"s''": lambda output: output.fill_(float("nan"))})
    assert not model.filter_encoder._forward_hooks
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), reference)


def test_static_weight_edits_rollback_without_touching_checkpoint(price_case, tmp_path):
    model, rows = price_case
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(model, checkpoint)
    clean_file = checkpoint.read_bytes()
    adapter = PRICEAdapter.from_checkpoint(checkpoint)
    initial = {name: weight.detach().clone() for name, weight in adapter.model.state_dict().items()}
    reference = adapter.predict_cardinalities(rows)
    for name, layer in adapter.get_surgical_targets().items():
        delta = torch.full_like(layer.weight, 0.125, dtype=torch.float64)
        original = layer.weight.detach().clone()
        adapter.apply_delta(name, delta)
        torch.testing.assert_close(layer.weight, original + 0.125)
        with pytest.raises(ValueError, match="nonfinite"):
            adapter.apply_delta(name, delta.fill_(float("inf")))
    assert not np.array_equal(adapter.predict_cardinalities(rows), reference)
    with pytest.raises(ValueError, match="outside"):
        adapter.apply_delta("final_linear1", torch.ones(32, 3))
    adapter.rollback()
    adapter.rollback()
    assert all(torch.equal(weight, initial[name]) for name, weight in adapter.model.state_dict().items())
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), reference)
    assert checkpoint.read_bytes() == clean_file


def test_static_low_rank_artifact_merges_only_the_selected_layer(price_case, tmp_path):
    from wsp_card.runs.gate1_manual_verify import _apply_surgery_artifact

    model, _ = price_case
    adapter = PRICEAdapter(model)
    name, layer = next(iter(adapter.get_surgical_targets().items()))
    reference = layer.weight.detach().clone()
    left = torch.full((layer.out_features, 2), 0.125, dtype=torch.float64)
    right = torch.full((2, layer.in_features), -0.5, dtype=torch.float64)
    artifact = tmp_path / "patch.pt"
    torch.save({"layer": name, "left": left, "right": right}, artifact)
    _apply_surgery_artifact(adapter, artifact)
    torch.testing.assert_close(layer.weight, reference + (left @ right).float())
    adapter.rollback()
    torch.testing.assert_close(layer.weight, reference)


@pytest.fixture
def alignment_stats():
    columns = {
        table: {name: ColumnStats([0, 1, 2, 3, 4], counts, sum(counts), None)
                for name in ("k", "x", "y")}
        for table, counts in {"a": [1, 2, 3, 4], "b": [4, 3, 2, 1], "c": [2, 4, 1, 3]}.items()
    }
    sizes = {"a": 10, "b": 20, "c": 100}
    fanouts = {(Column(left, "k"), Column(right, "k")): ([0, i, 1, 2], [3, 0, 1, 2 * i])
               for i, (left, right) in enumerate((("a", "b"), ("a", "c"), ("b", "c")), 1)}
    return DatabaseStats(4, sizes, columns, fanouts)


def test_alignment_matches_reordered_tables_edges_filters_and_native_float32(alignment_stats):
    first = parse_sql("SELECT COUNT(*) FROM a, b, c WHERE a.k=b.k AND a.k=c.k "
                      "AND a.x<1 AND a.y>2 AND c.x=1")
    reordered = parse_sql("SELECT COUNT(*) FROM c AS z, b AS y, a AS x WHERE z.k=x.k AND y.k=x.k "
                          "AND z.x=1 AND x.y>2 AND x.x<1")
    example = Example(featurize(alignment_stats, first), 123.)
    reverse = Example(tuple(torch.tensor(group, dtype=torch.float32)
                            for group in featurize(alignment_stats, reordered)), 123.)
    raw = deepcopy(example.features)
    assert example.features[1] != reverse.features[1].tolist()
    left_key, left = aligned_price_features(first, example, bins=4)
    right_key, right = aligned_price_features(reordered, reverse, bins=4)
    assert left_key == right_key
    np.testing.assert_array_equal(left, right)
    assert np.all((0 <= left) & (left <= 1))
    assert example.features == raw
    assert left.size == 3 * 4 + 4 * 4 + 3 * 4 + 3 * 7 + 1


def test_alignment_layout_distinguishes_transitive_edges_duplicates_and_omitted_filters(alignment_stats):
    first = parse_sql("SELECT * FROM a, b, c WHERE a.k=b.k AND a.k=c.k AND a.k>1")
    other_edge = parse_sql("SELECT * FROM a, b, c WHERE a.k=b.k AND b.k=c.k AND a.k>1")
    duplicate = replace(first, joins=(*first.joins, first.joins[0]))

    def encode(query, *, compat=False):
        example = Example(featurize(alignment_stats, query, artifact_compat=compat), 5.)
        return aligned_price_features(query, example, bins=4, artifact_compat=compat)

    original_key, original = encode(first)
    transitive_key, transitive = encode(other_edge)
    repeated_key, repeated = encode(duplicate)
    compat_key, compat = encode(first, compat=True)
    assert len({original_key, transitive_key, repeated_key, compat_key}) == 4
    assert original.shape == transitive.shape
    assert repeated.size == original.size + 8
    assert compat.size == original.size - 7


def test_alignment_includes_pg_input_and_validates_unpadded_token_dimensions(alignment_stats):
    query = parse_sql("SELECT * FROM a")
    example = Example(featurize(alignment_stats, query), 3.)
    high_pg = replace(example, pg_estimate=3000.)
    low_key, low_vec = aligned_price_features(query, example, bins=4)
    high_key, high_vec = aligned_price_features(query, high_pg, bins=4)
    assert low_key == high_key
    np.testing.assert_array_equal(low_vec[:-1], high_vec[:-1])
    assert low_vec[-1] < high_vec[-1]
    assert price_pg_log_estimate(high_pg) - price_pg_log_estimate(example) > math.log(10)

    join, fanout, table, filters = example.features
    with pytest.raises(ValueError, match="unpadded tokens"):
        aligned_price_features(query, Example(([[0.] * 4], fanout, table, filters), 0.), bins=4)
    with pytest.raises(ValueError, match="nonnegative values"):
        aligned_price_features(query, Example((join, fanout, [[1., 1., np.nan, 1.]], filters), 0.), bins=4)
    with pytest.raises(ValueError, match="fit the native float32"):
        aligned_price_features(query, replace(high_pg, pg_estimate=1e50), bins=4)
