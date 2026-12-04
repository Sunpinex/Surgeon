"""Regression values obtained from the authors' model/encoder.py and module.py."""
import unittest

import torch

from price.model import ModelConfig, PRICE


class ModelTests(unittest.TestCase):
    def test_released_forward_with_mixed_token_counts(self):
        cfg = ModelConfig(bins=5, n_embd=16, n_layers=2, n_heads=4,
                          query_hidden_dim=9, final_hidden_dim=11)
        model = PRICE(cfg).eval()
        generator = torch.Generator().manual_seed(1946)
        # Assign by checkpoint key to avoid relying on module construction order.
        state = {}
        for name, param in sorted(model.named_parameters()):
            weight = torch.empty_like(param).uniform_(-0.35, 0.35, generator=generator)
            if 'norm' in name and name.endswith('.weight'):
                weight.add_(1)
            state[f'module.{name}'] = weight
        model.load_official_state_dict(state)

        counts = torch.tensor([[2, 1, 2, 1], [3, 2, 3, 0], [2, 2, 2, 3]])
        groups = []
        masks = [torch.ones(3, 1, dtype=torch.bool)]
        for i, (length, width) in enumerate(zip((3, 2, 3, 3), (5, 5, 4, 8))):
            features = torch.rand(3, length, width, generator=generator)
            valid = torch.arange(length) < counts[:, i, None]
            features[~valid] = -1000
            if i == 2:
                features[:, :, 0].masked_fill_(~valid, 0)
            groups.append(features)
            masks.append(valid)
        mask = torch.cat(masks, dim=1)
        pg = torch.tensor([1.0, 735.0, 31000.0])
        # Reference: RegressionModel(flat_x, 1+log1p(pg), mask, *counts).
        expected = torch.tensor([0.17799519, 0.99088234, 1.56469417])
        with torch.no_grad():
            actual = model(*groups, mask, pg)
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
            # Padding widths depend on other queries in the minibatch. Evaluating
            # the first query by itself must leave the estimate invariant.
            first = [x[:1, :n] for x, n in zip(groups, counts[0].tolist())]
            single_mask = torch.ones(1, 1 + counts[0].sum().item(), dtype=torch.bool)
            torch.testing.assert_close(model(*first, single_mask, pg[:1]), actual[:1])

    def test_empty_join_and_filter_groups_backpropagate(self):
        model = PRICE(ModelConfig.tiny(bins=4))
        empty = torch.empty(2, 0, 4)
        tables = torch.ones(2, 1, 4)
        mask = torch.ones(2, 2, dtype=torch.bool)
        prediction = model(empty, empty, tables, torch.empty(2, 0, 7), mask,
                           torch.tensor([1.0, 5.0]))
        prediction.sum().backward()
        self.assertEqual(prediction.shape, (2,))
        self.assertTrue(torch.isfinite(model.final_linear2.weight.grad).all())
