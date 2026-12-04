from hashlib import sha256
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wsp_card.core.nullspace_ops import ablation_delta, soft_nullspace
from wsp_card.runs.gate1_data import FitData
from wsp_card.runs.gate1_local_surgery import _LAYER
from wsp_card.runs.gate3_baselines import prepare_fixed_wsp


class _Adapter:
    def __init__(self):
        self.layer = torch.nn.Linear(5, 5, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.layer.weight.copy_(torch.diag(torch.arange(1, 6, dtype=torch.float64)))

    def get_surgical_targets(self):
        return {_LAYER: self.layer}

    def forward_with_hooks(self, batch, capture_layers):
        assert not torch.is_grad_enabled()
        assert capture_layers == (_LAYER,)
        keys = torch.stack([example.keys for example in batch]).unsqueeze(1)
        return np.array([example.log_prediction for example in batch]), {
            _LAYER: {"input": keys, "output": self.layer(keys),
                     "valid_mask": torch.ones(keys.shape[:2], dtype=torch.bool)},
        }


def _row(statement_id, keys, baseline, truth, table_count=2):
    return SimpleNamespace(statement_id=statement_id, table_count=table_count, baseline=baseline,
                           record=SimpleNamespace(true_log_card=math.log(truth)),
                           example=SimpleNamespace(keys=keys, log_prediction=math.log(baseline)))


def test_fixed_comparator_matches_rank_four_ablation_at_weighted_golden_q25(tmp_path):
    identity = torch.eye(5, dtype=torch.float64)
    rows = [
        _row("reference-b", identity[4], 2, 2),
        *[_row(f"target-{index}", identity[index], 100, 2) for index in range(4)],
        _row("reference-a", torch.zeros(5, dtype=torch.float64), 2, 2),
        _row("singleton", identity[4], 100, 2, table_count=1),
        _row("unmatched", identity[4], 100_000, 1000),
    ]
    golden = tuple(SimpleNamespace(keys=key, log_prediction=0.0) for key in identity)
    data = FitData({row.statement_id: row for row in rows}, golden, tuple(str(i) for i in range(5)),
                   (1, 2, 3, 4, 5), None, "signed-development")
    adapter = _Adapter()
    initial = adapter.layer.weight.detach().clone()
    output = tmp_path / "fixed"

    report = prepare_fixed_wsp(data, adapter, output, batch_size=2)

    entry = report["artifact"]
    artifact = output / entry["file"]
    factors = torch.load(artifact, map_location="cpu", weights_only=True)
    covariance = torch.diag(torch.arange(1, 6, dtype=torch.float64) / 15)
    projection = soft_nullspace(covariance, 2 / 15)
    expected = ablation_delta(initial, identity[:, :4], projection, alpha=0.5)
    torch.testing.assert_close(factors["left"] @ factors["right"], expected)
    torch.testing.assert_close(adapter.layer.weight, initial)
    assert factors["layer"] == _LAYER and entry["rank"] == 4
    assert entry["sha256"] == sha256(artifact.read_bytes()).hexdigest()
    assert entry["bytes"] == artifact.stat().st_size
    assert report["lambda"] == pytest.approx(2 / 15) and report["lambda_percentile"] == 25
    assert report["golden_valid_token_occurrences"] == 15
    assert report["support_fit"]["pairs"] == 4
    assert json.loads((output / "report.json").read_bytes()) == report
