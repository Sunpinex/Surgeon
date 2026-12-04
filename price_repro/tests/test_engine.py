import pickle

import numpy as np
import pytest
import torch

from price.data import Example, load_official_features
from price.engine import evaluate, load_checkpoint, predict, save_checkpoint, seed_everything, train
from price.model import ModelConfig, PRICE


def rows(bins=4):
    return [
        Example(([], [], [[2., 1., 1., 1.]], []), 6., 0.),
        Example(([[.25] * bins] * 2, [[1.] * bins] * 2, [[3., 1., 1., 1.]] * 2,
                 [[.25] * bins + [0., .5, .5]]), 20., 14.),
        Example(([], [], [[3., 1., 1., 1.]], []), 50., 100.),
    ]


class ReturnPg(torch.nn.Module):
    """Use the PG estimate as prediction to test the metric independently."""

    config = ModelConfig.tiny(bins=4)

    def forward(self, _hist, _fanout, _tables, _filters, _mask, pg):
        return 1 + torch.log1p(pg)


def test_metrics_cover_all_batches_and_distinguish_zero_conventions():
    data = rows()
    official = evaluate(ReturnPg(), data, batch_size=1)
    ratios = np.array([7., 21. / 15., 101. / 51.])
    assert official["count"] == 3
    assert official["p50"] == pytest.approx(np.median(ratios))
    assert official["mean"] == pytest.approx(ratios.mean())
    assert official["max"] == pytest.approx(7.)
    assert evaluate(ReturnPg(), data, qerror_mode="standard")["max"] == pytest.approx(6.)
    queries = [Example(x.features, x.pg_estimate) for x in data]
    np.testing.assert_allclose(predict(ReturnPg(), queries), [6., 20., 50.], rtol=1e-6)
    with pytest.raises(ValueError, match="true cardinality"):
        evaluate(ReturnPg(), queries)


def test_checkpoint_and_finetuning(tmp_path):
    seed_everything(42)
    cfg = ModelConfig.tiny(bins=4)
    model = PRICE(cfg)
    data = rows()
    params_before = model.final_linear2.weight.detach().clone()
    loss = train(model, data, epochs=1, batch_size=2, lr=.001)
    assert len(loss) == 1 and np.isfinite(loss[0])
    assert not torch.equal(model.final_linear2.weight, params_before)

    native = tmp_path / "native.pt"
    save_checkpoint(model, native)
    loaded = load_checkpoint(native)
    assert loaded.config == cfg
    np.testing.assert_allclose(predict(model, data), predict(loaded, data))

    legacy = tmp_path / "legacy.pth"
    torch.save({"module." + k: v for k, v in model.state_dict().items()}, legacy)
    imported = load_checkpoint(legacy, config=cfg)
    for a, b in zip(imported.parameters(), model.parameters()):
        assert torch.equal(a, b)
    assert np.isfinite(train(imported, data, epochs=1, finetune=True)[0])


def test_official_feature_file_including_empty_filter(tmp_path):
    rows_in = rows()
    fields = ("n_join_cols", "n_fanouts", "n_tables", "n_filter_cols")
    artifact = {"data_features": [], "true_cards": [], "pg_est_cards": [],
                **{field: [] for field in fields}}
    for row in rows_in:
        artifact["data_features"].append([
            torch.tensor(matrix).flatten() if matrix else None for matrix in row.features
        ])
        artifact["true_cards"].append(torch.tensor(row.cardinality))
        artifact["pg_est_cards"].append(torch.tensor(row.pg_estimate))
        for group, field in zip(row.features, fields):
            artifact[field].append(len(group))
    path = tmp_path / "features4.pkl"
    with path.open("wb") as stream:
        pickle.dump(artifact, stream)
    rows_out = load_official_features(path, bins=4)
    assert [x.cardinality for x in rows_out] == [x.cardinality for x in rows_in]
    assert rows_out[0].features[3].shape == (0, 7)
    assert rows_out[1].features[1].shape == (2, 4)
    with pytest.raises(ValueError, match="bin count"):
        load_official_features(path, bins=5)
