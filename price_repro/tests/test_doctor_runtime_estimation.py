from copy import deepcopy
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest
import torch

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNAdapter
from cardest_doctor.experiment import freeze_id
from cardest_doctor.integration import mscn_imdb, runtime_estimation
from cardest_doctor.integration.runtime_estimation import RuntimeEstimator
from price.features import build_stats
from price.sql import parse_sql

ROOT = 'SELECT COUNT(*) FROM a, b, c WHERE a.k=b.k AND b.k=c.k'
CHILD = '/* (a,b) */ SELECT COUNT(*) FROM a,b WHERE a.k=b.k;'
SINGLE = '/* (a) */ SELECT COUNT(*) FROM a;'


class EchoPG:
    def __init__(self, margin=0.):
        self.calls = []
        self.margin = margin

    def predict(self, examples, *, return_raw_log):
        assert not return_raw_log
        self.calls.append([(len(x.features[2]), x.pg_estimate) for x in examples])
        return [x.pg_estimate + self.margin for x in examples]


@pytest.fixture
def serving_case(tmp_path):
    for name in 'abc':
        (tmp_path / (name + '.csv')).write_text('k\n1\n2\n')
    stats = build_stats(tmp_path, bins=4, joins=parse_sql(ROOT).joins)
    root_key = '/* (a,b,c) */ ' + ROOT
    reference = {SINGLE: 2, CHILD: 8., root_key: 15.}
    row = {"cards": {"root_key": root_key, "truth": {SINGLE: 2, CHILD: 123, root_key: 321},
                     "baseline": dict(reference), "candidate": dict(reference)},
           "subqueries": [CHILD, SINGLE, root_key]}
    return stats, root_key, reference, row


def test_runtime_rebuilds_complete_serving_vector(serving_case):
    stats, root_key, reference, row = serving_case
    model = EchoPG(.000001)
    estimator = RuntimeEstimator({"baseline": model, "candidate": EchoPG(99)}, stats,
        {"golden": {"1": (ROOT, 15)}}, {"rows": {"golden": {"1": row}}}, {CHILD: 8})
    vector, m = estimator.estimate("golden", "1", "baseline")
    assert model.calls == [[(3, 15), (2, 8)]]
    assert vector == {root_key: 15.000001, CHILD: 8.000001, SINGLE: 2}
    assert vector != reference
    assert m["input_count"] == 2 and m["single_count"] == 1
    assert m["estimator_ms"] == pytest.approx(m["feature_ms"] + m["model_ms"] + m["card_vector_ms"])
    assert 0 < m["max_reference_relative_delta"] < 1e-4
    with pytest.raises(ValueError, match="reference tolerance"):
        estimator.estimate("golden", "1", "candidate")


def test_runtime_mscn_encodes_original_parent_and_proper_subquery_without_pg_rows(serving_case):
    stats, root_key, reference, row = serving_case
    parent = ROOT + " AND a.k=1"
    inputs = []

    def encode(query):
        inputs.append(query)
        return 15.000001 if len(query.tables) == 3 else 8.000001

    def predict(batch, *, return_raw_log):
        assert return_raw_log is False
        return batch

    models = {"baseline": SimpleNamespace(predict=predict)}
    estimator = RuntimeEstimator(models, None, {"golden": {"1": (parent, None)}},
                                 {"rows": {"golden": {"1": row}}}, None,
                                 query_encoder=encode, schema=stats.schema)
    vector, metrics = estimator.estimate("golden", 1, "baseline")
    assert inputs == [parse_sql(parent), parse_sql(CHILD)]
    assert vector == {root_key: 15.000001, CHILD: 8.000001, SINGLE: 2}
    assert vector != reference
    assert metrics["input_count"] == 2 and metrics["single_count"] == 1


def test_mscn_loader_requires_snapshot_encoding_and_candidate_fingerprint(tmp_path, monkeypatch):
    model = MSCN(4, 3, 2, hidden=4, log_max=4, encoding_id="test-native-bitmap")
    payload = {"format": "mscn-doctor-v1", "source_sha256": mscn_imdb.FROZEN_SOURCE,
               "config": asdict(model.config), "sample_seed": 42, "state_dict": model.state_dict()}
    checkpoint = tmp_path / "mscn.pt"
    torch.save(payload, checkpoint)
    baseline = MSCNAdapter(deepcopy(model))
    candidate = MSCNAdapter(deepcopy(model))
    patch = {"kind": "row_scale", "layer": "output", "factors": [.5]}
    candidate.apply_patch(patch)
    patches = tmp_path / "patches.json"
    patches.write_text(json.dumps([patch]))
    request = {"baseline_id": freeze_id(baseline), "candidate_id": freeze_id(candidate),
               "local_plan_snapshot_id": mscn_imdb.FROZEN_SOURCE}
    receipt = {"snapshot_id": mscn_imdb.FROZEN_SOURCE}
    monkeypatch.setattr(runtime_estimation, "_inputs", lambda *_: (request, receipt, "pinned"))

    def load_roots(data_dir, req, *, use_pg):
        assert use_pg is False
        return {"golden": {"1": (ROOT, None)}}

    monkeypatch.setattr(runtime_estimation, "_verified_split_roots", load_roots)
    projection = SimpleNamespace(encoding_id=model.config.encoding_id, widths=model.widths, schema={"a": ["k"]},
                                 encode_query=object())
    calls = []

    def load_features(path, *, seed):
        calls.append((path, seed))
        return projection

    monkeypatch.setattr(mscn_imdb, "JobFeatures", load_features)
    options = {"request": tmp_path, "receipt": tmp_path, "data_dir": tmp_path,
               "checkpoint": checkpoint, "patches": patches, "factorized_cache": tmp_path / "projection"}
    estimator = RuntimeEstimator.from_mscn_files(**options)
    assert calls == [(options["factorized_cache"], 42)]
    assert estimator.query_encoder is projection.encode_query
    assert estimator.pg_rows is None
    assert freeze_id(estimator.models["candidate"]) == request["candidate_id"]

    patches.write_text("[]")
    with pytest.raises(ValueError, match="candidate checkpoint differs"):
        RuntimeEstimator.from_mscn_files(**options)
    projection.encoding_id = "wrong"
    with pytest.raises(ValueError, match="feature encoding"):
        RuntimeEstimator.from_mscn_files(**options)
    receipt["snapshot_id"] = "wrong"
    with pytest.raises(ValueError, match="audited JOB bitmap snapshot"):
        RuntimeEstimator.from_mscn_files(**options)


def test_runtime_supplies_pinned_bounds_only_to_guarded_arm(serving_case):
    stats, root_key, reference, row = serving_case
    bounds = {root_key: 9, CHILD: 0}
    row["cards"]["truth"].update({root_key: 4, CHILD: 0})
    row["cards"]["filtered_cartesian_bounds"] = bounds
    row["cards"]["candidate"].update(bounds)

    class CheckingModel:
        def __init__(self, guarded):
            self.guarded = guarded

        def predict(self, examples, *, return_raw_log):
            assert not return_raw_log
            observed = [item.filtered_cartesian_bound for item in examples]
            assert observed == ([9, 0] if self.guarded else [None, None])
            return observed if self.guarded else [item.pg_estimate for item in examples]

    models = {"baseline": CheckingModel(False), "candidate": CheckingModel(True)}
    estimator = RuntimeEstimator(models, stats, {"golden": {"1": (ROOT, 15)}},
                                 {"rows": {"golden": {"1": row}}}, {CHILD: 8},
                                 filtered_arms={"candidate"})
    assert estimator.estimate("golden", "1", "baseline")[0] == reference
    assert estimator.estimate("golden", "1", "candidate")[0] == {SINGLE: 2, **bounds}


@pytest.mark.parametrize("invalid", [None, {}, {CHILD: 122}, {CHILD: 123.0}])
def test_runtime_requires_complete_integral_bounds_for_filtered_guard(serving_case, invalid):
    stats, root_key, _, row = serving_case
    if invalid is not None:
        row["cards"]["filtered_cartesian_bounds"] = {root_key: 321, **invalid}
    with pytest.raises(ValueError, match="complete exact bounds"):
        RuntimeEstimator({"candidate": EchoPG()}, stats, {"golden": {"1": (ROOT, 15)}},
                         {"rows": {"golden": {"1": row}}}, {CHILD: 8},
                         filtered_arms={"candidate"})
