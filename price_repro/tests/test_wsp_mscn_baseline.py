"""Baseline-only gradients, source isolation, serialization and frozen parity."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cardest_doctor.adapters.mscn_adapter import MSCNExample
from tools import wsp_mscn_baseline as baseline
from wsp_card.adapters.mscn_adapter import MSCNAdapter


class Encoder:
    widths = (4, 3, 1)
    encoding_id = "test-encoding"
    source_sha256 = "test-source"
    schemas = {db: {"a": ["k"], "b": ["k"]} for db in ("tpcds", "imdb")}

    def to_state(self):
        return dict(encoding_id=self.encoding_id, source_sha256=self.source_sha256)

    def encode(self, database, sql, cardinality=None):
        assert cardinality is None
        query = baseline.parse_sql(sql, self.schemas[database])
        value = float(query.filters[0].value) if query.filters else 0.
        return MSCNExample(np.array([[1, 0, value / 20, 1], [0, 1, 1, 1]], np.float32),
                           np.array([[1, 1, value / 20]], np.float32), np.array([[1]], np.float32))


def record(uid, value, database="tpcds", **extra):
    return dict(uid=uid, database=database,
                sql=f"SELECT COUNT(*) FROM a x JOIN b y ON x.k=y.k WHERE x.k>{value}",
                cardinality=20 - value, sources=[uid], **extra)


def data():
    train = [record(f"train-{db}-{i}", i, db) for db in ("tpcds", "imdb") for i in range(0, 12, 2)]
    validation = [record(f"val-{db}", 13, db) for db in ("tpcds", "imdb")]
    protected = [record(f"protected-{db}", 15, db, role="golden") for db in ("tpcds", "imdb")]
    return train, validation, protected


def test_train_freezes_native_model_and_preserves_no_grad_context(tmp_path):
    encoder = Encoder()
    train, val, protected = data()
    protected[0]["cardinality"] = object()
    with torch.no_grad():
        report = baseline.train_baseline(encoder, train, val, protected, tmp_path / "run",
                                         baseline.BaselineConfig(epochs=2, hidden=8, batch_size=4))
        assert not torch.is_grad_enabled()
    assert report["status"] == "trained_and_frozen"
    assert report["protected_labels_consumed"] is False
    assert report["validation_labels_used_for_optimization"] is False
    assert report["requires_grad_enabled"] is False
    assert report["native_adapter_max_abs_diff"] == 0
    assert report["checkpoint_reload_max_abs_diff"] == 0
    assert report["rollback_exact"] is True
    assert set(report["validation_q_error"]) == {"tpcds", "imdb"}
    assert report["selected_epoch"] == 2
    payload = torch.load(tmp_path / "run/baseline.pt", weights_only=True)
    assert payload["format"] == "mscn-doctor-v1"
    assert payload["config"]["log_max"] == pytest.approx(np.log1p(20))
    adapter = MSCNAdapter.from_checkpoint(tmp_path / "run/baseline.pt", encoding_id=encoder.encoding_id,
                                          source_sha256=encoder.source_sha256)
    assert all(not parameter.requires_grad for parameter in adapter.model.parameters())
    assert adapter.predict_cardinalities([encoder.encode(row["database"], row["sql"]) for row in val]).max() <= 20 + 1e-4


@pytest.mark.parametrize("overlap", ["source", "semantic", "identity"])
def test_cross_role_overlap_rejected_before_output(tmp_path, overlap):
    train, val, protected = data()
    if overlap == "source":
        protected[0]["sources"] = train[0]["sources"]
    elif overlap == "semantic":
        protected[0]["sql"] = "SELECT * FROM a u, b v WHERE v.k=u.k AND u.k>0"
    else:
        val[0]["uid"] = train[0]["uid"]
    with pytest.raises(ValueError, match="overlap"):
        baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_join_equivalent_predicate_and_duplicate_train_sql_rejected(tmp_path):
    train, val, protected = data()
    protected[0]["sql"] = "SELECT * FROM a u JOIN b v ON u.k=v.k WHERE v.k>0"
    with pytest.raises(ValueError, match="SQL overlaps"):
        baseline.validate_roles(Encoder(), train, val, protected)
    train, val, protected = data()
    train.append({**train[0], "uid": "duplicate"})
    with pytest.raises(ValueError, match="duplicate"):
        baseline.validate_roles(Encoder(), train, val, protected)


def test_foreign_training_role_and_zero_upper_bound_rejected(tmp_path):
    train, val, protected = data()
    train[0]["role"] = "frozen_test"
    with pytest.raises(ValueError, match="baseline_train"):
        baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run")
    train, val, protected = data()
    for row in train:
        row["cardinality"] = 0
    with pytest.raises(ValueError, match="positive cardinality"):
        baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_vocabulary_coverage_includes_protected_query_identities():
    train, val, protected = data()
    protected[0]["sql"] = "SELECT * FROM a x JOIN b y ON x.k=y.k WHERE x.k>15 AND y.k<18"
    with pytest.raises(ValueError, match="vocabulary"):
        baseline.validate_roles(Encoder(), train, val, protected)


def test_untrained_operator_in_protected_queries_is_rejected_before_fit(tmp_path):
    train, val, protected = data()
    protected[0]["sql"] = protected[0]["sql"].replace(">15", "<=15")
    with pytest.raises(ValueError, match="vocabulary"):
        baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_registration_precedes_optimization_and_weights_change(tmp_path, monkeypatch):
    train, val, protected = data()
    output = tmp_path / "run"
    original = torch.optim.Adam.step
    calls = []
    def step(self, *args, **kwargs):
        registered = json.loads((output / "registration.json").read_text())
        assert registered["selection"].startswith("fixed final epoch")
        assert registered["roles"]["baseline_train"]["rows"] == len(train)
        assert (output / "encoder-state.json").exists()
        calls.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    report = baseline.train_baseline(Encoder(), train, val, protected, output,
                                     baseline.BaselineConfig(epochs=1, hidden=8, batch_size=4))
    registration = json.loads((output / "registration.json").read_text())
    assert calls and registration["initial_weight_sha256"] != report["frozen_weight_sha256"]
    assert len((output / "training.jsonl").read_text().splitlines()) == 1
    before = (output / "baseline.pt").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        baseline.train_baseline(Encoder(), train, val, protected, output)
    assert (output / "baseline.pt").read_bytes() == before


def test_failure_preserves_registration_without_checkpoint(tmp_path, monkeypatch):
    train, val, protected = data()
    def fail(*args, **kwargs):
        raise RuntimeError("training failure")
    monkeypatch.setattr(torch.optim.Adam, "step", fail)
    with pytest.raises(RuntimeError, match="training failure"):
        baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run",
                                 baseline.BaselineConfig(epochs=1, hidden=8))
    assert (tmp_path / "run/registration.json").exists()
    assert json.loads((tmp_path / "run/failed.json").read_text())["error_type"] == "RuntimeError"
    assert not (tmp_path / "run/baseline.pt").exists()


def test_validation_labels_do_not_select_weights_or_change_global_rng(tmp_path):
    train, val, protected = data()
    state = torch.random.get_rng_state().clone()
    config = baseline.BaselineConfig(epochs=1, hidden=8, batch_size=4)
    a = baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "a", config)
    changed = [{**row, "cardinality": row["cardinality"] + 100} for row in val]
    b = baseline.train_baseline(Encoder(), train, changed, protected, tmp_path / "b", config)
    assert a["frozen_weight_sha256"] == b["frozen_weight_sha256"]
    assert b["validation_above_training_bound"] == len(val)
    assert torch.equal(state, torch.random.get_rng_state())


def test_cpu_training_does_not_reseed_cuda_generators(tmp_path, monkeypatch):
    train, val, protected = data()
    def fail(*args, **kwargs):
        raise AssertionError("baseline CPU initialization must not seed CUDA")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", fail)
    baseline.train_baseline(Encoder(), train, val, protected, tmp_path / "run",
                            baseline.BaselineConfig(epochs=1, hidden=8, batch_size=4))


def test_input_manifest_rejects_fingerprint_before_output(tmp_path):
    state = tmp_path / "state.json"
    state.write_text("{}")
    spec = dict(path=str(state), sha256="incorrect")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema=1, purpose="independent_mscn_baseline",
        encoder_state=spec, train=spec, validation=spec, protected=spec)))
    with pytest.raises(ValueError, match="fingerprint"):
        baseline.train_from_manifest(manifest, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_joint_encoder_checkpoint_state_roundtrip_and_validation_bound(tmp_path):
    from wsp_card.adapters.mscn_features import JointMSCNFeatures
    tables = {db: {"a": {"k": np.arange(20)}, "b": {"k": np.arange(20)}}
              for db in ("tpcds", "imdb")}
    encoder = JointMSCNFeatures(tables, [(db, ("a", "k"), ("b", "k")) for db in tables],
                                bits=32, source_sha256="joint-source")
    train, val, protected = data()
    val[0]["cardinality"] = 30
    output = tmp_path / "run"
    report = baseline.train_baseline(encoder, train, val, protected, output,
                                     baseline.BaselineConfig(epochs=1, hidden=8, batch_size=4))
    reloaded = JointMSCNFeatures.from_state(json.loads((output / "encoder-state.json").read_text()))
    assert reloaded.encoding_id == encoder.encoding_id
    assert report["validation_above_training_bound"] == 1
    adapter = MSCNAdapter.from_checkpoint(output / "baseline.pt", encoding_id=reloaded.encoding_id,
                                          source_sha256=reloaded.source_sha256)
    before = adapter.predict_cardinalities([encoder.encode(row["database"], row["sql"]) for row in val])
    after = adapter.predict_cardinalities([reloaded.encode(row["database"], row["sql"]) for row in val])
    assert np.array_equal(before, after)
    registration = json.loads((output / "registration.json").read_text())
    assert any(path.endswith("mscn_features.py") for path in registration["source_files"])
    assert len(registration["source_files"]) == 4


def test_cli_manifest_binds_encoder_and_role_files_before_training(tmp_path):
    from wsp_card.adapters.mscn_features import JointMSCNFeatures
    tables = {db: {"a": {"k": np.arange(20)}, "b": {"k": np.arange(20)}}
              for db in ("tpcds", "imdb")}
    encoder = JointMSCNFeatures(tables, [(db, ("a", "k"), ("b", "k")) for db in tables],
                                bits=8, source_sha256="joint-source")
    train, validation, protected = data()
    values = dict(encoder_state=encoder.to_state(), train=train, validation=validation, protected=protected)
    files = {}
    for name, value in values.items():
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        files[name] = dict(path=str(path), sha256=baseline.digest(path))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema=1, purpose="independent_mscn_baseline", **files,
                                       config=dict(epochs=1, hidden=8, batch_size=4))))
    report = baseline.train_from_manifest(manifest, tmp_path / "run")
    assert report["status"] == "trained_and_frozen"
    registration = json.loads((tmp_path / "run/registration.json").read_text())
    provenance = registration["input_provenance"]
    assert provenance["manifest_sha256"] == baseline.digest(manifest)
    assert provenance["files"] == files
