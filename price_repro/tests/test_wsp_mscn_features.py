"""Joint MSCN encoding, actual table bitmaps and exact state restoration."""
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from price.sql import QueryError
from wsp_card.adapters.mscn_features import JointMSCNFeatures


def case(**kwargs):
    databases = {
        "tpcds": {"fact": {"k": [1, 2, 3], "v": [10., None, 30.]},
                  "dim": {"k": [1, 2, 3], "other": [3, 2, 1]}},
        "imdb": {"fact": {"k": [1, 2], "v": [8., 9.]}}}
    joins = [("tpcds", ("fact", "k"), ("dim", "k")),
             ("tpcds", ("fact", "k"), ("dim", "other"))]
    return JointMSCNFeatures(databases, joins, bits=kwargs.pop("bits", 5),
                             source_sha256=kwargs.pop("source_sha256", "source-digest"), **kwargs)


def assert_same(a, b):
    for name in ("samples", "predicates", "joins"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.cardinality == b.cardinality


def test_joint_vocabulary_distinguishes_databases_with_same_table_names():
    encoder = case()
    a = encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 8")
    b = encoder.encode("imdb", "SELECT * FROM fact WHERE v >= 8")
    assert encoder.widths == (8, 12, 2)
    assert not np.array_equal(a.samples[0, :3], b.samples[0, :3])
    assert not np.array_equal(a.predicates[0, :6], b.predicates[0, :6])
    with pytest.raises(ValueError, match="database"):
        encoder.encode("unknown", "SELECT * FROM fact")


def test_small_table_uses_every_row_and_padding_never_matches_predicates():
    encoder = case()
    row = encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 0")
    bits = row.samples[0, -encoder.bits:]
    assert bits.sum() == 2 and bits[-2:].tolist() == [0., 0.]
    all_rows = encoder.encode("tpcds", "SELECT * FROM fact")
    assert all_rows.samples[0, -encoder.bits:].tolist() == [1., 1., 1., 0., 0.]
    meta = next(row for row in encoder.sample_metadata if row["database"] == "tpcds" and row["table"] == "fact")
    assert meta == dict(database="tpcds", table="fact", rows=3, sampled_rows=3, padded_bits=2)
    assert len(set(next(row for row in encoder.to_state()["tables"] if row["database"] == "tpcds" and row["table"] == "fact")["sample_indices"])) == 3


def test_nulls_are_excluded_for_every_numeric_comparison():
    encoder = case()
    for op, literal, expected in [("=", 10, 1), ("<", 100, 2), ("<=", 100, 2),
                                  (">", 0, 2), (">=", 0, 2)]:
        row = encoder.encode("tpcds", f"SELECT * FROM fact WHERE v {op} {literal}")
        assert row.samples[0, -encoder.bits:].sum() == expected
    both = encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 10 AND v < 30")
    assert both.samples[0, -encoder.bits:].sum() == 1


def test_empty_table_and_empty_sets_have_native_shapes():
    encoder = JointMSCNFeatures({"db": {"empty": {"x": []}}}, [], bits=4, source_sha256="empty-source")
    row = encoder.encode("db", "SELECT * FROM empty", cardinality=0)
    assert row.samples.shape == (1, 5) and row.samples[0, -4:].sum() == 0
    assert row.predicates.shape == (0, encoder.widths[1])
    assert row.joins.shape == (0, 1)
    assert row.cardinality == 0


def test_state_roundtrip_is_json_and_weights_only_safe(tmp_path):
    encoder = case()
    state = encoder.to_state()
    encoded = json.dumps(state, allow_nan=False)
    restored = JointMSCNFeatures.from_state(json.loads(encoded))
    sql = "SELECT * FROM fact f JOIN dim d ON f.k=d.k WHERE f.v >= 10 AND d.other <= 2"
    assert restored.encoding_id == encoder.encoding_id
    assert restored.widths == encoder.widths
    assert restored.to_state() == state
    assert_same(encoder.encode("tpcds", sql, 2), restored.encode("tpcds", sql, 2))
    path = tmp_path / "encoding.pt"
    torch.save(state, path)
    loaded = torch.load(path, weights_only=True)
    assert JointMSCNFeatures.from_state(loaded).encoding_id == encoder.encoding_id
    state["tables"][0]["columns"][0]["sample"][0] = 12345.
    assert encoder.to_state() != state
    with pytest.raises(ValueError, match="fingerprint"):
        JointMSCNFeatures.from_state(state)


def test_sampling_is_deterministic_and_fingerprint_binds_source_values_and_seed():
    assert case().to_state() == case().to_state()
    assert case(seed=7).encoding_id != case(seed=8).encoding_id
    assert case(source_sha256="new-source").encoding_id != case().encoding_id
    first = JointMSCNFeatures({"db": {"t": {"x": np.arange(50.)}}}, [], bits=7, source_sha256="source")
    second = JointMSCNFeatures({"db": {"t": {"x": np.arange(50.) + 1}}}, [], bits=7, source_sha256="source")
    assert first.encoding_id != second.encoding_id
    assert first.to_state()["tables"][0]["sample_indices"] == second.to_state()["tables"][0]["sample_indices"]
    assert len(set(first.to_state()["tables"][0]["sample_indices"])) == 7


def test_input_arrays_are_copied_and_internal_samples_cannot_be_made_writable():
    values = np.array([1., 2., 3.])
    encoder = JointMSCNFeatures({"db": {"t": {"x": values}}}, [], bits=5, source_sha256="source")
    before = encoder.encode("db", "SELECT * FROM t WHERE x >= 2")
    state = encoder.to_state()
    values[:] = 100.
    assert_same(before, encoder.encode("db", "SELECT * FROM t WHERE x >= 2"))
    assert state == encoder.to_state()
    with pytest.raises(ValueError):
        encoder._samples["db", "t", "x"].setflags(write=True)


def test_join_identity_uses_columns_and_accepts_endpoint_reversal():
    encoder = case()
    a = encoder.encode("tpcds", "SELECT * FROM fact f JOIN dim d ON f.k=d.k")
    b = encoder.encode("tpcds", "SELECT * FROM dim d JOIN fact f ON d.k=f.k")
    c = encoder.encode("tpcds", "SELECT * FROM fact f JOIN dim d ON f.k=d.other")
    assert_same(a, b)
    assert not np.array_equal(a.joins, c.joins)
    with pytest.raises(ValueError, match="join"):
        encoder.encode("tpcds", "SELECT * FROM fact f JOIN dim d ON f.v=d.k")
    with pytest.raises(QueryError, match="column"):
        encoder.encode("tpcds", "SELECT * FROM fact WHERE missing=3")


@pytest.mark.parametrize("change", ["valid_bits", "indices", "range", "joins"])
def test_recomputed_hash_does_not_bypass_state_validation(change):
    state = case().to_state()
    if change == "valid_bits":
        state["tables"][0]["valid_bits"][-1] = True
    elif change == "indices":
        state["tables"][0]["sample_indices"][0] = 10000
    elif change == "range":
        state["tables"][0]["columns"][0]["range"] = [10., -10.]
    else:
        state["joins"][0]["left"][1] = "absent"
    payload = {key: value for key, value in state.items() if key != "encoding_id"}
    state["encoding_id"] = sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    with pytest.raises(ValueError):
        JointMSCNFeatures.from_state(state)


@pytest.mark.parametrize("columns", [{"x": [float("inf")]}, {"x": [[1.]]},
                                      {"x": [1.], "y": []}, {"x": [1j]}, {"x": ["text"]}])
def test_invalid_numeric_tables_are_rejected(columns):
    with pytest.raises(ValueError):
        JointMSCNFeatures({"db": {"t": columns}}, [], bits=5, source_sha256="source")


def test_schema_and_metadata_are_exposed_without_mutating_encoding():
    encoder = case()
    with pytest.raises(TypeError):
        encoder.schemas["tpcds"]["fact"] = ("wrong",)
    meta = encoder.sample_metadata
    meta[0]["rows"] = 1000
    assert encoder.sample_metadata[0]["rows"] != 1000
    with pytest.raises(ValueError):
        encoder.encode("tpcds", "SELECT * FROM fact", -1)
    with pytest.raises(ValueError, match="numeric"):
        encoder.encode("tpcds", "SELECT * FROM fact WHERE v='text'")


def test_labels_never_change_encoding_state_and_extreme_literals_are_rejected():
    encoder = case()
    identity = encoder.encoding_id
    state = encoder.to_state()
    first = encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 10", cardinality=1)
    second = encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 10", cardinality=100000)
    for name in ("samples", "predicates", "joins"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert encoder.encoding_id == identity and encoder.to_state() == state
    assert state["operators"] == ["<", "<=", "=", ">", ">="]
    with pytest.raises(ValueError, match="numeric input range"):
        encoder.encode("tpcds", "SELECT * FROM fact WHERE v >= 1e300")
