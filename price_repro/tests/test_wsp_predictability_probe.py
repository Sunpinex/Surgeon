"""Input provenance, privacy and complete denominators for probe runs."""
import json

import numpy as np
import pytest

from tools import wsp_predictability_probe as probe


def fixture_manifest(tmp_path, role="development_support", extra=False):
    source = tmp_path / "source.txt"
    source.write_text("registered development source")
    meta = {str(i): dict(true_log_card=3.0, price_log_card=6.0,
                         sources=[f"parent-{i}"], scale_reference=True) for i in range(2 + int(extra))}
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps(meta))
    values = tmp_path / "features.npz"
    np.savez(values, uids=np.array(list(meta)), features=np.arange(len(meta)).reshape(-1, 1))
    spec = lambda path: dict(path=str(path), sha256=probe.digest(path))
    payload = dict(schema=1, purpose="development_calibration", sources=[spec(source)], datasets=[dict(
        name="calibration", role=role, aggregate_only=role != "development_support", expected_targets=2,
        target_uids=["0", "1"], cohorts={"negative": ["0", "1"]}, metadata=spec(metadata),
        blocks=[dict(structure=["db", "joins", "filters", "layout"], array=spec(values))])])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    return manifest, payload


def test_manifest_rejects_corruption_before_creating_output(tmp_path):
    manifest, _ = fixture_manifest(tmp_path)
    (tmp_path / "source.txt").write_text("changed")
    with pytest.raises(ValueError, match="fingerprint"):
        probe.run_probe(manifest, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_role_and_endpoint_allowlist_are_enforced(tmp_path):
    manifest, payload = fixture_manifest(tmp_path, role="baseball_signed_calibration", extra=True)
    with pytest.raises(ValueError, match="signed endpoints"):
        probe.load_manifest(manifest)
    payload["datasets"][0]["role"] = "frozen_test"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="roles"):
        probe.load_manifest(manifest)


def test_target_denominator_cannot_silently_drop_rows(tmp_path):
    manifest, payload = fixture_manifest(tmp_path)
    payload["datasets"][0]["cohorts"] = {"negative": ["0"]}
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="every original target"):
        probe.load_manifest(manifest)


def test_historical_outputs_are_aggregate_only_and_insufficient_is_counted(tmp_path):
    manifest, _ = fixture_manifest(tmp_path, role="baseball_signed_calibration")
    results = probe.run_probe(manifest, tmp_path / "output")
    score = results["calibration"]["cohorts"]["negative"]
    assert score["n"] == 2 and score["scored"] == 0 and score["unknown"] == 2
    assert score["ratio"] is None and score["status"] == "INSUFFICIENT_EVIDENCE"
    names = {p.name for p in (tmp_path / "output").iterdir()}
    assert "calibration-summary.json" in names
    assert not any("oof" in name or "selection" in name or "auxiliary" in name for name in names)
    assert results["calibration"]["auxiliary"]["negative"]["insufficient"] == 2
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
    for path in (tmp_path / "output").glob("*.json"):
        assert not {"0", "1", "parent-0", "parent-1"}.intersection(strings(json.loads(path.read_text())))


def test_registration_precedes_fitting_and_failure_keeps_receipt(tmp_path, monkeypatch):
    manifest, _ = fixture_manifest(tmp_path)
    output = tmp_path / "output"
    def fail(samples, *, config):
        registration = json.loads((output / "registration.json").read_text())
        assert registration["config"] == config.as_dict()
        assert registration["config"]["model_parameters"]["max_iter"] == 200
        assert registration["config_fingerprint"] == config.fingerprint
        assert registration["actual_model_parameters"]["early_stopping"] is False
        assert registration["environment"]["scikit-learn"]
        assert registration["manifest_sha256"] == probe.digest(manifest)
        raise RuntimeError("fit failed")
    monkeypatch.setattr(probe, "predict_oof", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        probe.run_probe(manifest, output)
    assert json.loads((output / "failed.json").read_text())["error_type"] == "RuntimeError"
    before = (output / "registration.json").read_bytes()
    with pytest.raises(ValueError, match="new directory"):
        probe.run_probe(manifest, output)
    assert (output / "registration.json").read_bytes() == before


def test_primary_and_auxiliary_truth_definitions_remain_separate(tmp_path):
    manifest, _ = fixture_manifest(tmp_path)
    probe.run_probe(manifest, tmp_path / "output")
    registration = json.loads((tmp_path / "output/registration.json").read_text())
    assert registration["primary_target"] == "log(max(1, exact_cardinality))"
    assert registration["auxiliary"]["truth_floor"] == 10.0
    assert registration["auxiliary"]["primary_gate"] is False
    selection = json.loads((tmp_path / "output/calibration-selection.json").read_text())
    assert selection["original_targets_preserved"] is True
    assert selection["independent_diagnostic_validation_required"] is True


def test_duplicate_layout_blocks_and_unsafe_output_names_are_rejected(tmp_path):
    manifest, payload = fixture_manifest(tmp_path)
    payload["datasets"][0]["blocks"] *= 2
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="one combined"):
        probe.load_manifest(manifest)
    payload["datasets"][0]["name"] = "../outside"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="names"):
        probe.load_manifest(manifest)
