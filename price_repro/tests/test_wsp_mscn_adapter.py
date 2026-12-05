from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNExample
from wsp_card.adapters import MSCNAdapter
from wsp_card.agent.sandbox import SurgerySandbox


@pytest.fixture
def mscn_case():
    torch.manual_seed(41)
    model = MSCN(3, 2, 1, hidden=4, log_max=6., encoding_id="test-encoding")
    rows = [MSCNExample([[1., 0., 1.], [0., 1., 0.]], [[1., .25], [.5, .75]], [[1.]]),
            MSCNExample([[1., 1., 0.]], [], [])]
    return model, rows


def native_inputs(model, rows):
    groups, masks = [], []
    for name, width in zip(("samples", "predicates", "joins"), model.widths):
        tensors = [torch.tensor(getattr(row, name), dtype=torch.float32).reshape(-1, width) for row in rows]
        padded = pad_sequence(tensors, batch_first=True)
        groups.append(padded)
        masks.append(torch.arange(padded.shape[1])[None] < torch.tensor([len(t) for t in tensors])[:, None])
    return groups, masks


def test_mscn_native_scores_decode_to_wsp_logs_and_capture_masks(mscn_case):
    model, rows = mscn_case
    groups, masks = native_inputs(model, rows)
    with torch.no_grad():
        raw = model(groups, masks)[0].double().numpy()
    adapter = MSCNAdapter(model)
    expected = np.expm1(raw)
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), expected)
    names = [*adapter.get_patchable_bottlenecks(), *adapter.get_surgical_targets()]
    logs, captures = adapter.forward_with_hooks(rows, names)
    np.testing.assert_array_equal(logs, np.log(np.maximum(1., expected)))
    for index, name in enumerate(adapter.get_patchable_bottlenecks()):
        encoded = (model.sample_encoder, model.predicate_encoder, model.join_encoder)[index](groups[index])
        valid = masks[index].unsqueeze(-1)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1)
        torch.testing.assert_close(captures[name]["output"], pooled, rtol=0, atol=0)
        assert captures[name]["input"] is None
        assert captures[name]["valid_mask"].tolist() == [True, True]
    for name, mask in zip(("sample_encoder.2", "predicate_encoder.2", "join_encoder.2"), masks):
        assert torch.equal(captures[name]["valid_mask"], mask)
        assert captures[name]["input"].shape == (*mask.shape, model.hidden)
    assert captures["output"]["output"].shape == (2, 1)
    assert not model.training and all(not p.requires_grad for p in model.parameters())


def test_mscn_empty_sets_stay_empty_and_allow_pool_intervention(mscn_case):
    model, rows = mscn_case
    adapter = MSCNAdapter(model)
    singleton = [rows[1], rows[1]]
    names = ["predicate_pool", "join_pool", "predicate_encoder.2", "join_encoder.2", "hidden_layer"]
    _, before = adapter.forward_with_hooks(singleton, names)
    assert before["join_encoder.2"]["output"].shape == (2, 0, 4)
    assert before["predicate_encoder.2"]["valid_mask"].shape == (2, 0)
    assert not before["predicate_pool"]["output"].any()
    replacement = torch.full((2, 4), 2.)
    _, after = adapter.forward_with_hooks(singleton, names, {"predicate_pool": lambda _: replacement})
    torch.testing.assert_close(after["predicate_pool"]["output"], replacement)
    torch.testing.assert_close(after["hidden_layer"]["input"][:, 4:8], replacement)
    torch.testing.assert_close(after["hidden_layer"]["input"][:, :4], before["hidden_layer"]["input"][:, :4])
    torch.testing.assert_close(after["hidden_layer"]["input"][:, 8:], before["hidden_layer"]["input"][:, 8:])


def test_mscn_hooks_run_without_gradients_and_cleanup_after_failure(mscn_case):
    model, rows = mscn_case
    adapter = MSCNAdapter(model)
    reference = adapter.predict_cardinalities(rows)

    def replace_pool(output):
        assert not torch.is_grad_enabled() and not output.requires_grad
        return torch.full_like(output, 3.)

    with torch.enable_grad():
        _, changed = adapter.forward_with_hooks(rows, ["sample_pool"], {"sample_pool": replace_pool})
        np.testing.assert_array_equal(adapter.forward_with_hooks(rows, [], {"output": lambda out: out.fill_(-100.)})[0], [0., 0.])
    assert (changed["sample_pool"]["output"] == 3).all()
    for name in ("sample_pool", "output"):
        with pytest.raises(ValueError, match="matching the layer output"):
            adapter.forward_with_hooks(rows, [], {name: lambda out: out[:, :-1]})
        with pytest.raises(ValueError, match="nonfinite"):
            adapter.forward_with_hooks(rows, [], {name: lambda out: out.fill_(float("nan"))})
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
    assert all(parameter.grad is None for parameter in model.parameters())
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), reference)


@pytest.mark.parametrize("bad_value", [[[1., 2.]], [[1., float("nan"), 2.]], [1., 2., 3.]])
def test_mscn_rejects_invalid_input_shapes_and_values(mscn_case, bad_value):
    model, rows = mscn_case
    adapter = MSCNAdapter(model)
    with pytest.raises(ValueError, match="finite matrices"):
        adapter.predict_cardinalities([replace(rows[0], samples=bad_value)])
    with pytest.raises(ValueError, match="at least one"):
        adapter.predict_cardinalities([])
    with pytest.raises(ValueError, match="supported MSCN"):
        adapter.forward_with_hooks(rows, ["unknown"])


def test_mscn_checkpoint_binding_and_multilayer_exact_rollback(mscn_case, tmp_path):
    model, rows = mscn_case
    checkpoint = tmp_path / "mscn.pt"
    torch.save({"format": "mscn-doctor-v1", "source_sha256": "source-sha256",
                "config": asdict(model.config), "state_dict": model.state_dict()}, checkpoint)
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    kwargs = {"encoding_id": model.config.encoding_id, "source_sha256": "source-sha256"}
    adapter = MSCNAdapter.from_checkpoint(checkpoint, **kwargs)
    original = {name: value.clone() for name, value in adapter.model.state_dict().items()}
    reference = adapter.predict_cardinalities(rows)
    for name, layer in adapter.get_surgical_targets().items():
        delta = torch.full_like(layer.weight, .125, dtype=torch.float64)
        adapter.apply_delta(name, delta)
        adapter.apply_delta(name, delta)
        torch.testing.assert_close(layer.weight, original[name + ".weight"] + .25)
        with pytest.raises(ValueError, match="nonfinite"):
            adapter.apply_delta(name, delta.fill_(float("inf")))
    with pytest.raises(ValueError, match="outside"):
        adapter.apply_delta("unknown", torch.zeros(1))
    with pytest.raises(ValueError, match="matching"):
        adapter.apply_delta("output", torch.zeros(1))
    assert not np.array_equal(adapter.predict_cardinalities(rows), reference)
    adapter.rollback()
    adapter.rollback()
    assert all(torch.equal(value, original[name]) for name, value in adapter.model.state_dict().items())
    np.testing.assert_array_equal(adapter.predict_cardinalities(rows), reference)
    assert sha256(checkpoint.read_bytes()).hexdigest() == digest
    for key in kwargs:
        with pytest.raises(ValueError, match="source or feature encoding differs"):
            MSCNAdapter.from_checkpoint(checkpoint, **{**kwargs, key: "wrong"})


def test_mscn_shared_sandbox_capture_golden_gram_commit_and_rollback(mscn_case):
    model, rows = mscn_case
    adapter = MSCNAdapter(model)
    reference = {name: weight.clone() for name, weight in model.state_dict().items()}

    class Judge:
        preview_rows = judge_rows = len(rows)
        accepted = False

        def evaluate(self, patch_bytes):
            assert not torch.is_grad_enabled() and 0 < patch_bytes < 500_000
            assert not torch.equal(model.output.weight, reference["output.weight"])
            return {"status": "verified", "checks": {
                "numeric_integrity": True, "validation_improved": True,
                "golden_safe": self.accepted, "compact_static": True}}

    judge = Judge()
    box = SurgerySandbox(adapter, support=rows, golden=rows, judge=judge,
                         golden_occurrences=[2, 1], allowed_layers=["hidden_layer", "output"])
    captured = box.forward_capture(split="support", row_indices=[0, 1],
                                   layers=[*adapter.get_patchable_bottlenecks(), "output"])
    assert captured["status"] == "ok"
    gram = box.forward_capture(split="golden", row_indices=[0, 1],
                               layers=["sample_encoder.2"], golden_gram=True)
    assert gram["status"] == "ok" and gram["valid_token_occurrences"] == 5
    _, golden_capture = adapter.forward_with_hooks(rows, ["sample_encoder.2"])
    inputs = golden_capture["sample_encoder.2"]["input"].double()
    mask = golden_capture["sample_encoder.2"]["valid_mask"]
    weights = mask.double() * torch.tensor([2., 1.])[:, None]
    expected_gram = torch.einsum("bti,btj,bt->ij", inputs, inputs, weights) / weights.sum()
    np.testing.assert_allclose(box._handle(gram["golden_covariance"]), expected_gram.numpy(), rtol=1e-12, atol=1e-12)
    factors = box.run_python(handles={}, code="publish('left_head', np.ones((4, 1)))\n"
                            "publish('right_head', np.ones((1, 12)) * 0.02)\n"
                            "publish('left_output', np.ones((1, 1)))\n"
                            "publish('right_output', np.ones((1, 4)) * 0.02)")
    assert factors["status"] == "ok"
    handles = factors["handles"]
    patches = [{"layer": layer, "left": handles[left], "right": handles[right]} for layer, left, right in (
        ("hidden_layer", "left_head", "right_head"), ("output", "left_output", "right_output"))]
    assert box.apply_patch_and_judge(patches=patches)["code"] == "judge_rejected"
    assert all(torch.equal(weight, reference[name]) for name, weight in model.state_dict().items())
    judge.accepted = True
    assert box.apply_patch_and_judge(patches=patches)["status"] == "committed"
    patch = torch.load(BytesIO(box.committed_patch_bytes), weights_only=True)
    assert patch["schema"] == 2 and set(patch["layers"]) == {"hidden_layer", "output"}
    assert box.rollback()
    assert all(torch.equal(weight, reference[name]) for name, weight in model.state_dict().items())
