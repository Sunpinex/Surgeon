from io import BytesIO
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from wsp_card.agent.sandbox import SurgerySandbox
from wsp_card.agent.deepseek import DeepSeekError
from wsp_card.agent.deepseek_session import run_deepseek
from wsp_card.runs.gate2_assessment import assess_session


_CHECKS = {
    "numeric_integrity": True,
    "validation_improved": True,
    "golden_safe": True,
    "compact_static": True,
}


class Adapter:
    def __init__(self):
        self.layer = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.eye(2))
        self.initial = self.layer.weight.detach().clone()
        self.forward_sizes = []
        self.edits = 0
        self.rollbacks = 0
        self.fail_apply = False
        self.fail_rollback = False
        self.mutate_capture = False

    def get_surgical_targets(self):
        return {"t": self.layer}

    def get_patchable_bottlenecks(self):
        return ["s"]

    def forward_with_hooks(self, batch, layers, hook_fns=None):
        assert not torch.is_grad_enabled()
        self.forward_sizes.append(len(batch))
        captures = {}
        values = torch.tensor(batch, dtype=torch.float64)
        scores = values
        hooks = hook_fns or {}
        for layer in dict.fromkeys((*layers, *hooks)):
            if layer == "s":
                output = values[:, None].repeat(1, 2)
                mask = torch.ones(len(batch), dtype=torch.bool)
            else:
                tokens = 2 if len(batch) > 1 else 1
                output = values[:, None, None].repeat(1, tokens, 2)
                mask = torch.ones((len(batch), tokens), dtype=torch.bool)
            source = output if layer == "t" else None
            if layer in hooks:
                output = hooks[layer](output)
                scores = output.reshape(len(batch), -1)[:, 0]
            if layer in layers:
                captures[layer] = {"input": source, "output": output, "valid_mask": mask}
        if self.mutate_capture and hooks:
            self.layer.weight.fill_(99)
        return scores.numpy(), captures

    def apply_delta(self, layer, delta):
        assert not torch.is_grad_enabled() and layer == "t" and delta.dtype == torch.float64
        self.edits += 1
        self.layer.weight.add_(delta.to(self.layer.weight))
        if self.fail_apply:
            raise RuntimeError("SQL and path must stay private")

    def rollback(self):
        assert not torch.is_grad_enabled()
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("another private failure")
        self.layer.weight.copy_(self.initial)


class Judge:
    preview_rows = 1025
    judge_rows = 1024

    def __init__(self, adapter):
        self.adapter = adapter
        self.outcome = {"status": "verified", "checks": _CHECKS.copy()}
        self.previews = 0
        self.evaluations = 0
        self.modify = False
        self.preview_rejected = False

    def preview(self, hook_fns):
        self.previews += 1
        assert not torch.is_grad_enabled() and set(hook_fns) == {"s"}
        hidden = torch.tensor([[9., 2.], [-5., 8.], [2.5, 70.]])
        clipped = hook_fns["s"](hidden)
        torch.testing.assert_close(clipped, torch.tensor([[3., 2.], [1., 8.], [2.5, 70.]]))
        if self.modify:
            self.adapter.layer.weight.fill_(99)
        return {
            "status": "rejected" if self.preview_rejected else "verified",
            "metrics": {"validation": {"subquery": {"q_error": {"candidate": {"p99": 2.5}}}},
                        "sql": "SELECT private FROM hidden", "private_rows": {"id": 17}},
        }

    def evaluate(self, patch_bytes):
        self.evaluations += 1
        assert not torch.is_grad_enabled()
        assert type(patch_bytes) is int and 0 < patch_bytes < 500_000
        assert not torch.equal(self.adapter.layer.weight, self.adapter.initial)
        if self.modify:
            self.adapter.layer.weight.fill_(91)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def build(*, allowed_layers=("t",), support=tuple(range(2048)), **kwargs):
    adapter = Adapter()
    judge = Judge(adapter)
    box = SurgerySandbox(adapter, support=support, golden=(3., 6.), judge=judge,
                         allowed_layers=allowed_layers, **kwargs)
    return box, adapter, judge


def factors(box):
    result = box.run_python(code="publish('left', np.array([[0.5], [0.25]]))\n"
                                 "publish('right', np.array([[1, -1]]))", handles={})
    assert result["status"] == "ok"
    return result["handles"]


def clamp_args(box):
    result = box.run_python(code="publish('center', np.array([2., 0.]))\n"
                                 "publish('direction', np.array([3., 0.]))", handles={})
    assert result["status"] == "ok"
    return {"layer": "s", "limit": 1., **result["handles"]}


def test_capture_atomic_budget_shapes_and_partition_isolation():
    box, adapter, _ = build(max_units=3, support_truth=np.arange(2048),
                            golden_occurrences=(3, 1))
    assert box.describe() == {"rows": {"support": 2048, "golden": 2}, "targets": ["t"],
                              "bottlenecks": ["s"], "allowed_layers": ["t"],
                              "forward_cost": {"preview_hook": 2, "apply_patch_and_judge": 1},
                              "budget": {"used": 0, "remaining": 3}}
    for split, rows, layers in (
        ("val_judge", [0], ["s"]), ("frozen_test", [0], []), ("support", [0, 0], []),
        ("support", [2048], []), ("support", [False], []), ("support", [0], ["unknown"]),
    ):
        assert box.forward_capture(split=split, row_indices=rows, layers=layers)["code"] == "invalid_request"
    assert not adapter.forward_sizes
    with torch.enable_grad():
        result = box.forward_capture(split="support", row_indices=list(range(1025))[::-1], layers=["s", "t"])
    assert result["status"] == "ok" and result["budget"] == {"used": 2, "remaining": 1}
    assert adapter.forward_sizes == [1024, 1]
    assert result["summary"]["layers"]["t"]["shape"] == [1025, 2, 2]
    assert result["summary"]["layers"]["t"]["count"] == (1024 * 2 + 1) * 2
    assert result["captures"]["s"]["input"] is None
    assert result["captures"]["t"]["weight"]
    assert len(json.dumps(result, ensure_ascii=True, separators=(",", ":")).encode()) <= 3000
    indices = result["truth"]
    read = box.run_python(code="print(np.sum(STORE['t']))", handles={"t": indices})
    assert read["output"].strip() == str(float(sum(range(1025))))
    assert box.preview_hook(**clamp_args(box))["code"] == "budget_exhausted"
    golden = box.forward_capture(split="golden", row_indices=[0, 1], layers=[])
    assert "occurrences" in golden and "truth" not in golden
    assert box.forward_capture(split="support", row_indices=[0], layers=[])["code"] == "budget_exhausted"


def test_local_store_keeps_precision_and_has_no_partial_publish():
    box, _, _ = build(store_limit_bytes=24)
    result = box.run_python(code="publish('a', np.array([1.0000000000000002, 2.]))\n"
                                 "publish('b', np.array([1., 2.]))", handles={})
    assert result["code"] == "store_full"
    assert not box._store
    result = box.run_python(code="publish('v', np.array([1.0000000000000002]))", handles={})
    handle = result["handles"]["v"]
    assert box._store[handle].dtype == np.float64
    assert box._store[handle][0] == 1.0000000000000002
    assert not box._store[handle].flags.writeable
    assert box.run_python(code="x = STORE['another']", handles={"another": "h99"})["code"] == "invalid_handle"
    assert box.run_python(code="x.backward()", handles={})["code"] == "analysis_rejected"
    assert box.budget == {"used": 0, "remaining": 30}


def test_run_python_reads_declared_aliases_and_ids_with_alias_precedence():
    box, _, _ = build()
    handles = box._publish({"left": [1., 3.], "right": [5., 7.], "unbound": [9., 11.]})
    left, right, unbound = (handles[name] for name in ("left", "right", "unbound"))
    bound = {"left": left, "right": right}
    code = (f"key = '{left}'\n"
            f"print(np.mean(STORE['left']), np.mean(STORE[key]), np.mean(STORE['{right}']))")
    result = box.run_python(code=code, handles=bound)
    assert result["status"] == "ok" and result["output"].strip() == "2.0 2.0 6.0"

    result = box.run_python(code=f"print(np.mean(STORE['{left}']))", handles={"left": left, left: right})
    assert result["status"] == "ok" and result["output"].strip() == "6.0"
    result = box.run_python(code=f"print(np.mean(STORE['{unbound}']))", handles=bound)
    assert result["code"] == "analysis_rejected"
    assert box.budget == {"used": 0, "remaining": 30}


def test_run_python_rejection_reason_exposes_only_a_fixed_code():
    box, _, _ = build()
    result = box.run_python(code="private_function(923816)", handles={})
    assert result == {"status": "error", "code": "analysis_rejected", "analysis_reason": "unsupported_operation",
                      "budget": {"used": 0, "remaining": 30}}


def test_response_limit_accounts_for_unicode_and_keeps_public_handles(monkeypatch):
    from wsp_card.agent import analysis

    def verbose_script(code, handles, *, handle_aliases):
        return ("严" * 3000, {"value": np.array([1.0])})

    monkeypatch.setattr(analysis, "run_script", verbose_script)
    box, _, _ = build()
    result = box.run_python(code="summarize", handles={})
    assert result["status"] == "ok" and "value" in result["handles"]
    assert 0 < len(result["output"]) < 3000
    assert len(json.dumps(result, ensure_ascii=True, separators=(",", ":")).encode()) <= 3000


def test_centered_preview_has_no_weight_change_and_only_public_metrics():
    box, adapter, judge = build()
    request = clamp_args(box)
    result = box.preview_hook(**request)
    assert result["status"] == "ok" and result["budget"]["used"] == 2
    assert result["summary"] == {"validation": {"subquery": {"q_error": {"candidate": {"p99": 2.5}}}}}
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)
    judge.preview_rejected = True
    assert box.preview_hook(**request)["code"] == "preview_rejected"
    judge.modify = True
    assert box.preview_hook(**request)["code"] == "preview_failed"
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)
    assert adapter.rollbacks == 1 and judge.previews == 3
    request["layer"] = "t"
    assert box.preview_hook(**request)["code"] == "invalid_request"
    assert box.budget["used"] == 6


@pytest.mark.parametrize(
    "outcome,code",
    [
        ({"status": "verified", "checks": {**_CHECKS, "golden_safe": False}}, "judge_rejected"),
        ({"status": "verified", "checks": {**_CHECKS, "golden_safe": 1}}, "judge_failed"),
        ({"status": "rejected", "checks": _CHECKS}, "judge_rejected"),
        (RuntimeError("SQL and path must stay private"), "judge_failed"),
    ],
)
def test_failed_gates_and_judge_exception_rollback(outcome, code):
    box, adapter, judge = build()
    judge.outcome = outcome
    result = box.apply_patch_and_judge(layer="t", **factors(box))
    assert result["code"] == code
    assert "SQL" not in str(result) and result["budget"]["used"] == 1
    assert box.committed_patch_bytes is None and adapter.rollbacks == 1
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)


def test_no_mutation_without_diagnostic_permission_and_one_terminal_commit():
    blocked, adapter, _ = build(allowed_layers=())
    result = blocked.apply_patch_and_judge(layer="t", **factors(blocked))
    assert result["code"] == "diagnostic_permission_required"
    assert adapter.edits == 0 and blocked.budget["used"] == 0

    box, adapter, judge = build()
    patch = factors(box)
    assert box.apply_patch_and_judge(layer="t", **patch)["status"] == "committed"
    raw = box.committed_patch_bytes
    artifact = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    assert set(artifact) == {"layer", "left", "right"} and artifact["layer"] == "t"
    torch.testing.assert_close(adapter.layer.weight,
                               adapter.initial + (artifact["left"] @ artifact["right"]).float())
    assert adapter.edits == judge.evaluations == 1
    assert box.apply_patch_and_judge(layer="t", **patch)["code"] == "sandbox_committed"
    assert box.run_python(code="1", handles={})["code"] == "sandbox_committed"
    assert box.rollback() and box.committed_patch_bytes is None
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)
    assert box.apply_patch_and_judge(layer="t", **patch)["code"] == "sandbox_closed"


def test_partial_apply_and_failed_adapter_rollback_are_fail_closed():
    box, adapter, judge = build()
    adapter.fail_apply = adapter.fail_rollback = True
    patch = factors(box)
    result = box.apply_patch_and_judge(layer="t", **patch)
    assert result["code"] == "rollback_failed"
    assert judge.evaluations == 0 and box.committed_patch_bytes is None
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)
    assert box.apply_patch_and_judge(layer="t", **patch)["code"] == "sandbox_closed"


def test_judge_cannot_commit_a_different_weight_from_its_artifact():
    box, adapter, judge = build()
    judge.modify = True
    result = box.apply_patch_and_judge(layer="t", **factors(box))
    assert result["code"] == "judge_failed" and box.committed_patch_bytes is None
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)


def test_feature_only_golden_and_calibration_metadata_required():
    adapter = Adapter()
    with pytest.raises(ValueError, match="features only"):
        SurgerySandbox(adapter, support=[], golden=[{"cardinality": 1}], judge=Judge(adapter))
    with pytest.raises(ValueError, match="nonnegative number per row"):
        build(support=(2.,), support_truth=(2., 4.))
    with pytest.raises(ValueError, match="positive integers"):
        build(golden_occurrences=(1, 0))


def test_support_range_handle_pairwise_subset_and_structure_lookup():
    pairwise = np.array([[0., 2., .01], [2., 0., 2.], [.01, 2., 0.]])
    box, adapter, _ = build(
        support=(1., 2., 3.), support_truth=(5., 6., 7.),
        support_metadata={"structure": (0, 1, 0), "mean_l1": pairwise, "num_joins": (2, 4, 2)},
        support_structures={0: {"tables": ("people", "teams"), "filter_columns": ("teams.year",)},
                            1: {"tables": ("parks", "teams"), "filter_columns": ("parks.name",)}},
    )
    assert box.describe()["support_metadata"] == ["mean_l1", "num_joins", "structure"]
    assert not box._store
    lookup = box.forward_capture(split="support", row_indices=[], layers=[], structure_ids=[1])
    assert lookup["structures"] == {
        "1": {"tables": ("parks", "teams"), "filter_columns": ("parks.name",)}
    }
    published = box.run_python(code="publish('top', np.array([1]))", handles={})
    selected_ids = published["handles"]["top"]
    assert box.forward_capture(split="support", row_indices=[], layers=[], structure_ids=selected_ids) == lookup
    invalid = box._publish({"fractional": [1.5], "unknown": [2], "duplicate": [1, 1], "boolean": [True],
                            "matrix": [[1]], "empty": [], "oversized": [1] * 17})
    for bad in ([-1], [0, 0], [True]):
        assert box.forward_capture(split="support", row_indices=[], layers=[], structure_ids=bad)["code"] == "invalid_request"
    for bad in (*invalid.values(), "h999"):
        assert box.forward_capture(split="support", row_indices=[], layers=[], structure_ids=bad)["code"] == "invalid_request"
    for split, rows, layers in (("golden", [], []), ("support", [0], []), ("support", [], ["t"])):
        for ids in ([1], selected_ids):
            blocked = box.forward_capture(split=split, row_indices=rows, layers=layers, structure_ids=ids)
            assert blocked["code"] == "invalid_request"
    assert not adapter.forward_sizes and box.budget["used"] == 0

    ranged = box.forward_capture(split="support", row_indices={"start": 1, "stop": 3}, layers=[])
    assert ranged["status"] == "ok" and ranged["rows"] == 2
    np.testing.assert_array_equal(box._handle(ranged["truth"]), [6., 7.])
    np.testing.assert_array_equal(box._handle(ranged["metadata"]["num_joins"]), [4, 2])
    selected = box._publish({"row_selection": [2, 0]})["row_selection"]
    result = box.forward_capture(split="support", row_indices=selected, layers=[])
    np.testing.assert_array_equal(box._handle(result["metadata"]["mean_l1"]), pairwise[np.ix_([2, 0], [2, 0])])
    assert box.forward_capture(split="support", row_indices={"start": 0, "stop": 4}, layers=[])["code"] == "invalid_request"
    invalid = box._publish({"not_integral": [2., 1.5]})["not_integral"]
    assert box.forward_capture(split="support", row_indices=invalid, layers=[])["code"] == "invalid_request"
    golden = box.forward_capture(split="golden", row_indices=[0], layers=[])
    assert "metadata" not in golden and "truth" not in golden
    assert box.budget["used"] == 3


def test_support_interventions_preserve_weights_and_are_budgeted():
    box, adapter, _ = build(support=(1., 2., 3.))
    handle = box._publish({"replacement": [[7., 0.], [8., 1.]], "vector": [1., 2.]})
    replace = {"layer": "s", "operation": "replace", "values": handle["replacement"]}
    altered = box.forward_capture(split="support", row_indices=[2, 0], layers=["s"], intervention=replace)
    assert altered["status"] == "ok"
    np.testing.assert_array_equal(box._handle(altered["predictions"]), [7., 8.])
    add = {"layer": "t", "operation": "add", "values": handle["replacement"]}
    altered = box.forward_capture(split="support", row_indices=[2, 0], layers=["t"], intervention=add)
    np.testing.assert_array_equal(box._handle(altered["captures"]["t"]["output"]),
                                  [[[10, 3], [3, 3]], [[9, 2], [1, 1]]])
    add["values"] = handle["vector"]
    broadcast = box.forward_capture(split="support", row_indices=[2, 0], layers=["t", "s"],
                                    intervention=add, first_token=True)
    np.testing.assert_array_equal(box._handle(broadcast["captures"]["t"]["output"]), [[[4, 5]], [[2, 3]]])
    np.testing.assert_array_equal(box._handle(broadcast["captures"]["t"]["valid_mask"]), [[True], [True]])
    assert box._handle(broadcast["captures"]["s"]["output"]).shape == (2, 2)
    assert box.forward_capture(split="golden", row_indices=[0, 1], layers=[], first_token=True)["code"] == "invalid_request"
    blocked = box.forward_capture(split="golden", row_indices=[0, 1], layers=[], intervention=replace)
    assert blocked["code"] == "invalid_request" and box.budget["used"] == 3
    adapter.mutate_capture = True
    unpublished = set(box._store)
    caught = box.forward_capture(split="support", row_indices=[2, 0], layers=["s"], intervention=replace)
    assert caught["code"] == "capture_failed" and box.budget["used"] == 4
    assert set(box._store) == unpublished and adapter.edits == 0
    torch.testing.assert_close(adapter.layer.weight, adapter.initial)


def test_golden_covariance_uses_valid_tokens_and_occurrences_without_storing_activations(monkeypatch):
    from wsp_card.agent import sandbox

    class MaskedAdapter(Adapter):
        def forward_with_hooks(self, batch, layers, hook_fns=None):
            scores, captures = super().forward_with_hooks(batch, layers, hook_fns)
            if len(batch) > 1:
                captures["t"]["valid_mask"][0, 1] = False
            return scores, captures

    monkeypatch.setattr(sandbox, "_GRAM_BATCH_ROWS", 2)
    adapter = MaskedAdapter()
    box = SurgerySandbox(adapter, support=(1.,), golden=(3., 6., 9.), golden_occurrences=(3, 1, 2),
                         judge=Judge(adapter))
    result = box.forward_capture(split="golden", row_indices={"start": 0, "stop": 3}, layers=["t"], golden_gram=True)
    assert result["status"] == "ok" and result["valid_token_occurrences"] == 7 and result["rows"] == 3
    assert adapter.forward_sizes == [2, 1] and box.budget["used"] == 1
    assert set(box._store) == {result["golden_covariance"]}
    np.testing.assert_allclose(box._handle(result["golden_covariance"]), np.full((2, 2), (27 + 72 + 162) / 7))
    assert box.forward_capture(split="support", row_indices=[0], layers=["t"], golden_gram=True)["code"] == "invalid_request"
    assert box.forward_capture(split="golden", row_indices=[0], layers=["s"], golden_gram=True)["code"] == "invalid_request"


def test_private_write_authorization_does_not_identify_arm_in_inventory():
    allowed, _, _ = build()
    blocked, adapter, judge = build(write_authorized=False)
    assert allowed.describe() == blocked.describe()
    assert blocked.apply_patch_and_judge(layer="t", **factors(blocked))["code"] == "diagnostic_permission_required"
    assert adapter.edits == judge.evaluations == blocked.budget["used"] == 0


def test_multilayer_patch_atomic_commit_rollback_and_first_token_golden_gram():
    class TwoLayerAdapter(Adapter):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor([[1.0, 2.0]]))
            self.head_initial = self.head.weight.detach().clone()

        def get_surgical_targets(self):
            return {"t": self.layer, "h": self.head}

        def apply_delta(self, layer_name, delta_W):
            self.edits += 1
            target = self.get_surgical_targets()[layer_name]
            target.weight.data.add_(delta_W.to(target.weight))

        def rollback(self):
            self.rollbacks += 1
            self.layer.weight.data.copy_(self.initial)
            self.head.weight.data.copy_(self.head_initial)

    adapter = TwoLayerAdapter()
    judge = Judge(adapter)
    box = SurgerySandbox(
        adapter, support=(1., 2.), golden=(3., 6.), golden_occurrences=(3, 1),
        judge=judge, allowed_layers=("t", "h"),
    )

    # first_token=True works with golden_gram=True and computes token-0 weighted Gram only
    gram_t0 = box.forward_capture(split="golden", row_indices=[0, 1], layers=["t"], golden_gram=True, first_token=True)
    assert gram_t0["status"] == "ok" and gram_t0["valid_token_occurrences"] == 4
    np.testing.assert_allclose(box._handle(gram_t0["golden_covariance"]), np.full((2, 2), (3 * 9 + 1 * 36) / 4))

    handles = box._publish({
        "lt": [[0.5], [0.25]], "rt": [[1.0, 0.0]],
        "lh": [[0.2]], "rh": [[0.5, -0.5]],
    })
    two_layer = [
        {"layer": "t", "left": handles["lt"], "right": handles["rt"]},
        {"layer": "h", "left": handles["lh"], "right": handles["rh"]},
    ]

    # Duplicate layer or mixing single & multi arguments is rejected with 0 cost
    used_before = box.budget["used"]
    assert box.apply_patch_and_judge(patches=[two_layer[0], two_layer[0]])["code"] == "invalid_request"
    assert box.apply_patch_and_judge(layer="t", patches=two_layer)["code"] == "invalid_request"
    assert box.budget["used"] == used_before

    # Unauthorized second layer is blocked before charging budget
    restricted = SurgerySandbox(
        adapter, support=(1., 2.), golden=(3., 6.), golden_occurrences=(3, 1),
        judge=judge, allowed_layers=("t",),
    )
    rh = restricted._publish({"lt": [[0.5], [0.25]], "rt": [[1.0, 0.0]], "lh": [[0.2]], "rh": [[0.5, -0.5]]})
    denied = restricted.apply_patch_and_judge(patches=[
        {"layer": "t", "left": rh["lt"], "right": rh["rt"]},
        {"layer": "h", "left": rh["lh"], "right": rh["rh"]},
    ])
    assert denied["status"] == "rejected" and denied["code"] == "diagnostic_permission_required"
    assert restricted.budget["used"] == 0

    # Rejected judge check must atomically roll back BOTH layers
    judge.outcome = {"status": "rejected", "checks": {**_CHECKS, "golden_safe": False}}
    rejected = box.apply_patch_and_judge(patches=two_layer)
    assert rejected["status"] == "rejected" and rejected["code"] == "judge_rejected"
    assert torch.equal(adapter.layer.weight, adapter.initial)
    assert torch.equal(adapter.head.weight, adapter.head_initial)

    # Verified judge check commits BOTH layers and serializes schema 2 multi-layer patch
    judge.outcome = {"status": "verified", "checks": _CHECKS.copy()}
    committed = box.apply_patch_and_judge(patches=two_layer)
    assert committed["status"] == "committed" and committed["patch_bytes"] == len(box.committed_patch_bytes)
    assert not torch.equal(adapter.layer.weight, adapter.initial)
    assert not torch.equal(adapter.head.weight, adapter.head_initial)
    blob = torch.load(BytesIO(box.committed_patch_bytes), map_location="cpu", weights_only=True)
    assert blob["schema"] == 2 and set(blob["layers"]) == {"t", "h"}
    assert box.rollback() is True
    assert torch.equal(adapter.layer.weight, adapter.initial)
    assert torch.equal(adapter.head.weight, adapter.head_initial)


def test_batched_add_intervention_allows_duplicate_support_rows_for_fd_probes():
    box, _, _ = build(support=(1., 2., 3.))
    handles = box._publish({
        "rows": [0, 2, 0, 2],
        "offsets": [[-1., 0.], [-1., 0.], [1., 0.], [1., 0.]],
    })
    probe = box.forward_capture(
        split="support",
        row_indices=handles["rows"],
        layers=["t"],
        intervention={"layer": "t", "operation": "add", "values": handles["offsets"]},
        first_token=True,
    )
    assert probe["status"] == "ok" and probe["rows"] == 4 and box.budget["used"] == 1
    assert "metadata" not in probe and "truth" not in probe
    out = box._handle(probe["captures"]["t"]["output"])[:, 0, 0]
    np.testing.assert_allclose(out, [0., 2., 2., 4.])

    # Duplicate rows remain rejected without an add intervention or under replace
    dup_plain = box.forward_capture(split="support", row_indices=handles["rows"], layers=["t"])
    assert dup_plain["code"] == "invalid_request"
    dup_rep = box.forward_capture(
        split="support", row_indices=handles["rows"], layers=["s"],
        intervention={"layer": "s", "operation": "replace", "values": handles["offsets"]},
    )
    assert dup_rep["code"] == "invalid_request"




def score(**overrides):
    return {"subquery_q_p99": 8.0, "root_q_p99": 6.0, "root_p_p99": 4.0,
            "baseline_subquery_q_p99": 10.0, "baseline_root_q_p99": 7.0, "baseline_root_p_p99": 5.0,
            "golden_count": 700, "golden_regressions": 0, "golden_q_p50_ratio": 1.0, **overrides}


class FeedbackClient:
    model = "scripted"

    def __init__(self, trace, adapter, ending):
        self.trace = trace
        self.adapter = adapter
        self.ending = ending
        self.round = 0

    def complete(self, messages, schema):
        def tool_call(name, args, suffix=""):
            return {"id": f"call{self.round}{suffix}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}

        self.round += 1
        replies = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        assert all(len(m["content"].encode()) < 3000 for m in messages if m["role"] == "tool")
        assert torch.equal(self.adapter.initial, self.adapter.layer.weight)
        rows = {"row_indices": [0, 1], "split": "support"}
        if self.round == 1:
            calls = [tool_call("forward_capture", {**rows, "layers": ["s"]})]
        elif self.round == 2:
            output = replies[0]["captures"]["s"]["output"]
            calls = [tool_call("forward_capture", {**rows, "layers": [], "intervention": {
                "layer": "s", "operation": "replace", "values": output}}),
                     tool_call("forward_capture", {"split": "golden", "row_indices": [0, 1],
                               "layers": ["t"], "golden_gram": True}, "g")]
        elif self.round == 3:
            code = ("publish('l', np.mean(p) * np.array([[1.0],[0.5]]))\n"
                    "publish('r', np.mean(g) * np.array([[1.0, -1.0]]))\n"
                    "print('GO', 0.1, 0.6, 0.4)")
            calls = [tool_call("run_python", {"handles": {"p": replies[1]["predictions"],
                               "g": replies[2]["golden_covariance"]}, "code": code})]
        elif self.round == 4:
            handles = replies[3]["handles"]
            args = {"layer": "t", "left": handles["l"], "right": handles["r"]}
            calls = [tool_call("apply_patch_and_judge", args), tool_call("apply_patch_and_judge", args, "again")]
        elif self.round == 5:
            assert replies[-1]["code"] == "next_provider_round_required"
            if self.ending == "recovery":
                assert replies[-2]["status"] == "rejected" and replies[-2]["score"] == score(golden_regressions=1)
                assert not self.trace.with_name("attempt-1.zip").exists()
            else:
                assert replies[-2]["status"] == "incumbent" and replies[-2]["score"] == score()
                with ZipFile(self.trace.with_name("attempt-1.zip")) as archive:
                    retained = json.loads(archive.read("receipt.json"))
                    assert retained["result"] == replies[-2]
                    assert retained["factors"][0]["right_sources"] == ["full_golden_gram:t", "golden"]
                    assert sha256(archive.read("patch.pt")).hexdigest() == replies[-2]["patch_sha256"]
            if self.ending == "timeout":
                raise DeepSeekError("private diagnostic", code="provider_timeout")
            calls = [tool_call("run_python", {"handles": {"l": replies[3]["handles"]["l"]},
                                "code": "publish('l2', l * 0.5)"})]
        else:
            calls = [tool_call("apply_patch_and_judge", {"layer": "t", "left": replies[-1]["handles"]["l2"],
                                                         "right": replies[3]["handles"]["r"]})]
        return {"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": calls}


@pytest.mark.parametrize("change,selected,ending", [
    ({"subquery_q_p99": 7.0}, 2, "normal"),
    ({"root_p_p99": 3.0}, 2, "normal"),
    ({}, 1, "normal"),
    ({"subquery_q_p99": 7.0, "root_p_p99": 4.5}, 1, "normal"),
    ({"root_q_p99": 7.5}, 1, "normal"),
    ({"golden_regressions": 1}, 1, "normal"),
    ({}, 1, "timeout"),
    ({}, 1, "judge_timeout"),
    ({}, 2, "recovery"),
])
def test_feedback_selection_clean_trials_and_durable_lineage(tmp_path, change, selected, ending):
    box, adapter, judge = build(max_units=45, max_judge_attempts=2, support=(1., 2.), golden_occurrences=(1, 1))
    trial_weights = []

    def evaluate(patch_bytes):
        trial_weights.append(adapter.layer.weight.detach().clone())
        if len(trial_weights) == 2 and ending == "judge_timeout":
            raise TimeoutError("private SQL diagnostic")
        aggregate = score(**change) if len(trial_weights) == 2 else score()
        if len(trial_weights) == 1 and ending == "recovery":
            aggregate["golden_regressions"] = 1
        return {"status": "verified", "checks": _CHECKS, "score": {**aggregate, "uid": 12345},
                "metrics": {"sql": "private", "statement_id": 12345}}

    judge.evaluate = evaluate
    trace = tmp_path / "trace.jsonl"
    result = run_deepseek(box, FeedbackClient(trace, adapter, ending), mission="Synthetic feedback trial.",
                          trace_path=trace, max_calls=40)
    assert result["status"] == "committed" and result["selected_attempt"] == selected
    assert result["judge_rounds"] == ([4] if ending == "timeout" else [4, 6])
    assert result["judge_attempts"] == len(trial_weights)
    assert sum(result["budget"].values()) == 45
    assert result["stop_reason"] == ("provider_error" if ending == "timeout" else "judge_limit")
    if len(trial_weights) == 2:
        torch.testing.assert_close(trial_weights[1] - adapter.initial, (trial_weights[0] - adapter.initial) * .5)
    torch.testing.assert_close(adapter.layer.weight, trial_weights[selected - 1])
    patch = tmp_path / "candidate-patch.pt"
    assert sha256(patch.read_bytes()).hexdigest() == result["patch_sha256"]
    with ZipFile(tmp_path / f"attempt-{selected}.zip") as archive:
        assert archive.read("patch.pt") == patch.read_bytes()
    assert "12345" not in trace.read_text() and "private" not in trace.read_text()
    assessment = assess_session("positive", result, trace, patch, expected_golden_rows=2)
    assert assessment["status"] == "passed", assessment
    assert box.rollback() and torch.equal(adapter.layer.weight, adapter.initial)
    if selected == 2 and ending != "recovery":
        first = tmp_path / "attempt-1.zip"
        first.write_bytes(b"damaged")
        assert assess_session("positive", result, trace, patch)["status"] == "failed"


def test_feedback_lineage_checks_each_published_output_even_with_unrelated_gram_reads():
    box, _, judge = build(max_units=45, max_judge_attempts=2, support=(1., 2.), golden_occurrences=(1, 1))
    assert box.describe()["max_judge_attempts"] == 2
    blocked, _, _ = build(max_units=45, max_judge_attempts=2, support=(1., 2.), golden_occurrences=(1, 1),
                           write_authorized=False)
    assert blocked.describe() == box.describe()
    support = box.forward_capture(split="support", row_indices=[0, 1], layers=[])["predictions"]
    gram = box.forward_capture(split="golden", row_indices=[0, 1], layers=["t"], golden_gram=True)["golden_covariance"]
    outputs = box.run_python(handles={"p": support, "g": gram}, code=(
        "print(np.mean(g))\npublish('left', np.mean(p)*np.array([[1.0],[0.5]]))\n"
        "publish('right', np.array([[1.0,-1.0]]))"))["handles"]
    assert box.apply_patch_and_judge(layer="t", **outputs)["code"] == "factor_lineage_required"
    assert judge.evaluations == 0
    assert box.preview_hook(layer="s", center="h1", direction="h1", limit=1)["code"] == (
        "validation_feedback_requires_full_candidate"
    )
    assert judge.previews == 0


def test_opt_in_budgets_and_blind_negative_step_bound(tmp_path):
    with pytest.raises(ValueError):
        build(max_units=46)
    with pytest.raises(ValueError):
        build(max_judge_attempts=3)
    box, _, _ = build(max_units=45, max_judge_attempts=2, write_authorized=False)

    class Client:
        model = "scripted"

        def complete(self, messages, schema):
            return {"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": [
                {"id": "step", "type": "function", "function": {"name": "undefined", "arguments": "{}"}}]}

    trace = tmp_path / "trace.jsonl"
    with pytest.raises(ValueError):
        run_deepseek(box, Client(), trace_path=trace, mission="Synthetic refusal.", max_calls=41)
    result = run_deepseek(box, Client(), trace_path=trace, mission="Synthetic refusal.", max_calls=40)
    assert result["status"] == "refusal_step_limit" and result["calls"] == 7 and result["rounds"] == 8
    assert not list(tmp_path.glob("*.zip")) and not list(tmp_path.glob("*.pt"))


def test_fast_screen_patch_charges_low_budget_and_rolls_back():
    seen_calls = []

    def screen(adapter, patch_bytes):
        seen_calls.append(patch_bytes)
        return {"subquery_q_p99": 42.5, "golden_q_p50_ratio": 1.003}

    box, adapter, judge = build(max_units=20, fast_screen_fn=screen, fast_screen_cost=2)
    assert box.describe()["forward_cost"]["fast_screen_patch"] == 2
    patch = factors(box)
    before = box.budget["used"]
    res = box.fast_screen_patch(layer="t", **patch)
    assert res["status"] == "ok"
    assert res["summary"]["subquery_q_p99"] == 42.5
    assert box.budget["used"] == before + 2
    assert len(seen_calls) == 1
    assert judge.evaluations == 0
    # Unconditional rollback must preserve original weights bit-for-bit
    assert torch.equal(adapter.layer.weight, adapter.initial)


def test_neuro_symbolic_pathology_and_solver_tools_work_end_to_end(tmp_path):
    from tests.test_wsp_pipeline import _PreFusionToyAdapter, _PreFusionToyModel, _make_positive_toy_dataset

    torch.manual_seed(61)
    adapter = _PreFusionToyAdapter(_PreFusionToyModel())
    rows, golden_x, golden_occ = _make_positive_toy_dataset(adapter, seed=61)
    before = {k: v.weight.detach().clone() for k, v in adapter.get_surgical_targets().items()}

    class _DualJudge:
        preview_rows = 64
        judge_rows = 1024

        def preview(self, hook_fns):
            return {"status": "rejected", "numeric_integrity": True}

        def evaluate(self, patch_bytes):
            return {
                "status": "verified",
                "checks": _CHECKS.copy(),
                "score": {
                    "subquery_q_p99": 8.0, "baseline_subquery_q_p99": 30.0,
                    "root_q_p99": 7.0, "baseline_root_q_p99": 32.0,
                    "root_p_p99": 1.1, "baseline_root_p_p99": 2.1,
                    "golden_regressions": 0, "golden_count": 700, "golden_q_p50_ratio": 1.0,
                },
            }

    structs = np.zeros(len(rows), dtype=np.float64)
    box = SurgerySandbox(
        adapter,
        support=[r.example for r in rows],
        golden=golden_x,
        judge=_DualJudge(),
        max_units=30,
        allowed_layers=("linear", "output", "final_linear2"),
        support_truth=np.array([r.truth for r in rows], dtype=np.float64),
        golden_occurrences=np.array(golden_occ, dtype=np.float64),
        support_metadata={"structure": structs},
        support_structures={0: {"tables": ["t1", "t2"], "filter_columns": ["c1"]}},
        write_authorized=True,
        max_judge_attempts=2,
        support_rows=rows,
    )
    inv = box.describe()
    assert inv["forward_cost"]["inspect_subgraph_pathology"] == 1
    assert inv["forward_cost"]["solve_weighted_prefusion_stage"] == 2

    # 1. Inspect pathology returns GO
    path_res = box.inspect_subgraph_pathology(min_width=2, error_threshold=1.2, top_k=6)
    assert path_res["status"] == "ok"
    assert path_res["diagnostic_verdict"] == "GO"
    assert len(path_res["groups"]) >= 1
    assert path_res["groups"][0]["iii"] == 0.0

    # 2. Solve weighted pre-fusion cascade returns valid compact low-rank handles & rolls back
    solve_res = box.solve_weighted_prefusion_stage(
        mode="pre_fusion_cascade",
        layers=["linear", "output"],
        width_weight_power=1.0,
        tail_weight_beta=0.5,
        lam_rel=1e-4,
        mu_rel=0.15,
        rank=4,
    )
    assert solve_res["status"] == "ok"
    assert 0 < solve_res["patch_bytes"] < 500_000
    assert len(solve_res["patches"]) == 2
    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])

    # 3. Published solver factors pass FactorLineage and dual apply_patch_and_judge!
    judge_res = box.apply_patch_and_judge(patches=solve_res["patches"])
    assert judge_res["status"] == "incumbent"
    assert box.incumbent is not None
    # Weights remain clean until finalize_selection
    for name, layer in adapter.get_surgical_targets().items():
        assert torch.equal(layer.weight, before[name])


