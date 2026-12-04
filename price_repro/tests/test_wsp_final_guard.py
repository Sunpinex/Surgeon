from pathlib import Path
from types import SimpleNamespace

import pytest

from wsp_card.runs import gate3_run_final as final


def test_final_start_record_is_exclusive_and_pins_its_receipts(tmp_path):
    plan = tmp_path / "precommit.json"
    plan.write_text("frozen configuration")
    rehearsal = tmp_path / "rehearsal.json"
    rehearsal.write_text("verified validation")
    record = tmp_path / "day6-final-started.json"
    final._marker(record, plan, rehearsal)
    first = record.read_bytes()
    plan.write_text("different configuration")
    with pytest.raises(FileExistsError):
        final._marker(record, plan, rehearsal)
    assert record.read_bytes() == first


def test_incomplete_rehearsal_never_opens_the_frozen_role(tmp_path, monkeypatch):
    day1 = tmp_path / "day1"
    out = tmp_path / "prepared"
    out.mkdir()
    plan = out / "precommit.json"
    plan.write_text("frozen configuration")
    arms = {method: {"status": "verified"} for method in final._METHODS}
    sweep = {"0.1": {"status": "incomplete"}}
    final._write_json(out / "rehearsal.json", {
        "status": "rehearsed", "precommit_sha256": final._digest(plan),
        "arms": arms, "lambda_sweep": sweep,
    })
    monkeypatch.setattr(final, "_verified_plan", lambda args: {"lambda_sweep": sweep})
    monkeypatch.setattr(final, "_native_inputs", lambda args: pytest.fail("native release was attempted"))
    args = SimpleNamespace(day1=Path(day1), output=out)
    with pytest.raises(ValueError, match="complete matching"):
        final.evaluate(args, frozen=True)
    assert not (tmp_path / "day6-final-started.json").exists()


def test_evaluation_resumes_only_matching_arm_receipts(tmp_path, monkeypatch):
    calls = []
    result = {"status": "verified"}
    args = SimpleNamespace(batch_size=96)
    receipt = {"sha256": "expected artifact", "kind": "original"}
    data = SimpleNamespace(role="val_judge", evaluate=lambda *args, **kwargs: calls.append(kwargs) or result)
    monkeypatch.setattr(final, "_adapter", lambda *args: None)

    for _ in range(2):
        assert final._evaluate(args, data, {"price": receipt}, tmp_path, "same plan") == {"price": result}
    assert calls == [{"batch_size": 96, "patch_bytes": None}]
    with pytest.raises(ValueError, match="different configuration"):
        final._evaluate(args, data, {"price": receipt}, tmp_path, "changed plan")
