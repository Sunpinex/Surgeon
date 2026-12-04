import json

import pytest

from benchmarks.export_plans import export_plans


WORKLOAD = """select count(*) from a,b where a.id=b.id;||5||@0-0@
/* (a) */ SELECT COUNT(*) FROM a;||10||@0-1@
/* (a, b) */ SELECT COUNT(*) FROM a, b WHERE a.id=b.id;||5||@0-2@
select count(*) from c,d where c.id=d.id;||7||@1-0@
"""


def write_predictions(path, pairs):
    with path.open("w") as stream:
        for tag, estimate in pairs:
            print(json.dumps({"source": "genome/workloads.sql", "id": tag, "estimate": estimate}), file=stream)


def test_alignment_and_unmatched_fallback(tmp_path):
    pred, full, out = (tmp_path / name for name in ("pred.jsonl", "workloads_all.sql", "plan.sql"))
    full.write_text(WORKLOAD)
    write_predictions(pred, [("@1-0@", 12), ("@0-0@", 4.5), ("@0-2@", 2)])
    assert export_plans(pred, full, out) == {"rows": 4, "matched": 3, "fallback_single": 1, "fallback_other": 0}
    expected = [f"{sql}||{true}||{est}||{tag}" for line, est in zip(WORKLOAD.splitlines(), [4.5, -1, 2, 12])
                for sql, true, tag in [line.rsplit("||", 2)]]
    assert out.read_text().splitlines() == expected


@pytest.mark.parametrize("pairs,match", [
    ([("@0-2@", 1), ("@0-2@", 5)], "duplicate prediction"),
    ([("@2-0@", 1)], "prediction tags absent"),
    ([(1, 8)], "original @query-subquery@"),
    ([("@0-0@", -1)], "nonnegative"),
    ([("@0-0@", float("nan"))], "finite"),
])
def test_invalid_predictions_keep_previous_output(tmp_path, pairs, match):
    pred, full, out = (tmp_path / name for name in ("pred.jsonl", "workloads_all.sql", "plan.sql"))
    full.write_text(WORKLOAD)
    out.write_text("previous run")
    write_predictions(pred, pairs)
    with pytest.raises(ValueError, match=match):
        export_plans(pred, full, out)
    assert out.read_text() == "previous run"


def test_duplicate_workload_tag(tmp_path):
    pred, full, out = (tmp_path / name for name in ("pred.jsonl", "workloads_all.sql", "plan.sql"))
    full.write_text(WORKLOAD + WORKLOAD.splitlines()[0] + "\n")
    write_predictions(pred, [("@0-0@", 6)])
    with pytest.raises(ValueError, match="duplicate workload tag"):
        export_plans(pred, full, out)
