import json
from pathlib import Path

import pytest

from cardest_doctor.datasets import (
    Candidate, EXPERIMENT_MANIFEST_SHA, choose_visible, partition_groups, query_keys, verify,
)
from price.sql import parse_sql


def test_template_normalizes_alias_join_order_constants_and_equalities():
    a = parse_sql("SELECT count(*) FROM a x,b y,c z WHERE y.k=x.k AND z.k=y.k AND x.t=3")
    b = parse_sql("SELECT count(*) FROM c q JOIN a j ON q.k=j.k JOIN b v ON v.k=q.k WHERE 3.0=j.t")
    c = parse_sql("SELECT count(*) FROM a,b,c WHERE c.k=a.k AND a.k=b.k AND a.t=4")
    assert query_keys(a) == query_keys(b)
    assert query_keys(c)[0] != query_keys(a)[0]
    assert query_keys(c)[1:] == query_keys(a)[1:]


def test_partition_never_splits_relation_sets_and_golden_matches_quantiles():
    groups = {}
    for idx in range(12):
        g = ("a", str(idx))
        groups[g] = [Candidate(None, f"{idx}-{j}", f"template-{idx}", g, (), 1+j/10)
                     for j in range(20)]
    visible, blind = partition_groups(groups, 42, 40, 120)
    assert not set(r.tables for r in visible) & set(r.tables for r in blind)
    support, golden, cuts = choose_visible(visible, 42, 30, 30)
    assert len(support) == len(golden) == 30
    assert not set(r.key for r in support) & set(r.key for r in golden)
    assert all(cuts["p10"] <= r.qerror <= cuts["p70"] for r in golden)
    assert sum(r.qerror >= cuts["p90"] for r in support) >= 6


def test_artifact_manifest_commitment_and_no_final_labels(tmp_path):
    base = Path(__file__).resolve().parents[1] / "doctor_runs/imdb/data"
    if not base.exists():
        pytest.skip("frozen experiment data not installed")
    m = verify(base, EXPERIMENT_MANIFEST_SHA)
    assert [m["subsets"][s]["count"] for s in ("support", "golden", "blind")] == [600,600,500]
    seal = json.loads((base/"final.seal.json").read_text())
    assert seal["records"] == 70
    assert not any(key in seal for key in ("sql", "cardinality", "baseline_qerror"))
    (tmp_path/"manifest.json").write_text((base/"manifest.json").read_text()+" ")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path, EXPERIMENT_MANIFEST_SHA)
    for name in ("manifest.json", "support.jsonl", "golden.jsonl"):
        (tmp_path / name).write_bytes((base / name).read_bytes())
    assert verify(tmp_path, EXPERIMENT_MANIFEST_SHA, visible_only=True) == m
    with pytest.raises(FileNotFoundError, match="blind.jsonl"):
        verify(tmp_path, EXPERIMENT_MANIFEST_SHA)


def test_visible_raw_probes_on_distinct_public_splits():
    from cardest_doctor.integration.raw_data import EXPECTED_ROWS, probes, quote, literal
    assert len(EXPECTED_ROWS) == 21
    assert EXPECTED_ROWS["title"] == 2528312
    assert quote('a"b') == '"a""b"'
    assert literal("a'b") == "'a''b'"
    base = Path(__file__).resolve().parents[1] / "doctor_runs/imdb/data"
    if not base.exists():
        pytest.skip("experiment files not installed")
    selected = probes(base)
    assert [role for role, row in selected] == ["support"] * 4 + ["golden"] * 4
    assert len({row["id"] for _, row in selected}) == 8
    assert all(len(parse_sql(row["sql"]).tables) == 2 for _,row in selected)
