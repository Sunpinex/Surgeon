from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import pytest

from cardest_doctor import cli
from price.data import Example
from price.sql import parse_sql


def test_judge_models_do_not_receive_labels():
    example = Example(([], [], [], []), pg_estimate=21, cardinality=1234, filtered_cartesian_bound=2000)
    original = {"id": ("SELECT 1", 1234, example)}
    _, truth, inference = cli._judge_inputs(original)["id"]
    assert truth == 1234 and inference.cardinality is None
    assert inference.pg_estimate == 21 and inference.features is example.features
    assert inference.filtered_cartesian_bound == 2000
    assert original["id"][2].cardinality == 1234


def test_filtered_bounds_are_reusable_from_the_same_snapshot(tmp_path):
    args = SimpleNamespace(filtered_bounds=True, live_audit_cache=tmp_path / "counts.sqlite", audit_dir=tmp_path)
    query = parse_sql("SELECT COUNT(*) FROM title t, movie_info m WHERE t.id=m.movie_id AND t.kind_id=1")
    exact = SimpleNamespace(count=lambda single: {"title": 3, "movie_info": 11}[single.tables[0]])
    with cli._filtered_bounds(args, "a" * 64, exact) as bound:
        assert bound(query) == 33
    with cli._filtered_bounds(args, "a" * 64, None) as bound:
        assert bound(query) == 33


def test_no_final_read_before_promotion(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("attempted to load data before release")

    monkeypatch.setattr(cli, "_validated_development", forbidden)
    monkeypatch.setattr(cli, "read_records", forbidden)
    with pytest.raises(ValueError, match="sealed"):
        cli._final(SimpleNamespace(run_dir=tmp_path))
    assert not list(tmp_path.iterdir())


def test_cannot_change_physical_snapshot_at_final(tmp_path, monkeypatch):
    (tmp_path / "release.json").write_text(json.dumps({"local_snapshot_id": "a" * 64}))
    monkeypatch.setattr(cli, "read_records", lambda *_: pytest.fail("read the final workload"))
    with pytest.raises(ValueError, match="plan snapshot"):
        cli._final(SimpleNamespace(run_dir=tmp_path, local_snapshot_id="b" * 64))


def test_exclusive_release_is_complete_and_immutable(tmp_path):
    target = tmp_path / "release.json"
    def publish(i):
        try:
            cli._publish_once(target, {"release": i})
            return i
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        winners = [i for i in pool.map(publish, range(12)) if i is not None]
    assert len(winners) == 1
    assert json.loads(target.read_text()) == {"release": winners[0]}
    assert (target.stat().st_mode & 0o077) == 0
    assert list(tmp_path.iterdir()) == [target]
