from hashlib import sha256
import json

import pytest

from cardest_doctor.integration.workload_profile import describe_imdb_workload


def test_workload_profile_uses_only_aggregate_structure():
    sql = [
        "SELECT COUNT(*) FROM title secret, movie_info m, movie_companies c "
        "WHERE secret.id=m.movie_id AND secret.id=c.movie_id AND m.info_type_id=91749",
        "SELECT COUNT(*) FROM movie_info m, movie_companies c WHERE m.movie_id=c.movie_id",
        "SELECT COUNT(*) FROM title t, kind_type k WHERE t.kind_id=k.id",
        "SELECT COUNT(*) FROM title t",
    ]
    profile = describe_imdb_workload(sql)
    assert profile["support_queries_by_table_count"] == {"1": 1, "2": 2, "3": 1}
    assert profile["support_queries_by_filter_count"] == {"0": 3, "1": 1}
    assert profile["star_join_queries"] == 1 and profile["star_join_fraction"] == 1
    assert profile["common_movie_key_queries"] == 2 and profile["common_movie_key_fraction"] == 2 / 3
    assert profile["join_type_counts"] == {"PK-FK": 2, "FK-FK": 1, "unknown": 1}
    assert profile["declared_join_type_counts"] is None
    serialized = json.dumps(profile)
    assert all(value not in serialized for value in ("secret", "91749", "movie_info"))


def test_constraint_metadata_is_bound_to_snapshot(tmp_path):
    path = tmp_path / "constraints.csv"
    path.write_text(
        "tbl,name,definition\n"
        "title,title_pk,PRIMARY KEY (id)\n"
        "movie_info,m_fk,FOREIGN KEY (movie_id) REFERENCES public.title(id)\n"
        "movie_companies,c_fk,FOREIGN KEY (movie_id) REFERENCES title(id)\n"
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": {path.name: sha256(path.read_bytes()).hexdigest()}}))
    snapshot = sha256(manifest.read_bytes()).hexdigest()
    sql = [
        "SELECT COUNT(*) FROM title t, movie_info m WHERE t.id=m.movie_id",
        "SELECT COUNT(*) FROM movie_info m, movie_companies c WHERE m.movie_id=c.movie_id",
        "SELECT COUNT(*) FROM title t, movie_info m WHERE t.kind_id=m.info_type_id",
    ]
    assert describe_imdb_workload(sql, manifest_path=manifest, snapshot_id=snapshot)["declared_join_type_counts"] == {
        "PK-FK": 1, "FK-FK": 1, "unknown": 1,
    }
    with pytest.raises(ValueError, match="snapshot manifest"):
        describe_imdb_workload(sql, manifest_path=manifest, snapshot_id="a" * 64)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="constraint file"):
        describe_imdb_workload(sql, manifest_path=manifest, snapshot_id=snapshot)
