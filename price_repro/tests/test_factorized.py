import sqlite3

import numpy as np
import pytest

from cardest_doctor.integration.factorized import MovieJoinCounter, NULL
from price.sql import parse_sql


@pytest.fixture
def small_db():
    source = {
        "title": {"id": [1, 2, 3], "kind_id": [2, None, 9]},
        "movie_info": {"movie_id": [1, 1, None, 2], "info_type_id": [11, 12, 11, 12]},
        "cast_info": {"movie_id": [1, 1, 1, 2, None, None], "role_id": [1, None, 2, 1, 2, 1]},
    }
    db = sqlite3.connect(":memory:")
    arrays = {}
    for t, cols in source.items():
        db.execute(f'CREATE TABLE {t} ({",".join(c+" integer" for c in cols)})')
        db.executemany(f'INSERT INTO {t} VALUES ({",".join("?" for c in cols)})',
                       zip(*cols.values()))
        arrays[t] = {c:np.array([NULL if v is None else v for v in col],dtype=np.int32)
                     for c,col in cols.items()}
    yield MovieJoinCounter(arrays), db
    db.close()


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM movie_info",
    "SELECT COUNT(*) FROM title WHERE title.kind_id < 2",
    "SELECT COUNT(*) FROM title WHERE title.kind_id > -5000000000",
    "SELECT COUNT(*) FROM cast_info c, movie_info m WHERE c.movie_id=m.movie_id",
    "SELECT COUNT(*) FROM cast_info c, movie_info m, title t "
    "WHERE m.movie_id=c.movie_id AND t.id=c.movie_id AND c.role_id<=2 AND m.info_type_id=11",
    "SELECT COUNT(*) FROM title t, movie_info m WHERE t.id=m.movie_id AND t.kind_id BETWEEN 2 AND 9",
])
def test_counts_match_sql_with_nulls_duplicates_and_filters(small_db,sql):
    ctr,db=small_db
    assert ctr.count(parse_sql(sql)) == db.execute(sql).fetchone()[0]


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM title t, cast_info c WHERE t.kind_id=c.movie_id",
    "SELECT COUNT(*) FROM title t WHERE t.unknown=12",
    "SELECT COUNT(*) FROM title t WHERE t.kind_id='2'",
    "SELECT COUNT(*) FROM another a",
])
def test_unsupported_goes_to_pg(small_db,sql):
    with pytest.raises(NotImplementedError):
        small_db[0].count(parse_sql(sql))


def test_overflow_falls_back_to_exact_python_integers():
    from cardest_doctor.integration.factorized import KEYS
    # One movie key shared by every tuple, with 2,000^6 result rows.
    arrays={t:{k:np.ones(2000,dtype=np.int32)} for t,k in KEYS.items()}
    q = parse_sql("SELECT count(*) FROM title t, cast_info c, movie_keyword k, "
                  "movie_companies m, movie_info i, movie_info_idx x WHERE "
                  "t.id=c.movie_id AND c.movie_id=k.movie_id AND k.movie_id=m.movie_id "
                  "AND m.movie_id=i.movie_id AND i.movie_id=x.movie_id")
    assert MovieJoinCounter(arrays).count(q) == 2000**6


def test_cache_pins_raw_files_and_projection_commitment(tmp_path):
    import json
    from cardest_doctor.integration.factorized import KEYS, build_cache, sha
    raw = tmp_path / "csv"
    raw.mkdir()
    rows, digests, metadata = {}, {}, ["tbl,col,typ,nn"]
    for table, key in KEYS.items():
        columns = [key, "flag"]
        (raw/f"{table}.csv").write_text(",".join(columns)+"\n1,\n1,2\n,3\n")
        rows[table] = 3
        metadata.extend(f"{table},{c},integer,f" for c in columns)
        digests[table+".csv"] = sha(raw/f"{table}.csv")
    (raw/"columns.csv").write_text("\n".join(metadata)+"\n")
    digests["columns.csv"] = sha(raw/"columns.csv")
    (raw/"manifest.json").write_text(json.dumps({"sha256":digests,"table_counts":rows}))
    snapshot = sha(raw/"manifest.json")
    cache = tmp_path/"cache"
    build_cache(raw,cache,snapshot)
    projection = sha(cache/"manifest.json")
    actual = MovieJoinCounter.from_cache(cache,snapshot_id=snapshot,projection_sha256=projection)
    assert actual.count(parse_sql("SELECT COUNT(*) FROM cast_info c, title t WHERE c.movie_id=t.id")) == 4
    with pytest.raises(ValueError,match="hash mismatch"):
        MovieJoinCounter.from_cache(cache,snapshot_id="0"*64)
    (cache/"manifest.json").write_text((cache/"manifest.json").read_text()+" ")
    with pytest.raises(ValueError,match="hash mismatch"):
        MovieJoinCounter.from_cache(cache,snapshot_id=snapshot,projection_sha256=projection)
