import pytest

from price.features import DatabaseStats, build_stats, csv_schema, featurize
from price.sql import parse_sql


def test_bidirectional_fanout_and_missing_keys(tmp_path):
    (tmp_path / "a.csv").write_text("k,x\n1,0\n1,2\n2,4\n3,6\nNULL,8\n")
    (tmp_path / "b.csv").write_text("k\n1\n1\n1\n2\n4\n")
    query = parse_sql("select count(*) from a join b on a.k=b.k where a.x < 4", csv_schema(tmp_path))
    stats = build_stats(tmp_path, bins=2, joins=query.joins)
    columns, fanouts, tables, predicates = featurize(stats, query)
    assert columns == [[0.4, 0.4], [0.8, 0.2]]
    assert fanouts == [[3.0, 0.5], [1.75, 0.0]]
    assert predicates == [[0.4, 0.6, 0.0, 0.5, 0.4]]
    assert tables[0][1:] == pytest.approx([0.4, 0.4, 0.4])
    assert tables[1][1:] == [1.0, 1.0, 1.0]
    reverse = parse_sql("select count(*) from b join a on b.k=a.k", stats.schema)
    assert featurize(stats, reverse)[1] == list(reversed(fanouts))
    snapshot = tmp_path / "statistics.json"
    stats.save(snapshot)
    assert featurize(DatabaseStats.load(snapshot), query) == (columns, fanouts, tables, predicates)


def test_categorical_head_and_mean_tail(tmp_path):
    (tmp_path / "t.csv").write_text("name,code\nx,0\nx,0\nx,0\ny,1\ny,1\nz,2\nw,3\n")
    stats = build_stats(tmp_path, bins=3, categorical=["t.code"])
    q = parse_sql("select count(*) from t where t.name = 'z' and t.code = 0", stats.schema)
    _, _, tables, filters = featurize(stats, q)
    assert filters[0] == pytest.approx([3/7, 2/7, 1/7, 2/3, 1, 1/7])
    assert filters[1] == pytest.approx([3/7, 2/7, 1/7, 0, 1/3, 3/7])
    assert tables[0][1:] == pytest.approx([(1/7)*(3/7), 1/7, (3/7)*(1/7)**0.5])


def test_same_join_and_filter_column_and_contradiction(tmp_path):
    for table in ("a", "b"):
        (tmp_path / f"{table}.csv").write_text("k\n1\n2\n3\n")
    q = parse_sql("select count(*) from a,b where a.k=b.k and a.k>4 and a.k<2", csv_schema(tmp_path))
    stats = build_stats(tmp_path, bins=2, joins=q.joins)
    filters = featurize(stats, q)[-1]
    assert len(filters) == 1 and filters[0][-1] == 0.0
    assert featurize(stats, q, artifact_compat=True)[-1] == []
    with pytest.raises(ValueError, match="Missing fanout"):
        featurize(build_stats(tmp_path, bins=2), q)


def test_small_categorical_summary_padding(tmp_path):
    (tmp_path / "t.csv").write_text("color\ngreen\nred\nred\nNULL\n")
    stats = build_stats(tmp_path, bins=5)
    q = parse_sql("select count(*) from t where t.color='red'", stats.schema)
    assert featurize(stats, q)[-1][0] == pytest.approx([1/4, 2/4, 0, 0, 0, 1/5, 2/5, 2/4])


def test_pipe_delimited_and_backslash_escaped_csv(tmp_path):
    payload = '\n'.join([r'id|"text\"field"', r'1|"say \"hi|there\""', r'2|a\|b'])
    (tmp_path / "t.csv").write_text(payload)
    schema = csv_schema(tmp_path, delimiter="|", escapechar="\\")
    assert schema["t"] == ["id", 'text"field']
    stats = build_stats(tmp_path, bins=4, delimiter="|", escapechar="\\")
    assert stats.columns["t"]['text"field'].summary.keys == ['say "hi|there"', "a|b"]
