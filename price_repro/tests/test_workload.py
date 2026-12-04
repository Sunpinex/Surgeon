from price.workload import read_records


def test_official_workload_formats(tmp_path):
    sql = "SELECT COUNT(*) FROM t WHERE t.label = 'a||b'"
    path = tmp_path / "workload.sql"
    path.write_text("\n".join([f"{sql}||0||2", f"{sql}||1||3||", f"{sql}||2||4||@5-8@"]))
    rows = list(read_records(path))
    assert [row.sql for row in rows] == [sql] * 3
    assert [(r.cardinality, r.pg_estimate, r.query_id) for r in rows] == [
        (0, 2, 1), (1, 3, 2), (2, 4, "@5-8@"),
    ]


def test_unlabelled_jsonl(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('{"id":"new","sql":"SELECT * FROM t","pg_estimate":42}\n')
    row, = read_records(path)
    assert (row.pg_estimate, row.cardinality, row.query_id) == (42, None, "new")
