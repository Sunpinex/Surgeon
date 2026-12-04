from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock

from examples.postgres_workload import enrich_record, enrich_workload
from price.sql import QueryError


class PostgresWorkloadTests(unittest.TestCase):
    def test_explain_rows_and_optional_count(self):
        cursor = MagicMock()
        cursor.fetchone.side_effect = [
            ([{"Plan": {"Node Type": "Hash Join", "Plan Rows": 238}}],),
            (157,),
        ]
        sql = (
            "/* from example */ SELECT COUNT(*) FROM p x INNER JOIN q y ON x.id = y.pid "
            "WHERE \"na%me\" = 'a''b%'; -- copied query"
        )
        result = enrich_record(cursor, {"sql": sql, "id": "sample"},
                               {"p": {"id", "na%me"}, "q": {"pid"}}, True)
        self.assertEqual(result, {"sql": sql, "id": "sample", "pg_estimate": 238, "cardinality": 157})
        plan, count = [call.args for call in cursor.execute.call_args_list]
        self.assertTrue(plan[0].startswith("EXPLAIN (FORMAT JSON) SELECT 1 FROM "))
        self.assertTrue(count[0].startswith("SELECT COUNT(*) FROM "))
        self.assertEqual(plan[0].split("FROM ", 1)[1], count[0].split("FROM ", 1)[1])
        self.assertIn('"na%%me" = %s', plan[0])
        self.assertEqual(plan[1], ("a'b%",))
        self.assertEqual(count[1], plan[1])

    def test_estimate_only_preserves_existing_label(self):
        cursor = MagicMock()
        cursor.fetchone.return_value = ([{"Plan": {"Plan Rows": 44}}],)
        result = enrich_record(cursor, {"sql": "SELECT * FROM t", "cardinality": 31},
                               {"t": {"id"}}, False)
        cursor.execute.assert_called_once_with("EXPLAIN (FORMAT JSON) SELECT 1 FROM t", ())
        self.assertEqual((result["pg_estimate"], result["cardinality"]), (44, 31))

    def test_invalid_sql_issues_no_command(self):
        cursor = MagicMock()
        with self.assertRaises(QueryError):
            enrich_record(cursor, {"sql": "SELECT COUNT(*) FROM t; SELECT 1"}, {"t": {"id"}}, True)
        cursor.execute.assert_not_called()

    def test_bad_second_row_leaves_output_intact(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.__iter__.return_value = [("p", "id")]
        cursor.fetchone.return_value = ([{"Plan": {"Plan Rows": 44}}],)
        with TemporaryDirectory() as tmp:
            source = Path(tmp, "source.jsonl")
            destination = Path(tmp, "out.jsonl")
            source.write_text('{"sql": "select * from p"}\n{"sql": "select * from missing"}\n')
            destination.write_text("old contents")
            with self.assertRaisesRegex(ValueError, "source.jsonl:2:"):
                enrich_workload(connection, source, destination, False)
            self.assertEqual(destination.read_text(), "old contents")
            self.assertEqual(set(Path(tmp).iterdir()), {source, destination})
        self.assertIn("REPEATABLE READ, READ ONLY", cursor.execute.call_args_list[0].args[0])
        connection.commit.assert_not_called()
