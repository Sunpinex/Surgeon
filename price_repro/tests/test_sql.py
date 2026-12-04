import unittest

from price.sql import Column, Join, Predicate, QueryError, parse_sql


class ParseSQLTests(unittest.TestCase):
    def test_workload_aliases_and_conjunctions(self):
        query = parse_sql(
            "/* join */ SELECT COUNT(*) FROM votes v, posts AS p "
            "WHERE (v.postid = p.id) AND (2 < v.kind AND p.score BETWEEN -1 AND 4e1);"
        )
        self.assertEqual(query.tables, ("votes", "posts"))
        self.assertEqual(query.joins, (Join(Column("votes", "postid"), Column("posts", "id")),))
        self.assertEqual(query.filters, (
            Predicate(Column("votes", "kind"), ">", 2),
            Predicate(Column("posts", "score"), ">=", -1),
            Predicate(Column("posts", "score"), "<=", 40.0),
        ))

    def test_schema_case_and_on_filters(self):
        schema = {"Votes": ["postID"], "Posts": ["ID", "Name", "Score"]}
        query = parse_sql(
            """SELECT * FROM votes AS v INNER JOIN "Posts" AS "P"
               ON v.postid = "P".id AND "P"."Name" = 'O''Hara and Co'
               WHERE score >= .02e2 -- trailing comment""", schema
        )
        self.assertEqual(query.joins, (Join(Column("Votes", "postID"), Column("Posts", "ID")),))
        self.assertEqual(query.filters, (
            Predicate(Column("Posts", "Name"), "=", "O'Hara and Co"),
            Predicate(Column("Posts", "Score"), ">=", 2),
        ))

    def test_ambiguity_and_schema_validation(self):
        schema = {"p": ["id", "score"], "q": ["id"]}
        for sql in (
            "SELECT * FROM p, q WHERE id = q.id",
            "SELECT * FROM p, q WHERE p.id = q.missing",
            "SELECT * FROM missing",
            'SELECT * FROM p WHERE "Score" = 4',
            "SELECT * FROM p AS t WHERE p.id = 4",
        ):
            with self.subTest(sql=sql), self.assertRaises(QueryError):
                parse_sql(sql, schema)
        with self.assertRaisesRegex(QueryError, "qualify"):
            parse_sql("SELECT * FROM p, q WHERE id = q.id")

    def test_reject_unsupported_semantics(self):
        for sql in (
            "SELECT DISTINCT * FROM a",
            "SELECT count(x) FROM a",
            "SELECT * FROM a LEFT JOIN b ON a.x=b.y",
            "SELECT * FROM a, b WHERE a.x > b.y",
            "SELECT * FROM a, b, c WHERE a.x = b.x",
            "SELECT * FROM a t, a u WHERE t.x = u.y",
            "SELECT * FROM a WHERE x = 1 OR x < 3",
            "SELECT * FROM a WHERE x LIKE 'a%'",
            "SELECT * FROM a WHERE x IS NULL",
            "SELECT * FROM a WHERE x+y > 8",
            "SELECT * FROM a GROUP BY x",
            "SELECT * FROM a; SELECT * FROM b",
        ):
            with self.subTest(sql=sql), self.assertRaises(QueryError):
                parse_sql(sql)

    def test_single_table_no_filter(self):
        query = parse_sql("select count(1) from sample")
        self.assertEqual(query.tables, ("sample",))
        self.assertEqual(query.joins, ())
        self.assertEqual(query.filters, ())


if __name__ == "__main__":
    unittest.main()
