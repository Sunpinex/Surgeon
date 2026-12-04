import sqlite3

from price.sql import parse_sql
from tools.wsp_truth import _grouped_sql
from wsp_card.core.subquery_data import render_count_sql


def test_grouped_exact_count_preserves_duplicates_filters_and_null_semantics():
    cx = sqlite3.connect(':memory:')
    cx.executescript('''
        CREATE TABLE a (k INTEGER, k2 INTEGER, v TEXT);
        CREATE TABLE b (k INTEGER, k2 INTEGER);
        CREATE TABLE c (k INTEGER);
        INSERT INTO a VALUES (1,2,'keep'), (1,2,'keep'), (1,2,'omit'),
                             (NULL,2,'keep'), (1,NULL,'keep'), (1,3,'keep');
        INSERT INTO b VALUES (1,2), (1,2), (1,3), (NULL,2), (1,NULL);
        INSERT INTO c VALUES (2), (2), (NULL);
    ''')
    query = parse_sql("SELECT COUNT(*) FROM a,b,c WHERE a.k=b.k AND a.k2=b.k2 AND b.k2=c.k AND a.v='keep'")
    assert cx.execute(_grouped_sql(query)).fetchone() == cx.execute(render_count_sql(query)).fetchone() == (8,)
    empty = parse_sql("SELECT COUNT(*) FROM a,b WHERE a.k=b.k AND a.v='missing'")
    assert cx.execute(_grouped_sql(empty)).fetchone() == (0,)
