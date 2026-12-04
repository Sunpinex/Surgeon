from contextlib import closing
import sqlite3

import pytest

from tools.wsp_pg_engineering_items import SingletonEstimateError, _prediction


def test_pg_singletons_are_available_online_and_price_still_estimates_joins():
    single = 'SELECT COUNT(*) FROM a'
    join = 'SELECT COUNT(*) FROM a,b WHERE a.k=b.k'
    invalid = 'SELECT COUNT(*) FROM b'
    with closing(sqlite3.connect(':memory:')) as journal:
        journal.execute('CREATE TABLE predictions(sql,truth,pg_rows,prediction,upper_bound,numeric_ok)')
        journal.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?)', [
            (single, 12, 25, 41.0, '40', 0),
            (join, 30, 48, 37.5, '80', 1),
            (invalid, 4, 12, 9.0, '10', 1),
        ])
        cache = {}
        assert _prediction(journal, cache, single, 'truth') == (12, 12, 40, True, False)
        assert _prediction(journal, cache, single, 'pg') == (12, 25, 40, True, False)
        assert _prediction(journal, cache, join, 'pg') == (30, 37.5, 80, False, True)
        with pytest.raises(SingletonEstimateError, match='certified bound'):
            _prediction(journal, cache, invalid, 'pg')
