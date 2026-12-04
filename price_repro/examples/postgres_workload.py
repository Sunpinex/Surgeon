"""Enrich PRICE JSONL with PostgreSQL Plan Rows and optionally exact cardinalities."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from price.sql import _LEXER, parse_sql


def query_body(statement, schema):
    """Keep the validated FROM/JOIN/WHERE tokens and bind every string literal."""
    parse_sql(statement, schema)
    tokens = []
    parameters = []
    for token in _LEXER.finditer(statement):
        kind = token.lastgroup
        value = token[0]
        if kind == "skip" or value == ";":
            continue
        if not tokens and not (kind == "word" and value.lower() == "from"):
            continue
        if kind == "string":
            parameters.append(value[1:-1].replace("''", "'"))
            tokens.append("%s")
        else:
            # psycopg processes percent signs even inside quoted identifiers.
            tokens.append(value.replace("%", "%%"))
    return " ".join(tokens), tuple(parameters)


def enrich_record(cursor, record, schema, with_cardinality):
    body, parameters = query_body(record["sql"], schema)
    cursor.execute("EXPLAIN (FORMAT JSON) SELECT 1 " + body, parameters)
    plan = cursor.fetchone()[0]
    result = dict(record, pg_estimate=int(plan[0]["Plan"]["Plan Rows"]))
    if with_cardinality:
        cursor.execute("SELECT COUNT(*) " + body, parameters)
        result["cardinality"] = int(cursor.fetchone()[0])
    return result


def enrich_workload(connection, source: Path, destination: Path, with_cardinality: bool):
    """All estimates/counts see one database snapshot. Publish complete output atomically."""
    tmp_path = None
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            # Mirrors PostgreSQL's search_path for the unqualified source table names.
            cursor.execute("""
                SELECT c.relname, a.attname
                FROM pg_catalog.pg_class AS c
                JOIN pg_catalog.pg_attribute AS a ON a.attrelid = c.oid
                WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')
                  AND pg_catalog.pg_table_is_visible(c.oid)
                  AND a.attnum > 0 AND NOT a.attisdropped
            """)
            schema = {}
            for table, column in cursor:
                schema.setdefault(table, set()).add(column)

            with source.open(encoding="utf-8-sig") as inputs, NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent, delete=False
            ) as output:
                tmp_path = Path(output.name)
                for number, line in enumerate(inputs, 1):
                    if not line.strip():
                        continue
                    try:
                        row = enrich_record(cursor, json.loads(line), schema, with_cardinality)
                    except Exception as exc:
                        raise ValueError(f"{source}:{number}: {exc}") from exc
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        connection.commit()
        os.replace(tmp_path, destination)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL records containing sql")
    parser.add_argument("--output", type=Path, required=True, help="output JSONL file")
    parser.add_argument("--dsn", default="", help="libpq connection string; defaults to PG* environment")
    parser.add_argument("--with-cardinality", action="store_true", help="also execute COUNT(*) for each query")
    args = parser.parse_args()
    try:
        from psycopg import connect
    except ImportError:
        try:
            from psycopg2 import connect
        except ImportError:
            parser.error("install the optional driver with: pip install 'psycopg[binary]'")
    connection = connect(args.dsn)
    try:
        enrich_workload(connection, args.input, args.output, args.with_cardinality)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
