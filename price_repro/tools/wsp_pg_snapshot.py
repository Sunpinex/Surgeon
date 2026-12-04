#!/usr/bin/env python3
"""Import verified WSP sports sources into a dedicated socket-only PG13.1 cluster."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
from getpass import getuser
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryFile

import psycopg2
from psycopg2 import sql

from cardest_doctor.framework.pg_audit import _atomic_json, digest
from price.stats import DatabaseStats


DATABASES = ("baseball", "hockey")
NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?\Z")
QUOTED_NULL = re.compile(rb'(?:^|[|\r\n])"NULL"(?:[|\r\n]|$)')
COPY_ESCAPES = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"})


def _raw_table(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin or QUOTED_NULL.search(raw):
        raise ValueError(f"CSV hash or NULL encoding differs from the source receipt: {path.name}")
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, delimiter="|", strict=True)
    header = tuple(name.lower() for name in next(reader))
    if not header or any(not name for name in header) or len(set(header)) != len(header):
        raise ValueError(f"invalid PostgreSQL column names: {path.name}")
    return header, reader


def _numeric_hint(feature):
    if feature.summary and feature.summary.keys:
        kinds = {type(value) for value in feature.summary.keys}
        if kinds == {str}:
            return False
        if kinds <= {int, float}:
            return True
    return bool(feature.edges)


def _decimal(value):
    if NUMERIC.fullmatch(value) is None:
        raise ValueError("invalid numeric token")
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("invalid numeric token") from error
    return result


def _describe(path, expected, features):
    header, rows = _raw_table(path, expected["sha256"])
    if set(features) - set(header):
        raise ValueError(f"modeled column missing from {path.name}")
    numeric = {i: "integer" for i, name in enumerate(header)
               if name in features and _numeric_hint(features[name])}
    zeros = dict.fromkeys(header, 0)
    total = 0
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"invalid field count in {path.name}")
        total += 1
        for index, value in enumerate(row):
            if value == "NULL":
                zeros[header[index]] += 1
            elif index in numeric:
                try:
                    number = _decimal(value)
                except ValueError as error:
                    raise ValueError(f"nonnumeric value in {path.stem}.{header[index]}") from error
                if number != number.to_integral_value() or not -(2**63) <= number < 2**63:
                    numeric[index] = "numeric"
                elif numeric[index] == "integer" and not -(2**31) <= number < 2**31:
                    numeric[index] = "bigint"
    if total != expected["rows"] or total != expected["expected_rows"]:
        raise ValueError(f"row count differs from the source receipt: {path.name}")
    return {"rows": total, "sha256": expected["sha256"],
            "columns": [[c, numeric.get(i, "text")] for i, c in enumerate(header)], "null_counts": zeros}


def _load_table(cursor, name, source, spec):
    table = sql.Identifier("public", name)
    columns = sql.SQL(", ").join(sql.SQL("{} {} ").format(sql.Identifier(c), sql.SQL(t))
                                for c, t in spec["columns"])
    cursor.execute(sql.SQL("CREATE TABLE {} ({})").format(table, columns))
    _, rows = _raw_table(source, spec["sha256"])
    kinds = tuple(t for _, t in spec["columns"])
    with TemporaryFile(mode="w+t", encoding="utf-8", newline="") as stream:
        for row in rows:
            fields = []
            for value, kind in zip(row, kinds, strict=True):
                if value == "NULL":
                    fields.append(r"\N")
                elif kind in ("integer", "bigint"):
                    fields.append(str(int(_decimal(value))))
                else:
                    fields.append(value.translate(COPY_ESCAPES))
            stream.write("\t".join(fields) + "\n")
        stream.seek(0)
        cursor.copy_expert(sql.SQL("COPY {} FROM STDIN WITH (FORMAT TEXT, ENCODING 'UTF8')").format(table), stream)


def _connect(cluster, port, database):
    return psycopg2.connect(host=str(cluster / "socket"), port=port, user=getuser(), dbname=database,
                            connect_timeout=5)


def _attest_root(cursor, cluster):
    cursor.execute("""SELECT current_setting('server_version_num'), current_setting('cardest_doctor.replay_v4', true),
                      current_setting('data_directory'), current_setting('listen_addresses'),
                      current_setting('autovacuum'), current_setting('pg_hint_plan.enable_hint', true)""")
    version, replay, data, listen, autovacuum, hints = cursor.fetchone()
    if (version, replay, Path(data).resolve(), listen, autovacuum, hints) != (
            "130001", "on", cluster / "data", "", "off", "on"):
        raise ValueError("the connection is not the dedicated socket-only v4 snapshot cluster")


def _actual_state(cursor, tables):
    counts = {}
    for table in tables:
        cursor.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier("public", table)))
        counts[table] = cursor.fetchone()[0]
    cursor.execute("SELECT tablename,indexname,indexdef FROM pg_indexes WHERE schemaname='public' ORDER BY 1,2")
    indexes = cursor.fetchall()
    cursor.execute("""SELECT c.relname,a.attname,format_type(a.atttypid,a.atttypmod)
                      FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                      JOIN pg_attribute a ON a.attrelid=c.oid
                     WHERE n.nspname='public' AND c.relkind='r' AND a.attnum>0 AND NOT a.attisdropped
                     ORDER BY c.relname,a.attnum""")
    actual_columns = defaultdict(list)
    for table, column, kind in cursor.fetchall():
        actual_columns[table].append([column, kind])
    cursor.execute("""SELECT tablename,attname,null_frac,avg_width,n_distinct,most_common_vals::text,
                             most_common_freqs::text,histogram_bounds::text,correlation
                        FROM pg_stats WHERE schemaname='public' ORDER BY 1,2""")
    statistics = cursor.fetchall()
    if set(counts) != set(actual_columns) or {row[0] for row in statistics} != set(counts):
        raise ValueError("live tables or frozen PostgreSQL statistics are incomplete")
    return {"row_counts": counts, "index_definitions": indexes, "columns": dict(actual_columns),
            "planner_statistics_sha256": digest(statistics)}


def _load(day1, cluster, port, database):
    source = day1 / "source-tables" / database
    raw_receipt = (day1 / "source-tables-verification.json").read_bytes()
    expected = json.loads(raw_receipt)
    if not expected["matches_stats"]:
        raise ValueError("verified CSV source receipt is incomplete")
    expected = expected["datasets"][database]
    stats_path = day1 / "input" / database
    stats_pins = json.loads((day1 / "pretrain-root-preflight.json").read_bytes())[database]["statistics_sha256"]
    for path, pin in stats_pins.items():
        if sha256((stats_path / path).read_bytes()).hexdigest() != pin:
            raise ValueError(f"official statistics SHA-256 mismatch: {path}")
    stats = DatabaseStats.from_official(stats_path)
    tables = {name: _describe(source / (name + ".csv"), values, stats.columns[name])
              for name, values in sorted(expected.items())}
    if {name: spec["rows"] for name, spec in tables.items()} != stats.sizes:
        raise ValueError("CSV table sizes disagree with pinned official statistics")
    join_columns = sorted({(col.table, col.name) for pair in stats.fanouts for col in pair})
    index_types = {(name, c): t for name, spec in tables.items() for c, t in spec["columns"]}
    if any((index_types[(a.table, a.name)] == "text") != (index_types[(b.table, b.name)] == "text")
           for a, b in stats.fanouts):
        raise ValueError("a workload join pairs incompatible imported column types")
    metadata = {"schema": 1, "database": database, "server_version_num": 130001,
                "source_receipt_sha256": sha256(raw_receipt).hexdigest(), "statistics_sha256": stats_pins,
                "join_indexes": join_columns, "source_tables": tables}
    manifest = cluster / f"{database}-manifest.json"
    with closing(_connect(cluster, port, "postgres")) as admin:
        admin.autocommit = True
        with admin.cursor() as cursor:
            _attest_root(cursor, cluster)
            cursor.execute("SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname=%s)", (database,))
            if not cursor.fetchone()[0]:
                cursor.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(database)))
        with closing(_connect(cluster, port, database)) as connection, connection, connection.cursor() as cursor:
            if manifest.exists():
                prior = json.loads(manifest.read_bytes())
                metadata["observed"] = _actual_state(cursor, tables)
                cursor.execute("SHOW default_transaction_read_only")
                if cursor.fetchone()[0] != "on" or digest(metadata) != digest(prior):
                    raise ValueError("the loaded snapshot differs from its frozen manifest")
                return metadata
            cursor.execute("SELECT EXISTS (SELECT 1 FROM pg_tables WHERE schemaname='public')")
            if cursor.fetchone()[0]:
                raise ValueError("target has user tables without a verified snapshot manifest")
            cursor.execute("CREATE EXTENSION pg_hint_plan")
            for name, spec in tables.items():
                _load_table(cursor, name, source / (name + ".csv"), spec)
            for table, column in join_columns:
                cursor.execute(sql.SQL("CREATE INDEX {} ON {} ({})").format(
                    sql.Identifier(f"wsp_{table}_{column}"), sql.Identifier("public", table), sql.Identifier(column)))
            cursor.execute("ANALYZE")
            metadata["observed"] = _actual_state(cursor, tables)
            if metadata["observed"]["row_counts"] != stats.sizes:
                raise ValueError("PostgreSQL row counts differ from official statistics")
        with admin.cursor() as cursor:
            cursor.execute(sql.SQL("ALTER DATABASE {} SET default_transaction_read_only=on").format(sql.Identifier(database)))
    _atomic_json(manifest, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--port", type=int, default=55443)
    parser.add_argument("database", choices=DATABASES, nargs="+")
    args = parser.parse_args()
    os.umask(0o077)
    day1 = args.day1.resolve(strict=True)
    for database in args.database:
        receipt = _load(day1, day1 / "pg", args.port, database)
        observed = receipt["observed"]
        print(json.dumps({"database": database, "tables": len(observed["row_counts"]),
                          "rows": sum(observed["row_counts"].values()), "indexes": len(observed["index_definitions"])}),
              flush=True)


if __name__ == "__main__":
    main()
