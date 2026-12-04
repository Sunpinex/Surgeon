#!/usr/bin/env python3
"""Manage the private PG13 JOB cluster and load a PostgreSQL COPY CSV export."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

# Conventional JOB indexes from gregrahn/join-order-benchmark, commit
# a39603662e023e449cb2121997a5034df9e02ebf, fkindexes.sql.
FK_COLUMNS = {
    "aka_name": ("person_id",),
    "aka_title": ("kind_id", "movie_id"),
    "cast_info": ("movie_id", "person_id", "person_role_id", "role_id"),
    "complete_cast": ("movie_id",),
    "movie_companies": ("company_id", "company_type_id", "movie_id"),
    "movie_info": ("info_type_id", "movie_id"),
    "movie_info_idx": ("info_type_id", "movie_id"),
    "movie_keyword": ("keyword_id", "movie_id"),
    "movie_link": ("linked_movie_id", "link_type_id", "movie_id"),
    "person_info": ("info_type_id", "person_id"),
    "title": ("kind_id",),
}


class Cluster:
    def __init__(self, runtime):
        self.root = Path(runtime).resolve()
        if (self.root / "pg13" / "bin" / "pg_ctl").is_file():
            self.bin = self.root / "pg13/bin"
            self.data = self.root / "pg13-data"
            self.ops = self.root / "pg13-ops"
            self.log = self.ops / "logs/server.log"
            lock_name = "session.lock"
        else:
            # Layout created by the bundled clean-machine build script.
            self.bin = self.root / "install/bin"
            self.data = self.root / "data"
            self.ops = self.root
            self.log = self.root / "server.log"
            lock_name = "provision.lock"
        self.lock = self.ops / lock_name
        receipt = self.ops / "replay-engine.json"
        self.replay = receipt.is_file()
        if self.replay:
            expected = json.loads(receipt.read_text())
            prefix = self.root / "pg13-replay"
            for rel in ("bin/postgres", "lib/postgresql/pg_hint_plan.so"):
                path = prefix / rel
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"][rel]:
                    raise ValueError(f"replay installation does not match its build receipt: {path}")
            self.bin = prefix / "bin"
        self.env = os.environ.copy()
        self.env.pop("PGPASSWORD", None)
        passfile = self.ops / "pgpass"
        if not (self.data / "PG_VERSION").is_file() or not passfile.is_file():
            raise ValueError("PGDATA or private passfile missing. Initialize a fresh instance with tools/provision_pilotscope.sh.")
        if passfile.stat().st_mode & 0o077:
            raise ValueError("pgpass must be readable only by its owner (chmod 600)")
        # These local cluster layouts use one entry for all DBs on a loopback port.
        endpoint = passfile.read_text().splitlines()[0].split(":", 4)
        if len(endpoint) != 5 or endpoint[0] != "127.0.0.1" or not endpoint[1].isdecimal():
            raise ValueError("expected local IPv4 host and port in the provisioned passfile")
        self.env.update(PGHOST=endpoint[0], PGPORT=endpoint[1], PGUSER=endpoint[3],
                        PGDATABASE="imdb", PGPASSFILE=str(passfile), PGCONNECT_TIMEOUT="5")

    def psql(self, *argv, sql=None, capture=False, db="imdb"):
        return subprocess.run([self.bin / "psql", "-Xw", "-v", "ON_ERROR_STOP=1", "-d", db, *argv],
                              env=self.env, text=True, input=sql, stdout=subprocess.PIPE if capture else None, check=True)

    def scalar(self, sql, db="imdb"):
        return self.psql("-At", "-c", sql, capture=True, db=db).stdout.strip()

    @contextmanager
    def lifecycle_lock(self):
        with self.lock.open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("The provisioning runner owns PGDATA. Finish its in-flight work and stop it before host-side lifecycle changes.") from exc
            yield

    def control(self, action):
        ctl = [self.bin / "pg_ctl", "-D", self.data]
        if action == "status":
            return subprocess.run([*ctl, "status"], env=self.env).returncode
        with self.lifecycle_lock():
            running = subprocess.run([*ctl, "status"], env=self.env, stdout=subprocess.DEVNULL).returncode == 0
            if action == "stop":
                if running:
                    subprocess.run([*ctl, "-m", "fast", "-w", "stop"], env=self.env, check=True)
                return 0
            if not running:
                self.log.parent.mkdir(exist_ok=True, parents=True)
                options = (f"-p {int(self.env['PGPORT'])} -c listen_addresses=127.0.0.1 "
                           "-c unix_socket_directories='' -c shared_preload_libraries=pg_hint_plan")
                subprocess.run([*ctl, "-l", self.log, "-w", "-o", options, "start"], env=self.env, check=True)
            actual_program = Path(shlex.split((self.data / "postmaster.opts").read_text())[0]).resolve()
            if actual_program != (self.bin / "postgres").resolve():
                raise ValueError(f"running server uses {actual_program}; stop it, then start the receipt-selected installation")
            actual = self.scalar("SHOW server_version_num", db="postgres")
            if actual != "130001":
                raise ValueError(f"expected patched PostgreSQL 13.1, got server_version_num={actual}")
            if self.replay and self.scalar(
                    "SELECT count(*) FROM pg_settings WHERE name='pg_hint_plan.cardest_preserve_hash_mem'",
                    db="postgres") != "1":
                raise ValueError("running server did not preload the receipt-selected replay module")
            return 0

    def verify(self, counts):
        union = " UNION ALL ".join(f"SELECT '{table}' AS tbl, count(*) AS n FROM public.{table}" for table in counts)
        output = self.psql("--csv", "-c", union, capture=True)
        actual = {r["tbl"]: int(r["n"]) for r in csv.DictReader(io.StringIO(output.stdout))}
        if actual != counts:
            mismatch = [t for t in counts if actual.get(t) != counts[t]]
            raise ValueError(f"row counts differ in {mismatch}")
        indices = int(self.scalar("SELECT count(*) FROM pg_indexes WHERE schemaname='public'"))
        if indices != 44:
            raise ValueError(f"expected 21 primary-key and 23 secondary indexes, found {indices}")
        print(f"Verified {len(counts)} tables, {sum(counts.values()):,} rows and {indices} indexes")

    def load(self, source):
        source = source.resolve()
        with (source / "counts.csv").open() as stream:
            counts = {row["tbl"]: int(row["n"]) for row in csv.DictReader(stream)}
        if len(counts) != 21 or any(not re.fullmatch(r"[a-z_]+", t) for t in counts):
            raise ValueError("expected a JOB counts.csv with 21 valid table names")
        if self.scalar("SELECT count(*) FROM pg_database WHERE datname = 'imdb'", db="postgres") == "0":
            self.psql("-c", "CREATE DATABASE imdb", db="postgres")
        if self.scalar("SELECT to_regclass('price_runtime.loaded') IS NULL") == "t":
            if self.scalar("SELECT count(*) FROM pg_tables WHERE schemaname='public'") != "0":
                raise ValueError("target database contains tables without a completed JOB load receipt")
            commands = ["BEGIN;", (source / "tables.sql").read_text()]
            for table in counts:
                path = (source / (table + ".csv")).resolve(strict=True)
                quoted = str(path).replace("'", "''")
                commands.append(f"COPY public.{table} FROM '{quoted}' WITH (FORMAT CSV, HEADER TRUE, ENCODING 'UTF8');")
            commands.append((source / "indexes.sql").read_text())
            for table, columns in FK_COLUMNS.items():
                for col in columns:
                    commands.append(f"CREATE INDEX {col}_{table} ON public.{table}({col});")
            commands.extend(["CREATE SCHEMA price_runtime;",
                             "CREATE TABLE price_runtime.loaded(database_oid oid, finished timestamptz DEFAULT now());",
                             "INSERT INTO price_runtime.loaded(database_oid) SELECT oid FROM pg_database WHERE datname=current_database();",
                             "ANALYZE;", "COMMIT;"])
            self.psql(sql="\n".join(commands))
        self.psql("-c", "CREATE EXTENSION IF NOT EXISTS pg_hint_plan")
        self.psql("-c", "ALTER DATABASE imdb SET session_preload_libraries = 'pg_hint_plan'")
        self.verify(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("../.runtime"),
                        help="persistent runtime directory (default: ../.runtime from price_repro)")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("start", "stop", "status", "env"):
        sub.add_parser(cmd)
    client = sub.add_parser("psql")
    client.add_argument("sql", nargs="?", help="one SQL statement, or omit for the interactive client")
    loader = sub.add_parser("load")
    loader.add_argument("--csv", required=True, type=Path, help="trusted local PostgreSQL CSV export and schema")
    args = parser.parse_args()
    try:
        cluster = Cluster(args.runtime)
        if args.command in {"start", "stop", "status"}:
            return cluster.control(args.command)
        if args.command == "psql":
            cluster.psql(*(("-c", args.sql) if args.sql else ()))
        elif args.command == "env":
            for key in ("PGHOST", "PGPORT", "PGUSER", "PGDATABASE", "PGPASSFILE"):
                print(f"export {key}={shlex.quote(cluster.env[key])}")
        else:
            cluster.load(args.csv)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"postgres_job: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
