"""Export the 2013 21-table JOB snapshot through a read-only source transaction.

Use psql against an accessible source or PostgreSQL --single against an isolated,
recovered copy. In both cases the exporting server must see the output directory.
The source database, tables, and column values are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from price.sql import parse_sql

# Official PRICE datas/statistics/finetune/imdb/size.pkl, pinned revision in datasets.py.
EXPECTED_ROWS = {
    "aka_name": 901343, "aka_title": 361472, "cast_info": 36244344,
    "char_name": 3140339, "comp_cast_type": 4, "company_name": 234997, "company_type": 4,
    "complete_cast": 135086, "info_type": 113, "keyword": 134170, "kind_type": 7,
    "link_type": 18, "movie_companies": 2609129, "movie_info": 14835711,
    "movie_info_idx": 1380035, "movie_keyword": 4523930, "movie_link": 29997,
    "name": 4167491, "person_info": 2963632, "role_type": 12, "title": 2528312,
}


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def _copy(output, query):
    return f"COPY ({query}) TO {literal(output)} WITH (FORMAT csv, HEADER true, ENCODING 'UTF8');"


def _read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def probes(data_dir):
    """Eight predetermined, inexpensive queries from visible partitions only."""
    selected = []
    for split in ("support", "golden"):
        with (data_dir / (split + ".jsonl")).open() as stream:
            for line in stream:
                row = json.loads(line)
                q = parse_sql(row["sql"])
                if len(q.tables) != 2 or row["cardinality"] > 10000:
                    continue
                selected.append((split, row))
                if sum(s == split for s,r in selected) == 4:
                    break
    if len(selected) != 8:
        raise ValueError("eight two-table validation queries required")
    return selected


def export(target, source_command, data_dir, *, allow_known_job_variant=False):
    target = target.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".imdb-export-", dir=target.parent) as tmp:
        out = Path(tmp)
        tables = ",".join(map(literal, EXPECTED_ROWS))
        conditions = f"n.nspname='public' AND c.relname IN ({tables})"
        rels = " FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace "
        commands = ["BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;", "SET LOCAL jit=off;",
                    "SET LOCAL search_path=public,pg_catalog;", "SET LOCAL max_parallel_workers_per_gather=0;"]
        commands += [
            _copy(out/"source.csv", "SELECT current_database() AS db, current_setting('server_version_num') AS version"),
            _copy(out/"columns.csv", "SELECT c.relname AS tbl,a.attname AS col, "
                  "format_type(a.atttypid,a.atttypmod) AS typ,a.attnotnull AS nn"+rels+
                  "JOIN pg_catalog.pg_attribute a ON a.attrelid=c.oid "
                  f"WHERE {conditions} AND a.attnum>0 AND NOT a.attisdropped ORDER BY c.relname,a.attnum"),
            _copy(out/"constraints.csv", "SELECT c.relname AS tbl, con.conname AS name, "
                  "pg_get_constraintdef(con.oid) AS definition"+rels+
                  f"JOIN pg_catalog.pg_constraint con ON con.conrelid=c.oid WHERE {conditions} "
                  "AND con.contype IN ('p','u','f','c') ORDER BY (con.contype='f'),c.relname,con.conname"),
            _copy(out/"indexes.csv", "SELECT c.relname AS tbl,pg_get_indexdef(i.indexrelid) AS definition"+rels+
                  f"JOIN pg_catalog.pg_index i ON i.indrelid=c.oid WHERE {conditions} AND i.indisvalid "
                  "AND NOT EXISTS(SELECT 1 FROM pg_catalog.pg_constraint con "
                  "WHERE con.conindid=i.indexrelid AND con.conrelid=c.oid) ORDER BY c.relname,i.indexrelid"),
        ]
        counts = " UNION ALL ".join(f"SELECT {literal(t)} AS tbl,count(*) AS n FROM public.{quote(t)}"
                                    for t in EXPECTED_ROWS)
        commands.append(_copy(out/"counts.csv", counts))
        sampled = probes(data_dir)
        for i,(role, row) in enumerate(sampled):
            sql = row["sql"].strip().removesuffix(";")
            commands.append(_copy(out/f"probe{i}.csv", f"SELECT q.n FROM ({sql}) q(n)"))
        for name in EXPECTED_ROWS:
            commands.append(_copy(out/(name+".csv"), f"SELECT * FROM public.{quote(name)}"))
        commands.append("COMMIT;")
        result = subprocess.run(source_command, input=("\n".join(commands)+"\n"), text=True,
                                capture_output=True)
        if result.returncode or re.search(r"\b(?:ERROR|PANIC|FATAL):", result.stderr):
            raise RuntimeError(f"source export failed: {result.stderr[-1500:]}")
        ns = {row["tbl"]:int(row["n"]) for row in _read(out/"counts.csv")}
        differences = {table: ns.get(table, 0) - expected for table, expected in EXPECTED_ROWS.items()
                       if ns.get(table) != expected}
        known = {"movie_info": 9, "person_info": 32}
        if differences and not (allow_known_job_variant and differences == known):
            raise ValueError(f"source counts differ from PRICE: {differences}; see --allow-known-job-variant")
        checks = []
        for i,(role,row) in enumerate(sampled):
            actual = int(_read(out/f"probe{i}.csv")[0]["n"])
            checks.append(dict(role=role,id=row["id"],expected=int(row["cardinality"]),executed=actual))
            if actual != row["cardinality"]:
                raise ValueError(f"label mismatch for {role}/{row['id']}: actual={actual}")
        columns = _read(out/"columns.csv")
        ddl = []
        for name in EXPECTED_ROWS:
            coldefs = [quote(r["col"]) + " " + r["typ"] + (" NOT NULL" if r["nn"] == "t" else "")
                       for r in columns if r["tbl"] == name]
            ddl.append(f"CREATE TABLE public.{quote(name)} ("+", ".join(coldefs)+");")
        (out/"tables.sql").write_text("\n".join(ddl)+"\n")
        constraints = [f"ALTER TABLE public.{quote(r['tbl'])} ADD CONSTRAINT {quote(r['name'])} "
                       f"{r['definition']};" for r in _read(out/"constraints.csv")]
        indexes = [r["definition"]+";" for r in _read(out/"indexes.csv")]
        (out/"indexes.sql").write_text("\n".join(constraints+indexes)+"\n")
        source = _read(out/"source.csv")[0]
        manifest = dict(source=source, transaction="REPEATABLE READ READ ONLY",
                        table_counts=ns, price_row_count_deltas=differences, probe_checks=checks,
                        constraints=len(constraints), standalone_indexes=len(indexes),
                        csv_format={"header":True, "encoding":"UTF8", "delimiter":",", "null":"unquoted empty field"},
                        sha256={p.name:_hash(p) for p in sorted(out.iterdir())})
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        out.rename(target)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("doctor_runs/imdb/data"))
    p.add_argument("--database",default="job")
    p.add_argument("--psql",default="psql")
    p.add_argument("--snapshot",type=Path,help="private recovered clone for standalone mode")
    p.add_argument("--postgres",default="postgres")
    p.add_argument("--allow-known-job-variant",action="store_true",
                   help="accept documented +9 movie_info and +32 person_info rows only; log deviations")
    a=p.parse_args()
    if a.snapshot:
        if (a.snapshot/"postmaster.pid").exists():
            p.error("active cluster; standalone export requires an idle isolated clone")
        cmd=[a.postgres,"--single","-D",str(a.snapshot.resolve()),"-c","dynamic_shared_memory_type=mmap",
             "-c","jit=off",a.database]
    else:
        cmd=[a.psql,"-X","--no-password","--set","ON_ERROR_STOP=1","--dbname",a.database]
    manifest=export(a.out,cmd,a.data,allow_known_job_variant=a.allow_known_job_variant)
    print(f"{len(manifest['table_counts'])} tables, {len(manifest['probe_checks'])} verified query labels")


if __name__ == "__main__":
    main()
