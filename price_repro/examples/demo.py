"""Offline CPU example: CSV tables -> PRICE -> estimates on an unseen database."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(columns)
        writer.writerows(rows)


def write_workload(path, records, *, labeled=True):
    with path.open('w', encoding='utf-8') as out:
        for row in records:
            if not labeled:
                row = {k: v for k, v in row.items() if k != 'cardinality'}
            out.write(json.dumps(row) + '\n')


def make_database(folder, rng, target=False):
    if target:
        dim, fact, group, fk, value = 'sensors', 'readings', 'zone', 'sensor_id', 'level'
        n_dim, n_fact, skew = 31, 410, 2.2
    else:
        dim, fact, group, fk, value = 'shops', 'orders', 'segment', 'shop_id', 'amount'
        n_dim, n_fact, skew = 59, 780, 1.1

    tables = folder / 'tables'
    tables.mkdir(parents=True)
    dimensions = [(i, i % 8) for i in range(n_dim)]
    facts = []
    for _ in range(n_fact):
        dim_id = int(n_dim * rng.random() ** skew)
        measure = int((dim_id % 8) * (7 if target else 3) + rng.random() * 64)
        facts.append((dim_id, measure))
    write_csv(tables / f'{dim}.csv', ['id', group], dimensions)
    write_csv(tables / f'{fact}.csv', [fk, value], facts)

    # Each fact joins to exactly one dimension row. The proxy assumes the
    # two filters are independent, using only their base-table marginals.
    db = sqlite3.connect(':memory:')
    try:
        db.execute(f'CREATE TABLE {dim} (id INTEGER PRIMARY KEY, {group} INTEGER)')
        db.execute(f'CREATE TABLE {fact} ({fk} INTEGER, {value} INTEGER)')
        db.executemany(f'INSERT INTO {dim} VALUES (?,?)', dimensions)
        db.executemany(f'INSERT INTO {fact} VALUES (?,?)', facts)
        records = []
        for lo in range(0, 7):
            dim_sel = sum(category >= lo for _, category in dimensions) / n_dim
            for hi in range(20, 81, 3):
                sql = (f'SELECT COUNT(*) FROM {dim} d JOIN {fact} f ON d.id = f.{fk} '
                       f'WHERE d.{group} >= {lo} AND f.{value} <= {hi}')
                proxy = max(1, round(dim_sel * sum(y <= hi for _, y in facts)))
                records.append({'id': f'{dim}-{lo}-{hi}', 'sql': sql, 'pg_estimate': proxy,
                                'estimate_source': 'independent_marginals_proxy',
                                'cardinality': db.execute(sql).fetchone()[0]})
    finally:
        db.close()
    rng.shuffle(records)
    if target:
        # Each (lo, hi) parameter pair occurs only once before this split.
        write_workload(folder / 'tune.jsonl', records[:12])
        write_workload(folder / 'test.jsonl', records[12:44])
        write_workload(folder / 'predict.jsonl', records[44:47], labeled=False)
    else:
        write_workload(folder / 'train.jsonl', records[:96])


def cli(*argv, output=None):
    command = [sys.executable, '-m', 'price', *(str(arg) for arg in argv)]
    if output is None:
        subprocess.run(command, cwd=PROJECT, check=True)
    else:
        with output.open('w', encoding='utf-8') as stream:
            subprocess.run(command, cwd=PROJECT, check=True, stdout=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new or empty output directory')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('--out must name a new or empty directory')
    out.mkdir(parents=True, exist_ok=True)
    source, target = out / 'retail', out / 'telemetry'
    make_database(source, random.Random(args.seed))
    make_database(target, random.Random(args.seed + 1), target=True)

    print('Offline demo: auxiliary estimates use an independent-marginals proxy. '
          'SQLite provides the training and evaluation labels.', flush=True)
    for folder, workload in [(source, 'train.jsonl'), (target, 'tune.jsonl')]:
        cli('stats', '--tables', folder / 'tables', '--workload', folder / workload,
            '--bins', 8, '--out', folder / 'stats.json')

    runtime = ['--device', 'cpu', '--threads', 1, '--batch-size', 16]
    pretrained, tuned = out / 'pretrained.pt', out / 'finetuned.pt'
    cli('train', '--data', source / 'stats.json', source / 'train.jsonl',
        '--tiny', '--bins', 8, '--epochs', 16, '--lr', 0.003, '--seed', args.seed,
        '--out', pretrained, *runtime, output=out / 'train.log')
    target_stats = target / 'stats.json'
    test = ['--data', target_stats, target / 'test.jsonl', *runtime]
    cli('evaluate', '--checkpoint', pretrained, *test, output=out / 'zero_shot.json')
    cli('finetune', '--checkpoint', pretrained, '--data', target_stats, target / 'tune.jsonl',
        '--epochs', 8, '--lr', 0.001, '--seed', args.seed, '--out', tuned, *runtime,
        output=out / 'finetune.log')
    cli('evaluate', '--checkpoint', tuned, *test, output=out / 'finetuned.json')
    cli('predict', '--checkpoint', tuned, '--data', target_stats, target / 'predict.jsonl',
        *runtime, output=out / 'predictions.jsonl')
    for stage in ('zero_shot', 'finetuned'):
        metrics = json.loads((out / f'{stage}.json').read_text(encoding='utf-8'))
        print(f"{stage:10}  n={metrics['count']}  median q-error={metrics['p50']:.4f}")
    print(f'Unlabeled query estimates: {out / "predictions.jsonl"}')


if __name__ == '__main__':
    main()
