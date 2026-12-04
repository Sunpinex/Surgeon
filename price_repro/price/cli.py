"""Command line for building statistics, fitting PRICE and predicting cardinality."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import Example, load_official_features
from .engine import evaluate, load_checkpoint, predict, save_checkpoint, seed_everything, train
from .features import DatabaseStats, build_stats, csv_schema, featurize
from .model import ModelConfig, PRICE
from .sql import parse_sql
from .workload import read_records


def make_stats(args):
    if len(args.delimiter) != 1 or (args.escapechar is not None and len(args.escapechar) != 1):
        raise ValueError("--delimiter and --escapechar each accept one character")
    schema = csv_schema(args.tables, delimiter=args.delimiter, escapechar=args.escapechar)
    joins = set()
    for path in args.workload:
        for record in read_records(path):
            try:
                joins.update(parse_sql(record.sql, schema).joins)
            except ValueError as exc:
                raise ValueError(f"{path}:{record.line}: {exc}") from exc
    stats = build_stats(args.tables, bins=args.bins, joins=joins,
                        delimiter=args.delimiter, categorical=args.categorical, escapechar=args.escapechar)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats.save(args.out)
    print(f"{len(stats.schema)} tables, {stats.bins} bins -> {args.out}")


def read_examples(args, bins, *, keep_ids=False):
    examples, ids = [], []
    # A directory selects the authors' statistics and their query inclusion policy.
    for stats_path, path in args.data:
        official = stats_path.is_dir()
        stats = DatabaseStats.from_official(stats_path, bins=bins) if official else DatabaseStats.load(stats_path)
        if stats.bins != bins:
            raise ValueError(f"{stats_path}: statistics have {stats.bins} bins, model expects {bins}")
        skipped = 0
        schema = stats.schema
        compat = official or args.artifact_compat
        for record in read_records(path):
            try:
                if record.pg_estimate is None:
                    raise ValueError("a PostgreSQL row estimate is required (pg_estimate)")
                if compat and args.command != "predict" and (
                    record.pg_estimate <= 0 or (record.cardinality is not None and record.cardinality <= 0)
                ):
                    skipped += 1
                    continue
                query = parse_sql(record.sql, schema)
                if compat and args.command != "predict" and len(query.tables) != len(query.joins) + 1:
                    skipped += 1
                    continue
                features = featurize(stats, query, artifact_compat=compat)
                groups = tuple(np.asarray(group, dtype=np.float32) for group in features)
                examples.append(Example(groups, record.pg_estimate, record.cardinality))
                if keep_ids:
                    ids.append((str(path), record.query_id))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{record.line}: {exc}") from exc
        if skipped:
            print(f"{path}: skipped {skipped} records under the official workload rules", file=sys.stderr)
    for path in args.features:
        imported = load_official_features(path, bins=bins)
        examples.extend(imported)
        if keep_ids:
            ids.extend((str(path), i) for i in range(1, len(imported) + 1))
    if not examples:
        raise ValueError("no queries loaded; supply --data STATS WORKLOAD or --features FILE")
    return examples, ids


def execute(args):
    if args.command == "stats":
        make_stats(args)
        return
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.command == "train":
        seed_everything(args.seed)
        cfg = ModelConfig.tiny(bins=args.bins) if args.tiny else ModelConfig(bins=args.bins)
        model = PRICE(cfg)
    else:
        model = load_checkpoint(args.checkpoint, device=device)
    examples, ids = read_examples(args, model.config.bins, keep_ids=args.command == "predict")
    if args.command in {"train", "finetune"}:
        def log_epoch(epoch, mse):
            print(f"epoch={epoch} mse={mse:.6f}", flush=True)
        train(model, examples, device=device, batch_size=args.batch_size, seed=args.seed,
              lr=args.lr, epochs=args.epochs, finetune=args.command == "finetune", on_epoch=log_epoch)
        save_checkpoint(model, args.out)
    elif args.command == "evaluate":
        metrics = evaluate(model, examples, device=device, batch_size=args.batch_size,
                           qerror_mode=args.qerror)
        print(json.dumps(metrics, indent=2, allow_nan=False))
    else:
        estimates = predict(model, examples, device=device, batch_size=args.batch_size)
        for (source, identifier), estimate in zip(ids, estimates):
            print(json.dumps({"source": source, "id": identifier, "estimate": float(estimate)},
                             ensure_ascii=False, allow_nan=False))


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(prog="price", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    stats = subs.add_parser("stats", help="build reusable statistics from one database of CSV files")
    stats.add_argument("--tables", type=Path, required=True, help="directory containing one table.csv per relation")
    stats.add_argument("--workload", type=Path, action="append", required=True,
                       help="queries defining the needed join keys; repeat for more workloads")
    stats.add_argument("--categorical", action="append", default=[], metavar="TABLE.COLUMN",
                       help="treat this numerical column as categorical on equality; repeatable")
    stats.add_argument("--delimiter", default=",")
    stats.add_argument("--escapechar", help="optional single-character CSV escape character")
    stats.add_argument("--bins", type=positive, default=40)
    stats.add_argument("--out", type=Path, required=True)
    for cmd in ("train", "finetune", "evaluate", "predict"):
        sub = subs.add_parser(cmd)
        sub.add_argument("--data", type=Path, nargs=2, action="append", default=[],
                         metavar=("STATS", "WORKLOAD"),
                         help="stats JSON or trusted official stats directory, then workload; repeat per database")
        sub.add_argument("--features", type=Path, action="append", default=[],
                         help="trusted features<B>.pkl produced by the authors; repeat per database")
        sub.add_argument("--artifact-compat", action="store_true",
                         help="apply the released feature conventions to native JSON statistics")
        sub.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
        sub.add_argument("--batch-size", type=positive, default=128)
        sub.add_argument("--threads", type=positive, help="PyTorch CPU thread count")
        if cmd != "train":
            sub.add_argument("--checkpoint", type=Path, required=True)
        if cmd == "train":
            sub.add_argument("--tiny", action="store_true", help="small model for testing")
            sub.add_argument("--bins", type=positive, default=40)
        if cmd in {"train", "finetune"}:
            sub.add_argument("--out", type=Path, required=True)
            sub.add_argument("--lr", type=float)
            sub.add_argument("--epochs", type=positive)
            sub.add_argument("--seed", type=int, default=42)
        if cmd == "evaluate":
            sub.add_argument("--qerror", choices=("official", "standard"), default="official")
    args = parser.parse_args()
    try:
        execute(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"price: {exc}\n")
