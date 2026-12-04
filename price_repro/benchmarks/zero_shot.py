"""Evaluate the released PRICE checkpoint on the four held-out databases."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

from price.engine import Example, evaluate, load_checkpoint
from price.features import DatabaseStats, featurize
from price.sql import parse_sql
from price.workload import read_records

REVISION = "487f8d8669b5592b537ce294b6902378a500c256"
SOURCE = f"https://raw.githubusercontent.com/StCarmen/PRICE/{REVISION}/"
CHECKPOINT = "results/model_params.pth"
DATABASES = ("imdb", "stats", "ergastf1", "genome")
PERCENTILES = ("p30", "p50", "p80", "p90", "p95", "p99")
# Both sources are included because two of the published rows differ.
README_Q = {
    "imdb": (1.3949, 1.7771, 4.0716, 8.3952, 15.4516, 70.8889),
    "stats": (1.3827, 1.8709, 5.4934, 12.4606, 35.5513, 579.6716),
    "ergastf1": (1.2311, 1.4315, 3.1244, 6.4412, 14.3196, 67.9744),
    "genome": (1.3125, 1.6545, 3.5951, 5.1724, 15.6697, 114.4227),
}
PAPER_Q = {
    "imdb": (1.77, 4.07, 8.39, 15.45, 70.88),
    "stats": (1.87, 5.49, 12.46, 35.55, 579.67),
    "ergastf1": (1.43, 3.12, 6.45, 14.57, 67.97),
    "genome": (1.65, 3.59, 5.17, 15.67, 115.61),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_assets(root, databases, offline):
    manifest = json.loads(Path(__file__).with_name("assets.sha256.json").read_text())
    for name, expected in manifest.items():
        if name != CHECKPOINT and Path(name).parent.name not in databases:
            continue
        target = root / name
        if target.is_file():
            if sha256(target) != expected:
                raise ValueError(f"SHA-256 mismatch in {target}; choose a clean artifact directory")
            continue
        if offline:
            raise FileNotFoundError(f"Missing offline asset: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name}", file=sys.stderr, flush=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(SOURCE + name, timeout=90) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            if sha256(partial) != expected:
                raise ValueError(f"SHA-256 mismatch downloading {name}")
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    return manifest[CHECKPOINT]


def load_database(root, database):
    stats = DatabaseStats.from_official(root / "datas/statistics/test" / database)
    workload = root / "datas/workloads/test" / database / "workloads.sql"
    examples = []
    tags = []
    skipped = {"nonpositive_cardinality_or_pg": 0, "join_count_mismatch": 0}
    for row in read_records(workload):
        if row.cardinality is None or row.pg_estimate is None:
            raise ValueError(f"{workload}:{row.line}: expected true and PG cardinalities")
        # Match the authors' setup/features_generate.py and setup/features_tool.py.
        if min(row.cardinality, row.pg_estimate) <= 0:
            skipped["nonpositive_cardinality_or_pg"] += 1
            continue
        try:
            query = parse_sql(row.sql, schema=stats.schema)
            if len(query.joins) + 1 != len(query.tables):
                skipped["join_count_mismatch"] += 1
                continue
            features = featurize(stats, query, artifact_compat=True)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{workload}:{row.line} ({row.query_id}): {exc}") from exc
        examples.append(Example(features, row.pg_estimate, row.cardinality))
        tags.append(row.query_id)
    return examples, tags, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/official"))
    parser.add_argument("--offline", action="store_true", help="Require all selected assets locally")
    parser.add_argument("--db", nargs="+", choices=DATABASES, default=DATABASES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
    parser.add_argument("--output", type=Path, help="Write a JSON report (default: stdout)")
    parser.add_argument("--predictions-dir", type=Path,
                        help="Also save query tags and log-scale network outputs as <db>.npz")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) <= 0:
        parser.error("--threads and --batch-size must be positive")
    torch.set_num_threads(args.threads)
    checkpoint_hash = ensure_assets(args.artifact_dir, args.db, args.offline)
    model = load_checkpoint(args.artifact_dir / CHECKPOINT, device=args.device)
    report = {
        "commit": REVISION, "checkpoint_sha256": checkpoint_hash,
        "paper": "https://www.vldb.org/pvldb/vol18/p637-zhu.pdf",
        "reference": f"https://github.com/StCarmen/PRICE/blob/{REVISION}/README.md",
        "qerror": "max((estimated+1)/(true+1), (true+1)/(estimated+1))",
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "device": args.device, "batch_size": args.batch_size,
                        "threads": args.threads},
        "databases": {},
    }
    for db in dict.fromkeys(args.db):
        examples, tags, skipped = load_database(args.artifact_dir, db)
        print(f"Evaluating {db}: {len(examples)} queries", file=sys.stderr, flush=True)
        metrics, scores = evaluate(model, examples, device=args.device,
                                   batch_size=args.batch_size, return_scores=True)
        if args.predictions_dir:
            args.predictions_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.predictions_dir / f"{db}.npz",
                                query_id=np.asarray(tags, dtype=str), prediction_log=scores)
        reference = dict(zip(PERCENTILES, README_Q[db]))
        paper = dict(zip(PERCENTILES[1:], PAPER_Q[db]))
        report["databases"][db] = {
            "workload_rows": len(examples) + sum(skipped.values()), "skipped": skipped,
            "measured": metrics, "artifact_readme": reference, "paper_table_2": paper,
            "measured_minus_readme": {p: metrics[p] - v for p, v in reference.items()},
        }
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
