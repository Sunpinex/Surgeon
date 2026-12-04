"""Align PRICE prediction JSONL with the authors' complete PilotScope workload."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile


TAG = re.compile(r"@[0-9]+-[0-9]+@")
SINGLE_SUBQUERY = re.compile(r"^/\*\s*\([^,()]+\)\s*\*/")


def _read_predictions(path):
    predictions = {}
    sources = set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                tag, estimate = row["id"], row["estimate"]
                if not isinstance(tag, str) or not TAG.fullmatch(tag):
                    raise ValueError("expected the original @query-subquery@ id from the SQL workload")
                if tag in predictions:
                    raise ValueError(f"duplicate prediction for {tag}")
                if isinstance(estimate, bool) or not isinstance(estimate, (int, float)):
                    raise ValueError(f"expected numeric estimate for {tag}")
                if not math.isfinite(estimate) or estimate < 0:
                    raise ValueError(f"expected finite nonnegative estimate for {tag}")
                if "source" in row:
                    if not isinstance(row["source"], str):
                        raise ValueError("expected a workload path for source")
                    sources.add(row["source"])
                predictions[tag] = estimate
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not predictions:
        raise ValueError(f"{path}: no predictions")
    if len(sources) > 1:
        raise ValueError(f"{path}: export one workload per file; found {len(sources)} prediction sources")
    return predictions


def export_plans(predictions_path, workload_all, output_path):
    """Keep original SQL, true counts and row order. Use -1 for unmatched tags."""
    preds_file, workload, output = map(Path, (predictions_path, workload_all, output_path))
    if output.resolve() in {preds_file.resolve(), workload.resolve()}:
        raise ValueError("output must be distinct from both input files")
    predictions = _read_predictions(preds_file)
    seen = set()
    matched = single = other = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with workload.open(encoding="utf-8-sig") as stream, stage.open("w", encoding="utf-8") as dest:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    sql, actual, tag = line.rstrip("\r\n").rsplit("||", 2)
                    tag = tag.strip()
                    if not TAG.fullmatch(tag):
                        raise ValueError("expected @query-subquery@ tag in workloads_all.sql")
                    if tag in seen:
                        raise ValueError(f"duplicate workload tag {tag}")
                    if not sql.strip() or not re.fullmatch(r"[0-9]+", actual):
                        raise ValueError(f"expected SQL and a nonnegative integer count for {tag}")
                    # These exact prefixes determine query group boundaries in both author scripts.
                    if tag.endswith("-0@") != sql.startswith("select"):
                        raise ValueError(f"{tag}: original query must start with lowercase select; subqueries must not")
                except ValueError as exc:
                    raise ValueError(f"{workload}:{number}: {exc}") from exc
                seen.add(tag)
                if tag in predictions:
                    estimate = predictions[tag]
                    matched += 1
                else:
                    estimate = -1
                    if SINGLE_SUBQUERY.match(sql):
                        single += 1
                    else:
                        other += 1
                dest.write(f"{sql}||{actual}||{estimate}||{tag}\n")
        unknown = predictions.keys() - seen
        if unknown:
            example = min(unknown)
            raise ValueError(f"{len(unknown)} prediction tags absent from {workload}, including {example}")
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    return {"rows": len(seen), "matched": matched, "fallback_single": single, "fallback_other": other}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path, help="JSONL from price predict --data")
    parser.add_argument("--workload-all", required=True, type=Path, help="same DB's official workloads_all.sql")
    parser.add_argument("--out", required=True, type=Path, help="input file for benchmark/perror.py or e2e.py")
    args = parser.parse_args()
    try:
        print(json.dumps(export_plans(args.predictions, args.workload_all, args.out)))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"export_plans: {exc}\n")


if __name__ == "__main__":
    main()
