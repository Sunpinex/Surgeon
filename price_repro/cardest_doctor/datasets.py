"""Build auditable IMDB-only splits from the immutable PRICE workload release.

All four sources/partitions are public research data. The doctor tools additionally
enforce role-based access: support and Golden may be observed, blind is for the
judge, and the final source is read for inference only by the final audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import torch

from price.data import Example
from price.engine import load_checkpoint, predict
from price.features import DatabaseStats, featurize
from price.sql import Query, parse_sql
from price.workload import Record, read_records

REVISION = "487f8d8669b5592b537ce294b6902378a500c256"
STATS = Path("datas/statistics/finetune/imdb")
WORKLOAD = Path("datas/workloads/finetune/imdb/workloads.sql")
FINAL_SOURCE = Path("datas/workloads/test/imdb/workloads.sql")
FINAL_SHA = "589a29fabc0ddabf7dbaf238b95c2372007938b247d6b91aa3ba683b7842526d"
EXPERIMENT_MANIFEST_SHA = "487831f971ceb2ea8a6fa4b6320129ea46f39c26666042bffeb57f152f2a89f2"
CHECKPOINT_SHA = "4f889c4df269d1bca5a50dadd83de7c801a607fe84228b6c21fb3371ae053f92"
EXPECTED = {
    WORKLOAD: "44c3e3cd97118c90be5eef3b499ca465f320f38d12732c15c7462ed67b94b117",
    STATS/"abbrev_col_type.pkl": "d74b3901a0615cee76200eeb0c3c1754be654942cb36da56a42dff7a86d39aab",
    STATS/"fanout40.pkl": "a056cbb7328a96c5eb2db0302e7d4ba5acaafb318bd81ef80b508e6a58701fdf",
    STATS/"histogram40.pkl": "b5e5e2a93868ff65d8757eb4fd65f7b8401f300e582f596e6ffd05e811ab6547",
    STATS/"size.pkl": "e576e4c3c5e3d08332369eec3bb1e6fd4fb41afac0cf23d2d103f5168fcb69fc",
    STATS/"summary40.pkl": "11fea6f49764ad6abc5724d570150d0cb497d0b82d506080bcea276352601bb9",
}


def _bytes(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _hash(obj):
    return hashlib.sha256(_bytes(obj)).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def _col(c):
    return (c.table, c.name)


def query_keys(q: Query):
    """Semantic duplicate key plus literal-independent physical join-subgraph key.

    Merge equijoin equivalence classes, so A.x=B.x=B.y can be spelled by any
    spanning chain. Grouping blind candidates by the *table set alone* below
    is stricter still: it excludes different edge sets on the same relations.
    """
    classes = []
    for join in q.joins:
        cols = {_col(join.left), _col(join.right)}
        overlaps = [group for group in classes if group & cols]
        for group in overlaps:
            classes.remove(group)
            cols |= group
        classes.append(cols)
    tables = tuple(sorted(q.tables))
    template = _hash([tables, sorted(sorted(group) for group in classes)])
    filters = set()
    for predicate in q.filters:
        value = predicate.value
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        filters.add((_col(predicate.column), predicate.op, _bytes(value).decode()))
    return _hash([template, sorted(filters)]), template, tables


def _sealed_keys(path):
    """Read ONLY SQL and IDs for hash-only collision exclusion, never parse final labels."""
    check(path, FINAL_SHA)
    keys, ids = set(), set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            sql, _, _, tag = line.rstrip().rsplit("||", 3)
            match = re.fullmatch(r"@(\d+)-0@", tag)
            if match:
                i = int(match.group(1))
                if i in ids:
                    raise ValueError("duplicate final parent ID")
                ids.add(i)
                keys.add(query_keys(parse_sql(sql))[0])
    if ids != set(range(70)) or len(keys) != 70:
        raise ValueError("expected 70 distinct official top-level queries")
    return keys


@dataclass
class Candidate:
    record: Record
    key: str
    template: str
    tables: tuple
    features: tuple
    qerror: float | None = None

    def export(self):
        r = self.record
        row = dict(id=f"ft-{r.line}", sql=r.sql, pg_estimate=r.pg_estimate,
                   cardinality=r.cardinality, template=self.template)
        if self.qerror is not None:
            row["baseline_qerror"] = self.qerror
        return row


def read_pool(root, final_keys):
    stats = DatabaseStats.from_official(root / STATS)
    grouped = defaultdict(list)
    seen, counters = set(), Counter()
    errors = Counter()
    for r in read_records(root / WORKLOAD):
        counters["source_rows"] += 1
        if min(r.pg_estimate, r.cardinality) <= 0:
            counters["nonpositive"] += 1
            continue
        try:
            q = parse_sql(r.sql, stats.schema)
        except ValueError as exc:
            counters["schema_or_parse"] += 1
            errors[str(exc).partition(" at character")[0]] += 1
            continue
        if len(q.joins) + 1 != len(q.tables):
            counters["upstream_join_count"] += 1
            continue
        key, tmpl, tables = query_keys(q)
        if key in final_keys:
            counters["exact_final_overlap"] += 1
            continue
        if key in seen:
            counters["duplicate"] += 1
            continue
        try:
            features = featurize(stats, q, artifact_compat=True)
        except (KeyError, ValueError) as exc:
            counters["missing_feature_statistics"] += 1
            errors[str(exc)] += 1
            continue
        seen.add(key)
        grouped[tables].append(Candidate(r, key, tmpl, tables, features))
    counters["eligible_unique"] = len(seen)
    return grouped, dict(counters), dict(errors.most_common(10))


def ranked(rows, seed, purpose):
    return sorted(rows, key=lambda row: _hash([seed, purpose, row.key]))


def partition_groups(grouped, seed, blind_n, visible_min):
    """Select whole table sets using group size and seed only; blind labels are unused."""
    total = sum(map(len, grouped.values()))
    ordered = sorted(grouped, key=lambda g: _hash([seed, "blind-group", g]))
    held = set()
    count = 0
    for g in ordered:
        n = len(grouped[g])
        if total - count - n < visible_min:
            continue
        held.add(g)
        count += n
        if count >= blind_n:
            break
    if count < blind_n:
        raise ValueError("insufficient independent join-table groups for blind allocation")
    visible = [row for g in ordered if g not in held for row in grouped[g]]
    blind = ranked([row for g in ordered if g in held for row in grouped[g]], seed, "blind-row")[:blind_n]
    return visible, blind


def choose_visible(rows, seed, support_n, golden_n):
    scores = np.array([r.qerror for r in rows], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite baseline q-error")
    q10, q70, q90 = (float(q) for q in np.quantile(scores, [0.1, 0.7, 0.9]))
    golden = ranked([r for r in rows if q10 <= r.qerror <= q70], seed, "golden")[:golden_n]
    used = {r.key for r in golden}
    remaining = [r for r in rows if r.key not in used]
    high = ranked([r for r in remaining if r.qerror >= q90], seed, "tail")[:support_n // 5]
    high_keys = {r.key for r in high}
    support = high + ranked([r for r in remaining if r.key not in high_keys],
                            seed, "support")[:support_n - len(high)]
    if len(support) != support_n or len(golden) != golden_n:
        raise ValueError("insufficient eligible rows for the requested support or Golden set")
    return ranked(support, seed, "support-order"), golden, dict(p10=q10, p70=q70, p90=q90)


def build(input_root, official_root, dest, seed=42, threads=4):
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; use a new directory to build another snapshot")
    for name, sha in EXPECTED.items():
        check(input_root / name, sha)
    checkpoint = official_root / "results/model_params.pth"
    check(checkpoint, CHECKPOINT_SHA)
    final_keys = _sealed_keys(official_root / FINAL_SOURCE)
    grouped, counts, errors = read_pool(input_root, final_keys)
    visible, blind = partition_groups(grouped, seed, 500, 1600)
    torch.set_num_threads(threads)
    model = load_checkpoint(checkpoint, device="cpu")
    ex = [Example(r.features, r.record.pg_estimate, r.record.cardinality) for r in visible]
    predictions = predict(model, ex, batch_size=64, device="cpu")
    for r, pred in zip(visible, predictions, strict=True):
        ratio = (float(pred) + 1) / (r.record.cardinality + 1)
        r.qerror = max(ratio, 1 / ratio)
        if not isfinite(r.qerror):
            raise ValueError("nonfinite baseline q-error")
    support, golden, cuts = choose_visible(visible, seed, 600, 600)
    splits = dict(support=support, golden=golden, blind=blind)
    keys = {name: {r.key for r in values} for name, values in splits.items()}
    if keys["support"] & keys["golden"] or (keys["support"] | keys["golden"]) & keys["blind"]:
        raise AssertionError("canonical SQL overlaps")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".imdb-data-", dir=dest.parent))
    try:
        files = {}
        for name, rows in splits.items():
            p = staging / f"{name}.jsonl"
            with p.open("wb") as f:
                for row in rows:
                    f.write(_bytes(row.export()) + b"\n")
            files[p.name] = digest(p)
        seal = dict(revision=REVISION, relative_source=str(FINAL_SOURCE), source_sha256=FINAL_SHA,
                    selection_regex=r"^@(\d+)-0@$", records=70, scope="JOB-light top-level only",
                    note="The published 766-row IMDB comparison also contains subplans.")
        (staging/"final.seal.json").write_bytes(_bytes(seal) + b"\n")
        files["final.seal.json"] = digest(staging/"final.seal.json")
        manifest = dict(version=1, database="imdb", revision=REVISION, seed=seed,
                        files=files, source_sha256={str(k):v for k,v in EXPECTED.items()},
                        checkpoint_sha256=CHECKPOINT_SHA, counters=counts, top_exclusion_reasons=errors,
                        selection={"blind":"Whole physical table sets, hash-ordered before scoring, rows sampled by hash.",
                                   "support":"20% slots reserved for eligible visible P90+ q-error, remainder hash-sampled.",
                                   "golden":"Hash sample of baseline P10-P70 on eligible visible table sets.",
                                   "bias":"Only queries encodable with released IMDB fine-tune statistics are eligible.",
                                   "qerror":"max((pred+1)/(true+1), (true+1)/(pred+1))"},
                        visible_pool=len(visible), quantiles=cuts,
                        total_table_sets=len(grouped),
                        subsets={k:dict(count=len(v), table_sets=len({r.tables for r in v}),
                                        templates=len({r.template for r in v})) for k,v in splits.items()})
        (staging/"manifest.json").write_bytes(json.dumps(manifest, indent=2, sort_keys=True).encode()+b"\n")
        for p in staging.iterdir():
            p.chmod(0o400 if p.name=="blind.jsonl" else 0o444)
        if dest.exists():
            raise FileExistsError(dest)
        staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def verify(directory, expected_manifest_sha=None, *, visible_only=False):
    """Validate split bytes; pass the frozen manifest SHA to authenticate this run."""
    if expected_manifest_sha is not None:
        check(directory / "manifest.json", expected_manifest_sha)
    manifest = json.loads((directory / "manifest.json").read_text())
    filenames = ("support.jsonl", "golden.jsonl")
    if not visible_only:
        filenames += ("blind.jsonl", "final.seal.json")
    for name in filenames:
        check(directory / name, manifest["files"][name])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("cardest_doctor_assets/input"))
    parser.add_argument("--official", type=Path, default=Path("artifacts/official"))
    parser.add_argument("--out", type=Path, default=Path("doctor_runs/imdb/data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    manifest = verify(args.out) if args.verify else build(args.input, args.official, args.out, args.seed, args.threads)
    print(json.dumps(manifest["subsets"], sort_keys=True))


if __name__ == "__main__":
    main()
