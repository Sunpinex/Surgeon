"""Registered development sampling with semantic provenance and exact-input audits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from numbers import Real
import operator
from pathlib import Path

import numpy as np

from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import Predicate, Query, parse_sql
from wsp_card.core.subquery_data import (
    filter_columns_signature, join_subgraph_signature, render_count_sql,
)


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _numeric(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("numeric domains require finite real values")
    value = float(value)
    return int(value) if value.is_integer() else value


def _domain_value(value):
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("category literals must not contain NUL")
        return value
    return _numeric(value)


def _domain_order(value):
    return (1, value) if isinstance(value, str) else (0, value)


def _eligible(predicate, domains):
    column = f"{predicate.column.table}.{predicate.column.name}"
    if column not in domains:
        return False
    value = _domain_value(predicate.value)
    if isinstance(value, str) and predicate.op != "=":
        raise ValueError("string categories support equality predicates only")
    if any(isinstance(item, str) for item in domains[column]) and predicate.op != "=":
        raise ValueError("string category domains support equality predicates only")
    return True


def _ordered(query):
    joins = tuple(sorted(query.joins, key=lambda join: (
        join.left.table, join.left.name, join.right.table, join.right.name)))
    filters = tuple(sorted(query.filters, key=lambda p: (p.column.table, p.column.name, p.op, str(p.value))))
    return Query(tuple(sorted(query.tables)), joins, filters)


def semantic_source(database, query_or_sql, *, schema=None):
    """Identify the actual parent SQL, independent of aliases and caller IDs."""
    if not isinstance(database, str) or not database:
        raise ValueError("database identity is required")
    query = parse_sql(query_or_sql, schema) if isinstance(query_or_sql, str) else query_or_sql
    if not isinstance(query, Query):
        raise ValueError("a parsed query or supported SQL is required")
    return _hash([database, _semantic_key(query)])


@dataclass(frozen=True)
class SamplingConfig:
    seed: int = 20261205
    batches: int = 2
    sources_per_layout: int = 10
    variants_per_source: int = 8
    max_candidates_per_layout: int = 160
    root_attempts_per_source: int = 20

    def __post_init__(self):
        for name in ("batches", "sources_per_layout", "variants_per_source",
                     "max_candidates_per_layout", "root_attempts_per_source"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("sampling budgets must be positive integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.batches != 2:
            raise ValueError("the registered sampler requires two independent batches")
        if self.max_candidates_per_layout > self.batches * self.sources_per_layout * self.variants_per_source:
            raise ValueError("candidate cap exceeds the registered source and variant budget")


def register_plan(anchors, domains, output, *, schemas=None, excluded_sql=(),
                  categorical_columns=None, config=SamplingConfig()):
    """Bind label-free templates, finite domains and budgets before measurement.

    Operator files may contain SQL and must stay in the private output directory.
    Published reports should use the returned counters, not the private row files.
    """
    if not isinstance(config, SamplingConfig):
        raise ValueError("config must be SamplingConfig")
    schemas = {} if schemas is None else json.loads(json.dumps(schemas))
    normalized_domains, categories = {}, {}
    categorical_columns = {} if categorical_columns is None else categorical_columns
    if not isinstance(categorical_columns, dict):
        raise ValueError("categorical columns require a database mapping")
    for database, columns in sorted(domains.items()):
        if not isinstance(database, str) or not database or not isinstance(columns, dict):
            raise ValueError("domains require database and table.column mappings")
        normalized_domains[database] = {}
        supplied_categories = categorical_columns.get(database, ())
        if isinstance(supplied_categories, str):
            raise ValueError("categorical columns must be a collection")
        categories[database] = set(supplied_categories)
        for column, values in sorted(columns.items()):
            if not isinstance(column, str) or column.count(".") != 1:
                raise ValueError("domain columns must use table.column names")
            grid = sorted({_domain_value(value) for value in values}, key=_domain_order)
            if not grid:
                raise ValueError("empty numeric domain")
            normalized_domains[database][column] = grid
            if any(isinstance(value, str) for value in grid):
                categories[database].add(column)
        if not categories[database] <= normalized_domains[database].keys():
            raise ValueError("categorical columns must have registered domains")
    if set(categorical_columns) - set(normalized_domains):
        raise ValueError("categorical database has no registered domains")
    normalized, seen = [], set()
    excluded = set()
    for anchor in anchors:
        if not isinstance(anchor, dict) or not {"uid", "database", "sql", "sources", "layout"} <= anchor.keys():
            raise ValueError("anchors require identity, SQL, layout and parent provenance")
        uid, database = anchor["uid"], anchor["database"]
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ValueError("anchor identities must be nonempty and unique")
        if database not in normalized_domains:
            raise ValueError("database has no registered domains")
        if isinstance(anchor["sources"], str):
            raise ValueError("parent sources must be a collection")
        sources = sorted(set(anchor["sources"]))
        if not sources or any(not isinstance(value, str) or not value for value in sources):
            raise ValueError("anchors require complete parent sources")
        if not isinstance(anchor["layout"], str) or not anchor["layout"]:
            raise ValueError("a registered layout is required")
        query = _ordered(parse_sql(anchor["sql"], schemas.get(database)))
        # Domain presence, rather than a hand-picked column list, determines eligible predicates.
        eligible = [p for p in query.filters if _eligible(p, normalized_domains[database])]
        if not eligible:
            raise ValueError("anchor has no predicate in its registered domains")
        normalized.append(dict(uid=uid, database=database, sql=render_count_sql(query),
                               sources=sources, layout=anchor["layout"]))
        excluded.add(semantic_source(database, query))
        seen.add(uid)
    if not normalized:
        raise ValueError("at least one anchor is required")
    for record in excluded_sql:
        if not isinstance(record, dict) or set(record) != {"database", "sql"}:
            raise ValueError("excluded SQL records require database and SQL only")
        database = record["database"]
        excluded.add(semantic_source(database, record["sql"], schema=schemas.get(database)))
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("sampling output must be a new directory")
    payload = dict(schema=1, purpose="development_sampling", output=str(output),
        sampler_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), numpy_version=np.__version__,
        config=asdict(config), anchors=sorted(normalized, key=lambda row: row["uid"]),
        domains=normalized_domains, categorical_columns={database: sorted(values) for database, values in categories.items()},
        schemas=schemas, excluded_semantic_ids=sorted(excluded),
        source_definition="database plus full parent SQL semantic identity; variants share that parent",
        mutation="new parent literals sampled from fixed domains; children change at most one predicate to an adjacent registered value; category order is not a numeric distance",
        exit_condition="fixed source slots and root attempts; no budget expansion after shortfall",
        truth_selection="no measurement labels or probe scores used for drawing")
    payload["plan_fingerprint"] = _hash(payload)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    _save(output / "plan.json", payload)
    return payload


def _validated_plan(plan):
    if not isinstance(plan, dict) or plan.get("schema") != 1 or plan.get("purpose") != "development_sampling":
        raise ValueError("a registered sampling plan is required")
    payload = {key: value for key, value in plan.items() if key != "plan_fingerprint"}
    if _hash(payload) != plan.get("plan_fingerprint"):
        raise ValueError("registered sampling plan was modified")
    if sha256(Path(__file__).read_bytes()).hexdigest() != plan.get("sampler_sha256"):
        raise ValueError("sampler source differs from registration")
    stored = json.loads((Path(plan["output"]) / "plan.json").read_text())
    if stored != plan:
        raise ValueError("sampling plan differs from its persisted registration")
    return SamplingConfig(**plan["config"])


def _valid_intervals(filters):
    bounds = defaultdict(lambda: [-math.inf, math.inf, False, False, []])
    for predicate in filters:
        value = _domain_value(predicate.value)
        bound = bounds[predicate.column]
        if predicate.op == "=":
            bound[4].append(value)
        elif isinstance(value, str):
            return False
        elif predicate.op in (">", ">="):
            if value > bound[0]:
                bound[0], bound[2] = value, predicate.op == ">"
            elif value == bound[0]:
                bound[2] |= predicate.op == ">"
        elif predicate.op in ("<", "<="):
            if value < bound[1]:
                bound[1], bound[3] = value, predicate.op == "<"
            elif value == bound[1]:
                bound[3] |= predicate.op == "<"
    for low, high, strict_low, strict_high, equals in bounds.values():
        if low > high or low == high and (strict_low or strict_high):
            return False
        if equals:
            if len(set(equals)) > 1:
                return False
            if isinstance(equals[0], str):
                if low != -math.inf or high != math.inf:
                    return False
            elif (not low <= equals[0] <= high or equals[0] == low and strict_low
                  or equals[0] == high and strict_high):
                return False
    return True


def draw_candidates(plan):
    """Draw the immutable candidate population without calling a database."""
    config = _validated_plan(plan)
    groups = defaultdict(list)
    for anchor in plan["anchors"]:
        groups[anchor["database"], anchor["layout"]].append(anchor)
    seen_sql = set(plan["excluded_semantic_ids"])
    seen_parents = set(seen_sql)
    candidates, layouts = [], {}
    for (database, layout), templates in sorted(groups.items()):
        count = Counter(requested_sources=config.batches * config.sources_per_layout,
                        source_slots=0, root_attempts=0, accepted_sources=0, candidates=0)
        key = _hash([database, layout])
        for batch in range(config.batches):
            rng = np.random.default_rng(np.random.SeedSequence([config.seed, batch, int(key[:8], 16)]))
            for slot in range(config.sources_per_layout):
                count["source_slots"] += 1
                if count["candidates"] >= config.max_candidates_per_layout:
                    count["slots_after_cap"] += 1
                    continue
                anchor = templates[slot % len(templates)]
                template = parse_sql(anchor["sql"], plan["schemas"].get(database))
                eligible = [i for i, p in enumerate(template.filters)
                            if _eligible(p, plan["domains"][database])]
                root = None
                for _ in range(config.root_attempts_per_source):
                    count["root_attempts"] += 1
                    filters = list(template.filters)
                    for index in eligible:
                        predicate = filters[index]
                        grid = plan["domains"][database][f"{predicate.column.table}.{predicate.column.name}"]
                        filters[index] = Predicate(predicate.column, predicate.op, grid[int(rng.integers(len(grid)))])
                    if not _valid_intervals(filters):
                        count["invalid_parent_intervals"] += 1
                        continue
                    proposal = _ordered(Query(template.tables, template.joins, tuple(filters)))
                    parent = semantic_source(database, proposal)
                    if parent in seen_parents or parent in seen_sql:
                        count["duplicate_parents"] += 1
                        continue
                    root = proposal
                    break
                if root is None:
                    count["unfilled_source_slots"] += 1
                    continue
                parent_sql = render_count_sql(root)
                parent = semantic_source(database, root)
                seen_parents.add(parent)
                count["accepted_sources"] += 1
                variants = [root]
                mutable = [i for i, p in enumerate(root.filters)
                           if _eligible(p, plan["domains"][database])]
                options = []
                for index in mutable:
                    predicate = root.filters[index]
                    grid = plan["domains"][database][f"{predicate.column.table}.{predicate.column.name}"]
                    position = grid.index(_domain_value(predicate.value))
                    for other in (position - 1, position + 1):
                        if not 0 <= other < len(grid):
                            continue
                        filters = list(root.filters)
                        filters[index] = Predicate(predicate.column, predicate.op, grid[other])
                        if _valid_intervals(filters):
                            options.append(_ordered(Query(root.tables, root.joins, tuple(filters))))
                        else:
                            count["invalid_variant_intervals"] += 1
                if options:
                    variants.extend(options[i] for i in rng.permutation(len(options))[:config.variants_per_source - 1])
                for variant, query in enumerate(variants):
                    if count["candidates"] >= config.max_candidates_per_layout:
                        break
                    uid = semantic_source(database, query)
                    if uid in seen_sql:
                        count["duplicate_candidates"] += 1
                        continue
                    seen_sql.add(uid)
                    candidates.append(dict(uid=uid, database=database, sql=render_count_sql(query),
                        sources=[parent], parent_sql=parent_sql, batch=batch, source_slot=slot,
                        variant=variant, layout=layout, anchor_uid=anchor["uid"]))
                    count["candidates"] += 1
        count["shortfall"] = config.max_candidates_per_layout - count["candidates"]
        layouts[key] = dict(database=database, layout=layout, counts=dict(count))
    return dict(plan_fingerprint=plan["plan_fingerprint"], candidates=candidates, layouts=layouts,
                totals=dict(candidates=len(candidates), layouts=len(layouts)))


def _native_width(layout):
    try:
        bins, groups = json.loads(layout)
        if (type(bins) is not int or bins < 1 or not isinstance(groups, list)
                or len(groups) != 4 or any(not isinstance(group, list) for group in groups)):
            raise ValueError
        return 1 + sum(len(group) * width for group, width in zip(groups, (bins, bins, 4, bins + 3), strict=True))
    except (TypeError, ValueError, json.JSONDecodeError):
        raise ValueError("measurement requires the complete native PRICE layout") from None


def audit_measured(candidates, measurements):
    """Validate exact counts, full PRICE vectors and the native PG channel."""
    candidates = list(candidates)
    if len({row["uid"] for row in candidates}) != len(candidates):
        raise ValueError("duplicate candidate identity")
    if isinstance(measurements, dict):
        measured = measurements
    else:
        measured = {row["uid"]: row for row in measurements}
        if len(measured) != len(measurements):
            raise ValueError("duplicate measured identity")
    if set(measured) != {row["uid"] for row in candidates}:
        raise ValueError("measurement population differs from candidate registration")
    result = []
    for candidate in candidates:
        row = measured[candidate["uid"]]
        if not isinstance(row, dict) or not {"truth", "features", "layout", "pg_estimate"} <= row.keys():
            raise ValueError("measurement requires truth, full features, layout and PG estimate")
        database = candidate["database"]
        if candidate["sources"] != [semantic_source(database, candidate["parent_sql"])]:
            raise ValueError("parent provenance differs from its actual SQL")
        if candidate["uid"] != semantic_source(database, candidate["sql"]):
            raise ValueError("candidate identity differs from its SQL")
        try:
            if isinstance(row["truth"], (bool, np.bool_)):
                raise TypeError
            truth = operator.index(row["truth"])
        except (TypeError, KeyError):
            raise ValueError("exact truth must be a nonnegative integer") from None
        if truth < 0:
            raise ValueError("exact truth must be a nonnegative integer")
        layout = row.get("layout")
        features = np.asarray(row.get("features"), dtype="<f8")
        if (features.ndim != 1 or features.size != _native_width(layout)
                or not np.isfinite(features).all() or np.any((features < 0) | (features > 1))):
            raise ValueError("measurement must contain the complete finite native PRICE input")
        pg = _numeric(row["pg_estimate"])
        if not 0 <= pg <= float(np.finfo(np.float32).max):
            raise ValueError("PG estimate is outside the native float32 range")
        expected_pg = math.log1p(float(np.float32(pg))) / math.log1p(float(np.finfo(np.float32).max))
        if features[-1] != expected_pg:
            raise ValueError("the native PG input channel differs from the measured PG estimate")
        query = parse_sql(candidate["sql"])
        structure = [database, join_subgraph_signature(query, database=database),
                     filter_columns_signature(query), layout]
        result.append(dict(uid=candidate["uid"], database=database, sources=list(candidate["sources"]),
                           structure=structure, features=features.tolist(), truth=truth,
                           pg_estimate=pg, feature_sha256=sha256(features.tobytes()).hexdigest()))
    return result


def assess_collisions(records, *, truth_floor=10.0, truth_gap=2.0):
    """Count exact-input conflicts with independent parents, without changing labels."""
    if (isinstance(truth_floor, bool) or not isinstance(truth_floor, Real)
            or not math.isfinite(truth_floor) or truth_floor < 1
            or isinstance(truth_gap, bool) or not isinstance(truth_gap, Real)
            or not math.isfinite(truth_gap) or truth_gap <= 0):
        raise ValueError("truth floor and gap must be finite positive values")
    records = list(records)
    if len({row["uid"] for row in records}) != len(records):
        raise ValueError("duplicate audited identity")
    groups = defaultdict(list)
    for row in records:
        features = np.asarray(row["features"], dtype="<f8")
        if (not row["sources"] or any(not isinstance(source, str) or not source for source in row["sources"])
                or features.ndim != 1 or not np.isfinite(features).all()
                or len(row["structure"]) != 4 or features.size != _native_width(row["structure"][-1])):
            raise ValueError("audited records require complete native inputs and parent sources")
        if sha256(features.tobytes()).hexdigest() != row["feature_sha256"]:
            raise ValueError("audited feature fingerprint differs")
        groups[_hash(row["structure"]), features.tobytes()].append(row)
    pairs, witnesses = [], defaultdict(list)
    for members in groups.values():
        for left, right in combinations(members, 2):
            if not set(left["sources"]).isdisjoint(right["sources"]):
                continue
            gap = abs(math.log(max(truth_floor, left["truth"])) - math.log(max(truth_floor, right["truth"])))
            if gap <= truth_gap:
                continue
            pairs.append(dict(left=left["uid"], right=right["uid"], truth_log_gap=gap))
            witnesses[left["uid"]].append(right)
            witnesses[right["uid"]].append(left)
    double = []
    for uid, peers in witnesses.items():
        if any(set(a["sources"]).isdisjoint(b["sources"]) for a, b in combinations(peers, 2)):
            double.append(uid)
    return dict(rows=len(records), exact_input_groups=len(groups),
        duplicate_input_groups=sum(len(rows) > 1 for rows in groups.values()),
        independent_conflict_pairs=len(pairs), conflict_pairs=pairs,
        conflict_targets=len(witnesses), two_independent_conflict_targets=sorted(double),
        truth_floor=float(truth_floor), truth_gap=float(truth_gap),
        classification="auxiliary exact-input evidence; original probe decisions remain separate")


def run_sampling(plan, measure, output=None):
    """Measure the registered finite draw; callbacks own their read-only PG context."""
    _validated_plan(plan)
    directory = Path(plan["output"])
    if output is not None and Path(output).resolve() != directory:
        raise ValueError("sampling output differs from registration")
    if not callable(measure):
        raise ValueError("measurement callback is required")
    _save(directory / "started.json", dict(plan_fingerprint=plan["plan_fingerprint"]))
    draw = draw_candidates(plan)
    _save(directory / "candidates.json", draw)
    measurements, records = {}, []
    try:
        with (directory / "measurement-events.jsonl").open("x") as events:
            for candidate in draw["candidates"]:
                uid = candidate["uid"]
                measurements[uid] = measure(candidate)
                checked = audit_measured([candidate], {uid: measurements[uid]})[0]
                records.append(checked)
                events.write(json.dumps(checked, sort_keys=True, allow_nan=False) + "\n")
                events.flush()
        collisions = assess_collisions(records)
        _save(directory / "measured.json", records)
        _save(directory / "collisions.json", collisions)
        summary = dict(status="measured", plan_fingerprint=plan["plan_fingerprint"],
            measured=len(records), layouts=draw["layouts"],
            independent_conflict_pairs=collisions["independent_conflict_pairs"],
            two_independent_conflict_targets=len(collisions["two_independent_conflict_targets"]),
            shortfall=sum(row["counts"]["shortfall"] for row in draw["layouts"].values()),
            thresholds_changed=False, original_targets_modified=False)
        _save(directory / "summary.json", summary)
        return dict(summary=summary, candidates=draw["candidates"], records=records, collisions=collisions)
    except Exception as error:
        _save(directory / "failed.json", dict(status="failed", completed_callbacks=len(measurements),
                                              validated_rows=len(records),
                                              error_type=type(error).__name__))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    plan = register_plan(spec["anchors"], spec["domains"], args.output,
        schemas=spec.get("schemas"), excluded_sql=spec.get("excluded_sql", ()),
        categorical_columns=spec.get("categorical_columns"),
        config=SamplingConfig(**spec.get("config", {})))
    result = draw_candidates(plan)
    _save(args.output / "candidates.json", result)
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
