"""Connected IMDB subqueries and leakage-aware, model-independent split allocation."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
import operator
from dataclasses import dataclass, field
from collections.abc import Iterable, Mapping
from typing import TypeVar

import numpy as np

from price.sql import Column, Join, Query


T = TypeVar("T")


def _find(parent: dict[T, T], key: T) -> T:
    while key != parent[key]:
        parent[key] = parent[parent[key]]
        key = parent[key]
    return key


def _column_key(column: Column) -> tuple[str, str]:
    return column.table, column.name


def _equality_classes(query: Query) -> tuple[tuple[Column, ...], ...]:
    tables = set(query.tables)
    if not tables or len(tables) != len(query.tables):
        raise ValueError("subquery expansion requires distinct, nonempty base tables")
    parent: dict[Column, Column] = {}
    for join in query.joins:
        if {join.left.table, join.right.table} - tables or join.left.table == join.right.table:
            raise ValueError("join must equate columns in distinct retained tables")
        for column in (join.left, join.right):
            parent.setdefault(column, column)
        parent[_find(parent, join.left)] = _find(parent, join.right)
    if any(predicate.column.table not in tables for predicate in query.filters):
        raise ValueError("filter refers to a table outside the query")
    groups = defaultdict(list)
    for column in sorted(parent, key=_column_key):
        groups[_find(parent, column)].append(column)
    return tuple(tuple(group) for group in sorted(groups.values(), key=lambda group: _column_key(group[0])))


def join_subgraph_signature(query: Query, *, database: str = "") -> str:
    """Canonical base-table and equijoin identity, independent of aliases and literals."""
    classes = [[_column_key(column) for column in group] for group in _equality_classes(query)]
    return json.dumps([database, sorted(query.tables), classes], ensure_ascii=False, separators=(",", ":"))


def filter_columns_signature(query: Query) -> str:
    columns = sorted({_column_key(predicate.column) for predicate in query.filters})
    return json.dumps(columns, ensure_ascii=False, separators=(",", ":"))


def _project_equalities(classes: tuple[tuple[Column, ...], ...], tables: set[str]) -> tuple[Join, ...]:
    joins = []
    for group in classes:
        retained = [column for column in group if column.table in tables]
        if len(retained) < 2:
            continue
        pivot = retained[0]
        other = next((column for column in retained[1:] if column.table != pivot.table), None)
        if other is None:
            continue
        for column in retained[1:]:
            joins.append(Join(other if column.table == pivot.table else pivot, column))
    return tuple(joins)


def _connected(tables: tuple[str, ...], joins: tuple[Join, ...]) -> bool:
    parents = {table: table for table in tables}
    for join in joins:
        parents[_find(parents, join.left.table)] = _find(parents, join.right.table)
    return len({_find(parents, table) for table in tables}) == 1


def connected_subqueries(query: Query) -> tuple[Query, ...]:
    """Enumerate all nonempty connected table subsets, including singles and root.

    An equijoin class induces equality even across an omitted intermediate
    relation. Each projection uses a deterministic cross-table spanning tree
    for that equality class. Filters are retained only when their base relation
    remains present. The result describes possible logical subqueries, while
    native PG discovery determines the actual keys bound to an audit receipt.
    """
    classes = _equality_classes(query)
    tables = tuple(sorted(query.tables))
    result = []
    for size in range(1, len(tables) + 1):
        for subset in combinations(tables, size):
            members = set(subset)
            joins = _project_equalities(classes, members)
            if _connected(subset, joins):
                filters = tuple(sorted(
                    (predicate for predicate in query.filters if predicate.column.table in members),
                    key=lambda predicate: (_column_key(predicate.column), predicate.op),
                ))
                result.append(Query(subset, joins, filters))
    if result[-1].tables != tables:
        raise ValueError("subquery expansion root must be connected")
    return tuple(result)


def render_count_sql(query: Query) -> str:
    """Emit a standalone COUNT query in the supported PRICE grammar."""
    _equality_classes(query)

    def identifier(name):
        if not name or "\x00" in name:
            raise ValueError("invalid SQL identifier")
        return '"' + name.replace('"', '""') + '"'

    def column(c):
        return f"{identifier(c.table)}.{identifier(c.name)}"

    def literal(value):
        if isinstance(value, str) and "\x00" not in value:
            return "'" + value.replace("'", "''") + "'"
        if type(value) is int or type(value) is float and math.isfinite(value):
            return str(value)
        raise ValueError("invalid SQL predicate literal")

    conditions = [f"{column(join.left)} = {column(join.right)}" for join in query.joins]
    for p in query.filters:
        if p.op not in {"=", "<", "<=", ">", ">="}:
            raise ValueError("unsupported SQL predicate")
        conditions.append(f"{column(p.column)} {p.op} {literal(p.value)}")
    sql = "SELECT COUNT(*) FROM " + ", ".join(identifier(table) for table in query.tables)
    return sql + " WHERE " + " AND ".join(conditions) if conditions else sql


@dataclass(frozen=True, eq=False)
class SubQueryRecord:
    uid: str
    root_sql_id: str
    subplan_id: str
    join_subgraph_sig: str
    filter_cols_sig: str
    num_joins: int
    num_filters: int
    true_log_card: float
    aligned_feat_vec: np.ndarray = field(repr=False)
    model_input: object = field(repr=False)

    def __post_init__(self):
        if any(not isinstance(value, str) or not value for value in
               (self.uid, self.root_sql_id, self.subplan_id, self.join_subgraph_sig, self.filter_cols_sig)):
            raise ValueError("subquery identity and signatures must be nonempty strings")
        if any(type(value) is not int or value < 0 for value in (self.num_joins, self.num_filters)):
            raise ValueError("predicate counts must be nonnegative integers")
        if not math.isfinite(self.true_log_card) or self.true_log_card < 0:
            raise ValueError("true log cardinality must be finite and nonnegative")
        vector = np.asarray(self.aligned_feat_vec, dtype=np.float64)
        if (vector.ndim != 1 or not vector.size or not np.isfinite(vector).all()
                or np.any((vector < 0) | (vector > 1))):
            raise ValueError("aligned feature vector must be a finite, nonempty 1-D array in [0, 1]")
        object.__setattr__(self, "aligned_feat_vec", np.frombuffer(vector.tobytes(), dtype=np.float64))


def make_subquery_record(root_sql_id: str, subplan_id: int | str, query: Query, *, true_cardinality: int,
                         aligned_feat_vec, model_input, database: str = "") -> SubQueryRecord:
    """Attach verified truth and caller-provided aligned/native features to one subquery."""
    try:
        if isinstance(true_cardinality, (bool, np.bool_)):
            raise TypeError
        count = operator.index(true_cardinality)
    except TypeError:
        raise ValueError("true cardinality must be an exact nonnegative integer") from None
    if count < 0:
        raise ValueError("true cardinality must be an exact nonnegative integer")
    if type(subplan_id) not in (int, str) or isinstance(subplan_id, int) and subplan_id < 0:
        raise ValueError("subplan ID must be a string or a nonnegative integer")
    subplan_id = str(subplan_id)
    return SubQueryRecord(f"{root_sql_id}_sub{subplan_id}", root_sql_id, subplan_id,
                          join_subgraph_signature(query, database=database), filter_columns_signature(query),
                          len(query.joins), len(query.filters), math.log(max(1, count)),
                          aligned_feat_vec, model_input)


@dataclass(frozen=True)
class CollisionPair:
    left_uid: str
    right_uid: str
    mean_l1_distance: float
    true_log_gap: float


@dataclass(frozen=True)
class ValidationControls:
    positive_overestimate_uids: tuple[str, ...]
    collision_pairs: tuple[CollisionPair, ...]


def validation_controls(records: Iterable[SubQueryRecord],
                        predicted_log_by_uid: Mapping[str, float], *,
                        alignment_layout_by_uid: Mapping[str, str] | None = None,
                        pg_log_estimate_by_uid: Mapping[str, float] | None = None,
                        query_identity_by_uid: Mapping[str, str] | None = None) -> ValidationControls:
    """Calculate private validation targets for a split, outside of model input.

    A negative witness requires verified cardinalities that differ by over 10x
    and nearly identical aligned features in the same join and filter-column
    structure. A supplied model layout narrows that structure to comparable
    vectors. A supplied log1p planner input gets a separate 10x gap check
    so a large difference cannot be diluted by the vector's other dimensions.
    Canonical SQL identities collapse duplicate inputs to their first UID for
    negative witnesses while keeping positive evidence per record.
    """
    positive = []
    collisions = []
    groups = defaultdict(list)
    observed = set()
    sql_truths = {}
    sql_inputs = defaultdict(list)
    pg_logs = {}
    for record in sorted(records, key=lambda item: item.uid):
        if record.uid in observed:
            raise ValueError("duplicate subquery identity in validation controls")
        observed.add(record.uid)
        prediction = predicted_log_by_uid.get(record.uid)
        if prediction is None or not math.isfinite(prediction) or prediction < 0:
            raise ValueError(f"missing or invalid baseline log prediction for {record.uid!r}")
        if record.num_joins >= 4 and prediction - record.true_log_card > 2.5:
            positive.append(record.uid)

        layout = None
        if alignment_layout_by_uid is not None:
            layout = alignment_layout_by_uid.get(record.uid)
            if not isinstance(layout, str) or not layout:
                raise ValueError(f"missing or invalid native alignment layout for {record.uid!r}")
        pg_log = None
        if pg_log_estimate_by_uid is not None:
            pg_log = pg_log_estimate_by_uid.get(record.uid)
            if pg_log is None or not math.isfinite(pg_log) or pg_log < 0:
                raise ValueError(f"missing or invalid PG log estimate for {record.uid!r}")
            pg_logs[record.uid] = pg_log

        structure = (record.join_subgraph_sig, record.filter_cols_sig)
        if query_identity_by_uid is not None:
            identity = query_identity_by_uid.get(record.uid)
            if not isinstance(identity, str) or not identity:
                raise ValueError(f"missing or invalid canonical SQL identity for {record.uid!r}")
            sql_key = (*structure, identity)
            if sql_truths.setdefault(sql_key, record.true_log_card) != record.true_log_card:
                raise ValueError(f"canonical SQL identity has inconsistent truth for {record.uid!r}")
            checksum = hashlib.sha256(record.aligned_feat_vec).digest()
            variants = sql_inputs[(*sql_key, layout, pg_log, checksum)]
            if any(np.array_equal(other, record.aligned_feat_vec) for other in variants):
                continue
            variants.append(record.aligned_feat_vec)
        groups[(*structure, layout)].append(record)

    gap_limit = math.log(10)
    for group in groups.values():
        if any(record.aligned_feat_vec.shape != group[0].aligned_feat_vec.shape for record in group):
            raise ValueError("records in the same structure must have the same aligned feature dimensions")
        by_truth = sorted(group, key=lambda item: item.true_log_card)
        first_higher = 0
        group_pairs = []
        for low in by_truth:
            while (first_higher < len(by_truth)
                   and by_truth[first_higher].true_log_card - low.true_log_card <= gap_limit):
                first_higher += 1
            for index in range(first_higher, len(by_truth)):
                high = by_truth[index]
                if pg_logs and abs(pg_logs[low.uid] - pg_logs[high.uid]) > gap_limit:
                    continue
                distance = float(np.mean(np.abs(low.aligned_feat_vec - high.aligned_feat_vec)))
                if distance < 0.03:
                    left_uid, right_uid = sorted((low.uid, high.uid))
                    group_pairs.append(CollisionPair(left_uid, right_uid, distance,
                                                     high.true_log_card - low.true_log_card))
        collisions.extend(sorted(group_pairs, key=lambda pair: (pair.left_uid, pair.right_uid)))
    return ValidationControls(tuple(positive), tuple(collisions))


class SplitCapacityError(ValueError):
    """The requested role quotas cannot be filled under subgraph isolation."""


def _family_groups(root_subgraphs: Mapping[str, Iterable[str]]) -> list[tuple[str, ...]]:
    parents = {uid: uid for uid in root_subgraphs}
    owners = {}
    for uid, signatures in root_subgraphs.items():
        if not isinstance(uid, str) or not uid or isinstance(signatures, str):
            raise ValueError("root IDs must be nonempty strings with an iterable of subgraph signatures")
        signatures = tuple(signatures)
        if not signatures or any(not isinstance(key, str) or not key for key in signatures):
            raise ValueError(f"root {uid!r} lacks nonempty subgraph signatures")
        for signature in signatures:
            first = owners.setdefault(signature, uid)
            parents[_find(parents, uid)] = _find(parents, first)
    groups = defaultdict(list)
    for uid in sorted(parents):
        groups[_find(parents, uid)].append(uid)
    return sorted(tuple(group) for group in groups.values())


def _allocate(capacities: list[tuple[int, ...]], quotas: tuple[int, ...]):
    """Find a one-role assignment of component capacities, allowing excess to be unused."""
    role_count = len(quotas)
    zero = ((0,) * role_count, 0)
    suffix = [zero for _ in range(len(capacities) + 1)]
    for i in range(len(capacities) - 1, -1, -1):
        previous, total = suffix[i + 1]
        cap = capacities[i]
        suffix[i] = (tuple(a + b for a, b in zip(previous, cap)), total + max(cap))

    stack = [(0, quotas, None)]
    visited = set()
    while stack:
        index, remaining, choices = stack.pop()
        if not any(remaining):
            return choices
        state = (index, remaining)
        if state in visited:
            continue
        visited.add(state)
        available, total = suffix[index]
        if sum(remaining) > total or any(want > have for want, have in zip(remaining, available)):
            continue
        cap = capacities[index]
        roles = [j for j, want in enumerate(remaining) if want and cap[j]]
        if not roles:
            stack.append((index + 1, remaining, choices))
            continue
        # A component that can satisfy a remaining quota never needs to be discarded:
        # allocating it to a needy role only decreases later requirements.
        for role in sorted(roles, key=lambda j: remaining[j] / available[j]):
            take = min(remaining[role], cap[role])
            next_remaining = list(remaining)
            next_remaining[role] -= take
            stack.append((index + 1, tuple(next_remaining), (index, role, take, choices)))
    return None


def allocate_splits(root_subgraphs: Mapping[str, Iterable[str]], quotas: Mapping[str, int], *,
                    eligible_roles: Mapping[str, Iterable[str]] | None = None,
                    seed: int = 42) -> dict[str, tuple[str, ...]]:
    """Allocate exact root quotas while isolating every connected subquery signature.

    Connected components of the root/subgraph incidence graph are eligible for
    one role only, including transitive overlaps, even if some roots go unused.
    Role eligibility can restrict labels/quality bands/domain and can represent
    separate in-domain and cross-domain Golden quotas. The allocator never
    opens SQL sources or infers eligibility from frozen-test labels.
    """
    if any(not isinstance(role, str) or not role or type(value) is not int or value < 0
           for role, value in quotas.items()):
        raise ValueError("split quotas must use nonempty role names and nonnegative integers")
    roles = tuple(sorted(quotas))
    wanted = tuple(quotas[role] for role in roles)
    families = _family_groups(root_subgraphs)
    if not any(wanted):
        return {role: () for role in roles}
    eligible = {}
    for uid, names in (eligible_roles or {}).items():
        if isinstance(names, str):
            raise ValueError("root eligibility must be an iterable of role names")
        eligible[uid] = frozenset(names)
    if set(eligible) - root_subgraphs.keys() or any(names - quotas.keys() for names in eligible.values()):
        raise ValueError("eligibility refers to an unknown root or split")
    all_roles = frozenset(roles)

    def rank(uid):
        return hashlib.sha256(json.dumps([seed, uid], ensure_ascii=False).encode()).digest(), uid

    options = [tuple(tuple(uid for uid in sorted(group, key=rank)
                           if role in eligible.get(uid, all_roles)) for role in roles) for group in families]
    options.sort(key=lambda group: (-max(map(len, group)), tuple(rank(uid) for role in group for uid in role)))
    capacities = [tuple(map(len, group)) for group in options]
    chosen = _allocate(capacities, wanted)
    if chosen is None:
        available = dict(zip(roles, (sum(cap[j] for cap in capacities) for j in range(len(roles)))))
        largest = max(map(len, families), default=0)
        raise SplitCapacityError(
            f"cannot allocate isolated roots for {dict(quotas)}: {len(families)} subgraph components, "
            f"largest={largest}, eligible roots by role={available}"
        )
    selections = {role: [] for role in roles}
    while chosen is not None:
        family, role, take, chosen = chosen
        selections[roles[role]].extend(options[family][role][:take])
    return {role: tuple(sorted(ids, key=rank)) for role, ids in selections.items()}
