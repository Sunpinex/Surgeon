"""MSCN table bitmaps and database-qualified predicate and join vocabularies."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

from cardest_doctor.adapters.mscn_adapter import MSCNExample
from price.sql import parse_sql


_FORMAT = "wsp-mscn-features-v1"
_SAMPLING = "numpy-PCG64-per-table-without-replacement"
_NORMALIZATION = "(literal-minimum)/max(1,maximum-minimum)"
_OPS = ("<", "<=", "=", ">", ">=")
_COMPARE = {"<": np.less, "<=": np.less_equal, "=": np.equal,
            ">": np.greater, ">=": np.greater_equal}
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    return float(value)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _immutable(value, dtype):
    values = np.asarray(value, dtype=dtype)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _join(database, left, right):
    _text(database, "join database")
    if (not isinstance(left, (tuple, list)) or not isinstance(right, (tuple, list))
            or len(left) != 2 or len(right) != 2):
        raise ValueError("join endpoints must be table and column pairs")
    left, right = tuple(left), tuple(right)
    for value in (*left, *right):
        _text(value, "join endpoint")
    if left[0] == right[0]:
        raise ValueError("joins must connect distinct tables")
    return database, *sorted((left, right))


class JointMSCNFeatures:
    """Freeze label-free numeric table samples for one or more databases.

    Each table gets a database-qualified identity and a fixed-width bitmap.
    Small tables contribute every physical row; the remaining bits stay zero.
    States contain the sampled values and ranges needed for exact reloading.
    """

    def __init__(self, databases, joins, *, bits=1000, seed=20261205, source_sha256):
        if type(bits) is not int or bits < 1:
            raise ValueError("bits must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        _text(source_sha256, "source_sha256")
        if not isinstance(databases, dict) or not databases:
            raise ValueError("at least one numeric database is required")
        for database in databases:
            _text(database, "database")
        tables = []
        for database, physical in sorted(databases.items()):
            _text(database, "database")
            if not isinstance(physical, dict) or not physical:
                raise ValueError("each database must contain tables")
            for table in physical:
                _text(table, "table")
            for table, columns in sorted(physical.items()):
                _text(table, "table")
                if not isinstance(columns, dict) or not columns:
                    raise ValueError("each table must contain numeric columns")
                for column in columns:
                    _text(column, "column")
                arrays = {}
                for column, raw in sorted(columns.items()):
                    _text(column, "column")
                    if np.iscomplexobj(raw):
                        raise ValueError("columns must contain real numeric values")
                    try:
                        values = np.asarray(raw, dtype=np.float64)
                    except (TypeError, ValueError) as error:
                        raise ValueError("columns must contain numeric values or NULL") from error
                    if values.ndim != 1 or np.isinf(values).any():
                        raise ValueError("columns must be one-dimensional and finite apart from NULL")
                    arrays[column] = values.copy()
                lengths = {len(values) for values in arrays.values()}
                if len(lengths) != 1:
                    raise ValueError("table columns must have equal row counts")
                count = lengths.pop()
                size = min(bits, count)
                table_seed = int.from_bytes(sha256(_canonical([seed, database, table]).encode()).digest()[:8], "little")
                rng = np.random.Generator(np.random.PCG64(table_seed))
                indices = rng.choice(count, size, replace=False).tolist() if size else []
                encoded = []
                for column, values in arrays.items():
                    present = values[~np.isnan(values)]
                    lower = float(present.min()) if len(present) else 0.0
                    upper = float(present.max()) if len(present) else 0.0
                    sample = [None if np.isnan(value) else float(value) for value in values[indices]]
                    encoded.append(dict(name=column, range=[lower, upper], sample=sample + [None] * (bits - size)))
                tables.append(dict(database=database, table=table, rows=count, sample_indices=indices,
                                   valid_bits=[True] * size + [False] * (bits - size), columns=encoded))
        try:
            edges = sorted({_join(database, left, right) for database, left, right in joins})
        except (TypeError, ValueError) as error:
            raise ValueError("joins must contain database and two table-column endpoints") from error
        payload = dict(format=_FORMAT, sampling=_SAMPLING, operators=list(_OPS),
                       literal_normalization=_NORMALIZATION, source_sha256=source_sha256,
                       bits=bits, seed=seed, tables=tables,
                       joins=[dict(database=database, left=list(left), right=list(right))
                              for database, left, right in edges])
        payload["encoding_id"] = sha256(_canonical(payload).encode()).hexdigest()
        self._load(payload)

    @classmethod
    def from_state(cls, state):
        """Validate and restore a JSON-safe state without resampling table rows."""
        result = cls.__new__(cls)
        result._load(state)
        return result

    def _load(self, state):
        if not isinstance(state, dict) or set(state) != {
                "format", "sampling", "operators", "literal_normalization", "source_sha256",
                "bits", "seed", "tables", "joins", "encoding_id"}:
            raise ValueError("encoder state has unexpected or missing fields")
        payload = {key: value for key, value in state.items() if key != "encoding_id"}
        expected = sha256(_canonical(payload).encode()).hexdigest()
        if state["encoding_id"] != expected:
            raise ValueError("encoder state fingerprint differs")
        if state["format"] != _FORMAT or state["sampling"] != _SAMPLING:
            raise ValueError("unsupported encoder state format or sampling rule")
        if state["operators"] != list(_OPS) or state["literal_normalization"] != _NORMALIZATION:
            raise ValueError("unsupported operator vocabulary or literal normalization")
        bits, seed = state["bits"], state["seed"]
        if type(bits) is not int or bits < 1 or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid bitmap width or seed")
        _text(state["source_sha256"], "source_sha256")
        tables, columns, schemas = [], [], defaultdict(dict)
        samples, valid, ranges, metadata = {}, {}, {}, {}
        if not isinstance(state["tables"], list) or not state["tables"]:
            raise ValueError("encoder state requires tables")
        for row in state["tables"]:
            if not isinstance(row, dict) or set(row) != {
                    "database", "table", "rows", "sample_indices", "valid_bits", "columns"}:
                raise ValueError("invalid table state")
            database, table = _text(row["database"], "database"), _text(row["table"], "table")
            key = database, table
            if key in valid:
                raise ValueError("duplicate database-qualified table")
            count = row["rows"]
            if type(count) is not int or count < 0:
                raise ValueError("row count must be a nonnegative integer")
            size = min(count, bits)
            indices = row["sample_indices"]
            if (not isinstance(indices, list) or len(indices) != size or len(set(indices)) != size
                    or any(type(index) is not int or not 0 <= index < count for index in indices)):
                raise ValueError("sample indices must select distinct physical rows")
            flags = row["valid_bits"]
            if (not isinstance(flags, list) or any(type(flag) is not bool for flag in flags)
                    or flags != [True] * size + [False] * (bits - size)):
                raise ValueError("bitmap validity differs from the physical sample size")
            if not isinstance(row["columns"], list) or not row["columns"]:
                raise ValueError("table state requires numeric columns")
            names = []
            for column in row["columns"]:
                if not isinstance(column, dict) or set(column) != {"name", "range", "sample"}:
                    raise ValueError("invalid column state")
                name = _text(column["name"], "column")
                if name in names:
                    raise ValueError("duplicate column")
                bounds = column["range"]
                if not isinstance(bounds, list) or len(bounds) != 2:
                    raise ValueError("column range must have two endpoints")
                lower, upper = [_number(value, "range endpoint") for value in bounds]
                if lower > upper or not math.isfinite(upper - lower):
                    raise ValueError("column range must be ordered")
                values = column["sample"]
                if not isinstance(values, list) or len(values) != bits:
                    raise ValueError("sample values must match bitmap width")
                copied = []
                for index, value in enumerate(values):
                    if value is None:
                        copied.append(float("nan"))
                    else:
                        value = _number(value, "sample value")
                        if index >= size or not lower <= value <= upper:
                            raise ValueError("sample value differs from valid bits or column range")
                        copied.append(value)
                identity = database, table, name
                samples[identity] = _immutable(copied, np.float64)
                ranges[identity] = lower, upper
                columns.append(identity)
                names.append(name)
            if names != sorted(names):
                raise ValueError("column vocabulary must have canonical order")
            schemas[database][table] = tuple(names)
            valid[key] = _immutable(flags, np.bool_)
            tables.append(key)
            metadata[key] = dict(rows=count, sampled_rows=size, padded_bits=bits - size)
        if tables != sorted(tables):
            raise ValueError("table vocabulary must have canonical order")
        edges = []
        if not isinstance(state["joins"], list):
            raise ValueError("join vocabulary must be a list")
        for row in state["joins"]:
            if not isinstance(row, dict) or set(row) != {"database", "left", "right"}:
                raise ValueError("invalid join state")
            edge = _join(row["database"], row["left"], row["right"])
            database, left, right = edge
            if tuple(row["left"]) != left or tuple(row["right"]) != right:
                raise ValueError("join endpoints must have canonical order")
            if (database, *left) not in samples or (database, *right) not in samples:
                raise ValueError("join endpoint is outside the numeric schema")
            edges.append(edge)
        if edges != sorted(set(edges)):
            raise ValueError("join vocabulary must be unique and canonically ordered")
        self._tables, self._columns, self._joins = tuple(tables), tuple(columns), tuple(edges)
        self._table_positions = {key: index for index, key in enumerate(tables)}
        self._column_positions = {key: index for index, key in enumerate(columns)}
        self._join_positions = {key: index for index, key in enumerate(edges)}
        self._schemas = MappingProxyType({name: MappingProxyType(tables) for name, tables in schemas.items()})
        self._samples, self._valid, self._ranges = samples, valid, ranges
        self._sample_metadata = metadata
        self._state_json = _canonical(state)
        self._bits, self._seed = bits, seed
        self._encoding_id, self._source_sha256 = expected, state["source_sha256"]

    @property
    def bits(self):
        return self._bits

    @property
    def seed(self):
        return self._seed

    @property
    def source_sha256(self):
        return self._source_sha256

    @property
    def encoding_id(self):
        return self._encoding_id

    @property
    def widths(self):
        return len(self._tables) + self.bits, len(self._columns) + len(_OPS) + 1, max(1, len(self._joins))

    @property
    def schemas(self):
        return self._schemas

    @property
    def sample_metadata(self):
        return [dict(database=database, table=table, **self._sample_metadata[database, table])
                for database, table in self._tables]

    def to_state(self):
        return json.loads(self._state_json)

    def encode(self, database, sql, cardinality=None):
        """Encode actual predicate matches, preserving NULL and padding masks."""
        if database not in self._schemas:
            raise ValueError("query database is outside the frozen vocabulary")
        if cardinality is not None and _number(cardinality, "cardinality") < 0:
            raise ValueError("cardinality must be nonnegative")
        query = parse_sql(sql, self._schemas[database])
        filters = defaultdict(list)
        predicates = []
        for predicate in query.filters:
            if predicate.op not in _OPS:
                raise ValueError("predicate operator is outside the frozen vocabulary")
            try:
                literal = float(predicate.value)
            except (TypeError, ValueError) as error:
                raise ValueError("predicates must have numeric literals") from error
            if not math.isfinite(literal):
                raise ValueError("predicate literals must be finite")
            predicates.append((predicate.column.table, predicate.column.name, predicate.op, literal))
        predicates.sort()
        predicate_values = np.zeros((len(predicates), self.widths[1]), dtype=np.float32)
        for index, (table, name, op, literal) in enumerate(predicates):
            column = database, table, name
            lower, upper = self._ranges[column]
            predicate_values[index, self._column_positions[column]] = 1
            predicate_values[index, len(self._columns) + _OPS.index(op)] = 1
            normalized = (literal - lower) / max(1., upper - lower)
            if not math.isfinite(normalized) or abs(normalized) > _FLOAT32_MAX:
                raise ValueError("normalized predicate literal exceeds the numeric input range")
            predicate_values[index, -1] = normalized
            filters[table].append((column, op, literal))
        tables = sorted(query.tables)
        sample_values = np.zeros((len(tables), self.widths[0]), dtype=np.float32)
        for index, table in enumerate(tables):
            sample_values[index, self._table_positions[database, table]] = 1
            bitmap = self._valid[database, table].copy()
            for column, op, literal in filters[table]:
                values = self._samples[column]
                bitmap &= ~np.isnan(values) & _COMPARE[op](values, literal)
            sample_values[index, len(self._tables):] = bitmap
        joins = sorted(_join(database, (edge.left.table, edge.left.name),
                             (edge.right.table, edge.right.name)) for edge in query.joins)
        join_values = np.zeros((len(joins), self.widths[2]), dtype=np.float32)
        for index, edge in enumerate(joins):
            if edge not in self._join_positions:
                raise ValueError("query join is outside the frozen vocabulary")
            join_values[index, self._join_positions[edge]] = 1
        if not np.isfinite(predicate_values).all():
            raise ValueError("normalized predicate literal exceeds the numeric input range")
        return MSCNExample(sample_values, predicate_values, join_values, cardinality)
