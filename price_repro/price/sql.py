"""Parse PRICE's COUNT(*) / SELECT * inner-equijoin workload using only the stdlib."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Column:
    table: str
    name: str


@dataclass(frozen=True)
class Join:
    left: Column
    right: Column


@dataclass(frozen=True)
class Predicate:
    column: Column
    op: str
    value: int | float | str


@dataclass(frozen=True)
class Query:
    tables: tuple[str, ...]
    joins: tuple[Join, ...]
    filters: tuple[Predicate, ...]


class QueryError(ValueError):
    """The SQL is ambiguous, malformed, or outside the supported PRICE workload."""


_LEXER = re.compile(
    r"(?P<skip>\s+|--[^\n]*|/\*.*?\*/)|(?P<string>'(?:''|[^'])*')|"
    r'(?P<quoted>"(?:""|[^"])+")|(?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)|'
    r"(?P<word>[^\W\d]\w*(?:\$\w*)*)|(?P<symbol><=|>=|<>|!=|[=<>().,*;])|(?P<unknown>.)",
    re.DOTALL,
)
_KEYWORDS = set("select from as join inner left right full natural outer lateral cross on using where "
                "and or not like in is null true false between distinct group by having order limit offset "
                "union intersect except for with fetch".split())
_REVERSE = {"=": "=", "<": ">", ">": "<", "<=": ">=", ">=": "<="}


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    pos: int

    @property
    def identifier(self) -> str:
        if self.kind == "quoted":
            return self.value[1:-1].replace('""', '"')
        return self.value.lower()


def _find_name(token: _Token, choices: Collection[str]) -> str | None:
    """Preserve actual CSV header spelling when resolving unquoted SQL identifiers."""
    name = token.identifier
    if name in choices:
        return name
    if token.kind == "word":
        matches = [choice for choice in choices if choice.lower() == name]
        if len(matches) > 1:
            raise QueryError(f"ambiguous identifier {token.value!r} at character {token.pos}")
        if matches:
            return matches[0]
    return None


class _Parser:
    def __init__(self, sql: str, schema: Mapping[str, Collection[str]] | None):
        self.tokens = iter(_Token(m.lastgroup, m[0], m.start()) for m in _LEXER.finditer(sql)
                           if m.lastgroup != "skip")
        self.end = _Token("end", "", len(sql))
        self.current = next(self.tokens, self.end)
        self.schema = schema
        self.aliases: dict[str, str] = {}
        self.joins: list[Join] = []
        self.filters: list[Predicate] = []

    def fail(self, message: str) -> QueryError:
        return QueryError(f"{message} at character {self.current.pos} (found {self.current.value!r})")

    def pop(self) -> _Token:
        result = self.current
        self.current = next(self.tokens, self.end)
        return result

    def accept(self, value: str) -> bool:
        if self.current.kind in {"word", "symbol"} and self.current.value.lower() == value:
            self.pop()
            return True
        return False

    def expect(self, value: str) -> None:
        if not self.accept(value):
            raise self.fail(f"expected {value!r}")

    def is_identifier(self) -> bool:
        return self.current.kind == "quoted" or (
            self.current.kind == "word" and self.current.identifier not in _KEYWORDS
        )

    def identifier(self) -> _Token:
        if not self.is_identifier():
            raise self.fail("expected an identifier")
        return self.pop()

    def table(self) -> None:
        name = self.identifier()
        physical = name.identifier if self.schema is None else _find_name(name, self.schema.keys())
        if physical is None:
            raise QueryError(f"unknown table {name.value!r}")
        if physical in self.aliases.values():
            raise QueryError(f"self-join on {physical!r} is unsupported")
        alias = self.identifier().identifier if self.accept("as") or self.is_identifier() else name.identifier
        if alias in self.aliases:
            raise QueryError(f"duplicate table alias {alias!r}")
        self.aliases[alias] = physical

    def column(self) -> Column:
        first = self.identifier()
        if self.accept("."):
            qualifier, name = first.identifier, self.identifier()
            if qualifier not in self.aliases:
                raise QueryError(f"unknown table alias {qualifier!r}")
            tables = [self.aliases[qualifier]]
        else:
            name = first
            tables = list(self.aliases.values())
        if self.schema is None:
            if len(tables) == 1:
                return Column(tables[0], name.identifier)
            raise QueryError(f"qualify column {name.value!r} or supply a schema")
        matches = [Column(table, resolved) for table in tables
                   if (resolved := _find_name(name, self.schema[table])) is not None]
        if len(matches) != 1:
            issue = "ambiguous" if matches else "unknown"
            raise QueryError(f"{issue} column {name.value!r} at character {name.pos}")
        return matches[0]

    def operand(self) -> Column | int | float | str:
        if self.current.kind == "number":
            number = self.pop()
            if not any(c in number.value.lower() for c in ".e"):
                return int(number.value)
            result = float(number.value)
            if not math.isfinite(result):
                raise QueryError(f"non-finite literal {number.value!r}")
            return result
        if self.current.kind == "string":
            return self.pop().value[1:-1].replace("''", "'")
        return self.column()

    def condition(self) -> None:
        if self.accept("("):
            self.conditions()
            self.expect(")")
            return
        left = self.operand()
        if self.accept("between"):
            lo = self.operand()
            self.expect("and")
            hi = self.operand()
            if not isinstance(left, Column) or isinstance(lo, Column) or isinstance(hi, Column):
                raise self.fail("BETWEEN requires a column and two constants")
            self.filters.extend((Predicate(left, ">=", lo), Predicate(left, "<=", hi)))
            return
        op = self.current.value
        if op not in _REVERSE:
            raise self.fail("expected a comparison (=, >, >=, <, <=)")
        self.pop()
        right = self.operand()
        if isinstance(left, Column) and isinstance(right, Column):
            if op != "=" or left.table == right.table:
                raise self.fail("join predicates require equality between distinct tables")
            self.joins.append(Join(left, right))
        elif isinstance(left, Column):
            self.filters.append(Predicate(left, op, right))
        elif isinstance(right, Column):
            self.filters.append(Predicate(right, _REVERSE[op], left))
        else:
            raise self.fail("a filter requires a column")

    def conditions(self) -> None:
        self.condition()
        while self.accept("and"):
            self.condition()

    def parse(self) -> Query:
        self.expect("select")
        if not self.accept("*"):
            self.expect("count")
            self.expect("(")
            if not self.accept("*"):
                if self.current.kind != "number" or self.current.value != "1":
                    raise self.fail("supported projections are *, COUNT(*), and COUNT(1)")
                self.pop()
            self.expect(")")
        self.expect("from")
        self.table()
        while True:
            if self.accept(","):
                self.table()
                continue
            inner = self.accept("inner")
            if not inner and not self.accept("join"):
                break
            if inner:
                self.expect("join")
            self.table()
            self.expect("on")
            self.conditions()
        if self.accept("where"):
            self.conditions()
        self.accept(";")
        if self.current.kind != "end":
            raise self.fail("unsupported SQL clause or trailing tokens")
        tables = tuple(self.aliases.values())
        connected = {tables[0]}
        while True:
            before = len(connected)
            for join in self.joins:
                if join.left.table in connected or join.right.table in connected:
                    connected.update((join.left.table, join.right.table))
            if len(connected) == before:
                break
        if len(connected) != len(tables):
            raise QueryError("Cartesian products are unsupported; all tables must be connected by equijoins")
        return Query(tables, tuple(self.joins), tuple(self.filters))


def parse_sql(sql: str, schema: Mapping[str, Collection[str]] | None = None) -> Query:
    """Resolve one conjunctive query to physical table/column names.

    Supports comma joins, [INNER] JOIN ... ON, scalar comparisons, literal
    BETWEEN, and SQL-standard quoted identifiers and string escaping. Supplying
    a schema validates names and resolves unqualified columns in multi-table SQL.
    """
    return _Parser(sql, schema).parse()
