"""Interpret bounded numerical expressions over explicitly supplied local arrays."""
from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
import math
import multiprocessing
import operator
import queue
import re
import threading
import time
from typing import Literal, get_args
import warnings

import numpy as np


MAX_OUTPUT = 3000
MAX_SCRIPT = 8192
TIMEOUT_SECONDS = 30
_MAX_NODES = 768
_MAX_ELEMENTS = 2_000_000
_MAX_DIMENSIONS = 6
_MAX_JOIN_ARRAYS = 16
_MAX_HANDLES = 32
_MAX_PUBLISHED = 16
_MAX_INPUT_BYTES = 64 * 1024**2
_MAX_LOCAL_BYTES = 96 * 1024**2
_MAX_PUBLISH_BYTES = 32 * 1024**2
_MAX_MATRIX_WORK = 2_000_000_000
_MAX_DECOMPOSITION_WORK = 2_400_000_000
_MAX_LOOP_ITERATIONS = 32
_MAX_LOOP_STEPS = 128
_MAX_LOOP_DEPTH = 2
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_RESERVED = {"STORE", "np", "torch", "print", "publish", "range"}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_REDUCTIONS = {"mean", "median", "std", "sum", "min", "max", "any", "all"}
_ARRAY_METHODS = _REDUCTIONS | {"astype", "reshape"}
_ARRAY_JOINS = {"concatenate", "stack"}
_SCALAR_CALLS = {"bool", "float", "int", "len", "max", "min", "round"}
_BUILTIN_DTYPES = {"bool": "bool", "float": "float64", "int": "int64"}
_ELEMENTWISE = {"abs", "sqrt", "square", "exp", "log", "log1p", "isfinite", "sign", "logical_not"}
_DTYPES = {"float32": np.float32, "float64": np.float64, "int64": np.int64, "bool": np.bool_, "bool_": np.bool_}
_CONSTRUCTORS = {"array", "asarray", "as_tensor", "tensor", "eye"}
_MATRIX_PRODUCTS = {"matmul", "mm", "dot"}
_DECOMPOSITIONS = {"linalg.solve", "linalg.svd", "linalg.svdvals"}
_OPERATIONS = _REDUCTIONS | _ELEMENTWISE | _CONSTRUCTORS | _MATRIX_PRODUCTS | _DECOMPOSITIONS | {
    "where", "reshape", "ravel", "transpose", "maximum", "minimum", "clip", "linalg.norm",
}
_NP_OPERATIONS = {
    "arange", "argsort", "argmax", "argmin", "corrcoef", "diag", "nonzero", "ones", "percentile", "shape",
    "trace", "unique", "zeros", "soft_project", "dual_kv_solve",
} | _ARRAY_JOINS
_SYNTAX = {
    ast.Module, ast.Assign, ast.Expr, ast.For, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.List, ast.Tuple, ast.UnaryOp, ast.UAdd, ast.USub, ast.Not, ast.Invert,
    ast.BinOp, ast.MatMult, ast.Compare, ast.Attribute, ast.Subscript, ast.Slice, ast.Call, ast.keyword,
} | _BINOPS.keys() | _COMPARE.keys()


_RejectionCode = Literal[
    "unsupported_operation", "unsupported_syntax", "node_limit", "print_disclosure", "unbound_name",
    "execution_rejected",
]


class AnalysisRejected(ValueError):
    """A rejected script with a diagnostic safe to return to its caller."""

    def __init__(self, code: _RejectionCode = "execution_rejected"):
        super().__init__("analysis script rejected")
        self.code: _RejectionCode = (
            code if type(code) is str and code in get_args(_RejectionCode) else "execution_rejected"
        )


def _require(condition, code: _RejectionCode = "execution_rejected"):
    if not condition:
        raise AnalysisRejected(code)


def _alias(name):
    return (isinstance(name, str) and _IDENTIFIER.fullmatch(name) is not None
            and not name.startswith("__") and name not in _RESERVED)


def _bare_handle_reads(tree: ast.Module, aliases: Iterable[str]) -> set[str]:
    """Return declared aliases read as bare names before a local assignment shadows them."""
    visible = {name for name in aliases if _alias(name)}
    reads = set()
    for statement in tree.body:
        if not (isinstance(statement, ast.Expr) or isinstance(statement, ast.Assign) and len(statement.targets) == 1):
            continue
        nodes = list(ast.walk(statement.value))
        call_targets = {node.func for node in nodes if isinstance(node, ast.Call)}
        reads.update(node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                     and node.id in visible and node not in call_targets)
        if isinstance(statement, ast.Assign):
            visible.difference_update(node.id for node in ast.walk(statement.targets[0])
                                      if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    return reads


def _shape(shape):
    _require(len(shape) <= _MAX_DIMENSIONS and all(0 <= dim <= _MAX_ELEMENTS for dim in shape)
             and math.prod(shape) <= _MAX_ELEMENTS)


def _numeric(value):
    _require(type(value) in (bool, int, float, np.ndarray) or isinstance(value, np.generic))
    result = np.asarray(value)
    _require(result.dtype.kind in "biuf" and result.dtype.itemsize <= 8)
    _shape(result.shape)
    return result


def _scalar_integer(value):
    if isinstance(value, np.integer) or (
        isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "iu"
    ):
        return int(value)
    return value


def _check_index_bounds(index, size):
    if index.size:
        _require(-size <= index.min().item() <= index.max().item() < size)


def _checked_advanced_index(shape, parts):
    selectors = tuple(part for part in parts if isinstance(part, np.ndarray))
    if len(selectors) > 1:
        _require(len(selectors) == len(parts) <= len(shape) and all(
            part.dtype.kind in "iu" and part.ndim == 1 and part.shape == selectors[0].shape for part in selectors
        ))
        _shape((*selectors[0].shape, *shape[len(parts):]))
        for part, size in zip(selectors, shape):
            _check_index_bounds(part, size)
        return parts

    selector, = selectors
    _require(selector.ndim > 0)
    axis = 0
    selector_axis = 0
    dimensions = []
    for part in parts:
        _require(axis < len(shape))
        size = shape[axis]
        if part is selector:
            selector_axis = axis
            if part.dtype.kind == "b":
                _require(part.shape == shape[axis:axis + part.ndim])
                dimensions.append(int(np.count_nonzero(part)))
                axis += part.ndim
                continue
            _require(part.dtype.kind in "iuf")
            dimensions.extend(part.shape)
        elif isinstance(part, slice):
            dimensions.append(len(range(*part.indices(size))))
        else:
            _require(type(part) is int and -size <= part < size)
        axis += 1
    # NumPy may move the advanced dimensions. Their lengths bound the result in either order.
    _shape((*dimensions, *shape[axis:]))
    if selector.dtype.kind == "b":
        return parts
    _check_index_bounds(selector, shape[selector_axis])
    if selector.dtype.kind != "f":
        return parts
    # Axis bounds make the float-to-int64 cast finite and representable. Reject fractional values.
    integral = selector.astype(np.int64)
    _require(np.equal(selector, integral).all())
    return tuple(integral if part is selector else part for part in parts)


def _copy_array(value):
    array = _numeric(value)
    _require(np.isfinite(array).all())
    copy = np.array(array, copy=True, order="C")
    copy.flags.writeable = False
    return copy


def _named_call(node):
    """Resolve syntax to a spelling, never to a Python attribute or object."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _named_call(node.value) + "." + node.attr
    raise AnalysisRejected("unsupported_operation")


def _array_method(node):
    if (isinstance(node, ast.Attribute) and node.attr in _ARRAY_METHODS
            and not (isinstance(node.value, ast.Name) and node.value.id in {"np", "torch"})):
        return node.attr
    return None


@dataclass(frozen=True)
class _Value:
    data: object
    summary: bool = False


def _size(value, backings):
    if isinstance(value.data, np.ndarray):
        array = value.data
        while isinstance(array.base, np.ndarray):
            array = array.base
        if id(array) in backings:
            return 0
        backings.add(id(array))
        return array.nbytes
    if isinstance(value.data, tuple):
        return sum(_size(part, backings) for part in value.data if isinstance(part, _Value))
    return 0


class _Interpreter:
    def __init__(self, handles, handle_aliases):
        self.handles = handles
        self.handle_aliases = handle_aliases
        self.variables = {}
        self.published = {}
        self.output = b""
        self.torch = None
        self._loop_steps = 0

    def run(self, code):
        try:
            program = ast.parse(code, mode="exec")
        except SyntaxError:
            raise AnalysisRejected("unsupported_syntax") from None
        nodes = list(ast.walk(program))
        _require(len(nodes) <= _MAX_NODES, "node_limit")
        for_iters = {node.iter for node in nodes if isinstance(node, ast.For)}
        for node in nodes:
            _require(type(node) in _SYNTAX, "unsupported_syntax")
            if isinstance(node, ast.For):
                _require(isinstance(node.target, ast.Name) and _alias(node.target.id) and not node.orelse,
                         "unsupported_syntax")
            if isinstance(node, ast.Call) and _array_method(node.func) is None:
                name = _named_call(node.func)
                if name == "range":
                    _require(node in for_iters, "unsupported_operation")
                    continue
                namespace, _, operation = name.partition(".")
                _require(name in {"print", "publish"} or name in _SCALAR_CALLS
                         or namespace in {"np", "torch"} and operation in _OPERATIONS
                         or namespace == "np" and operation in _NP_OPERATIONS, "unsupported_operation")
        self._exec_statements(program.body, loop_depth=0)
        return self.output.decode("utf-8", errors="ignore"), self.published

    def _exec_statements(self, statements, *, loop_depth: int):
        for statement in statements:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                self._bind(statement.targets[0], self._eval(statement.value))
                backings = set()
                _require(sum(_size(value, backings) for value in self.variables.values()) <= _MAX_LOCAL_BYTES)
            elif isinstance(statement, ast.Expr):
                self._eval(statement.value)
            elif isinstance(statement, ast.For):
                _require(loop_depth < _MAX_LOOP_DEPTH and not statement.orelse, "unsupported_syntax")
                items = self._eval_loop_iter(statement.iter)
                _require(len(items) <= _MAX_LOOP_ITERATIONS)
                for item in items:
                    self._loop_steps += 1
                    _require(self._loop_steps <= _MAX_LOOP_STEPS)
                    self._bind(statement.target, _Value(item, True))
                    self._exec_statements(statement.body, loop_depth=loop_depth + 1)
            else:
                raise AnalysisRejected("unsupported_syntax")

    def _eval_loop_iter(self, node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            _require(1 <= len(node.args) <= 3 and not node.keywords)
            bounds = []
            for arg in node.args:
                val = self._eval(arg)
                _require(val.summary)
                num = _scalar_integer(val.data)
                _require(type(num) is int and abs(num) <= 1024)
                bounds.append(num)
            seq = range(*bounds)
            _require(len(seq) <= _MAX_LOOP_ITERATIONS)
            return list(seq)
        val = self._eval(node)
        _require(val.summary and isinstance(val.data, tuple) and len(val.data) <= _MAX_LOOP_ITERATIONS)
        return list(val.data)

    def _bind(self, target, value):
        if isinstance(target, ast.Name) and _alias(target.id):
            self.variables[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value.data, tuple):
            _require(len(target.elts) == len(value.data))
            for name, part in zip(target.elts, value.data, strict=True):
                self._bind(name, part if isinstance(part, _Value) else _Value(part, value.summary))
        else:
            raise AnalysisRejected("unsupported_syntax")

    def _eval(self, node):
        if isinstance(node, ast.Constant):
            data = node.value
            _require(data is None or type(data) is bool or type(data) in (int, float) and abs(data) <= 1e20
                     or type(data) is str and len(data) <= 128)
            return _Value(data, True)
        if isinstance(node, ast.Name):
            if node.id in self.variables:
                return self.variables[node.id]
            if node.id in self.handles:
                return _Value(self.handles[node.id])
            _require(node.id in _BUILTIN_DTYPES, "unbound_name")
            return _Value(_BUILTIN_DTYPES[node.id], True)
        if isinstance(node, (ast.Tuple, ast.List)):
            values = []
            for part in node.elts:
                value = self._eval(part)
                _require(not isinstance(value.data, np.ndarray) and value.summary)
                values.append(value.data)
            return _Value(tuple(values), True)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub, ast.Not, ast.Invert):
            original = self._eval(node.operand)
            data = _numeric(original.data)
            if type(node.op) in (ast.Not, ast.Invert):
                _require(data.dtype.kind == "b")
                result = np.logical_not(data)
            else:
                _require(data.dtype.kind != "b")
                result = -data if isinstance(node.op, ast.USub) else +data
            return _Value(result.item() if result.ndim == 0 else result, original.summary)
        if isinstance(node, ast.BinOp):
            return self._binary(type(node.op), self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self._binary(type(node.ops[0]), self._eval(node.left), self._eval(node.comparators[0]))
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in {"np", "torch"} and node.attr in _DTYPES:
                return _Value(node.attr, True)
            _require(node.attr in {"shape", "T", "ndim", "size"}, "unsupported_syntax")
            value = self._eval(node.value)
            array = _numeric(value.data)
            if node.attr == "T":
                return _Value(array.T, value.summary)
            return _Value(getattr(array, node.attr), True)
        if isinstance(node, ast.Subscript):
            return self._subscript(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise AnalysisRejected("unsupported_syntax")

    @staticmethod
    def _binary(operation, left, right):
        a, b = _numeric(left.data), _numeric(right.data)
        if operation is ast.MatMult:
            _Interpreter._matrix_product(a, b)
            result = a @ b
        else:
            function = _BINOPS.get(operation) or _COMPARE.get(operation)
            _require(function is not None)
            _shape(np.broadcast_shapes(a.shape, b.shape))
            result = function(a, b)
        _numeric(result)
        return _Value(result, left.summary and right.summary)

    @staticmethod
    def _matrix_product(a, b):
        _require(1 <= a.ndim <= 2 and 1 <= b.ndim <= 2 and a.shape[-1] == b.shape[0])
        rows = a.shape[0] if a.ndim == 2 else 1
        columns = b.shape[1] if b.ndim == 2 else 1
        _shape((rows, columns))
        _require(rows * columns * a.shape[-1] <= _MAX_MATRIX_WORK)

    def _index(self, node):
        if isinstance(node, ast.Tuple):
            values = tuple(self._index(part) for part in node.elts)
            parts = tuple(value.data for value in values)
            _require(all(not isinstance(part, tuple) for part in parts))
            return _Value(parts, all(value.summary for value in values))
        if isinstance(node, ast.Slice):
            values = tuple(self._index(part) if part is not None else _Value(None, True)
                           for part in (node.lower, node.upper, node.step))
            parts = tuple(value.data for value in values)
            _require(all(part is None or type(part) is int for part in parts))
            return _Value(slice(*parts), all(value.summary for value in values))
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            return _Value(Ellipsis, True)
        value = self._eval(node)
        if isinstance(value.data, tuple):
            _require(value.data and all(isinstance(part, _Value) and isinstance(part.data, np.ndarray)
                                        for part in value.data))
            return _Value(tuple(part.data for part in value.data))
        data = _scalar_integer(value.data)
        _require(type(data) is int or data is None or isinstance(data, np.ndarray) and data.dtype.kind in "biuf")
        return _Value(data, value.summary)

    def _subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "STORE":
            alias = self._eval(node.slice).data
            _require(isinstance(alias, str))
            if alias not in self.handles and isinstance(node.slice, (ast.Constant, ast.Name)):
                alias = self.handle_aliases.get(alias)
            _require(alias in self.handles)
            return _Value(self.handles[alias])
        original = self._eval(node.value)
        selector = self._index(node.slice)
        index = selector.data
        if isinstance(original.data, tuple):
            _require(isinstance(index, (int, slice)))
            result = original.data[index]
            if isinstance(result, _Value):
                return _Value(result.data, result.summary and selector.summary)
            if isinstance(result, tuple) and not selector.summary:
                result = tuple(_Value(part.data) if isinstance(part, _Value) else part for part in result)
            return _Value(result, original.summary and selector.summary)
        array = _numeric(original.data)
        parts = index if isinstance(index, tuple) else (index,)
        advanced = any(isinstance(part, np.ndarray) for part in parts)
        if advanced:
            index = _checked_advanced_index(array.shape, parts)
        value = _numeric(array[index])
        return _Value(value if value.ndim else value.item(),
                      original.summary and selector.summary and not advanced)

    def _call(self, node):
        method = _array_method(node.func)
        name = _named_call(node.func) if method is None else ""
        namespace, _, operation = name.partition(".")
        if namespace == "np" and operation in _ARRAY_JOINS:
            return self._call_array_join(operation, node)
        receiver = self._eval(node.func.value) if method is not None else None
        values = [self._eval(arg) for arg in node.args]
        _require(all(kw.arg is not None for kw in node.keywords), "unsupported_syntax")
        kwargs = {kw.arg: self._eval(kw.value) for kw in node.keywords}
        _require(len(kwargs) == len(node.keywords))
        if method is not None:
            return self._call_array_method(method, receiver, values, kwargs)
        if name in _SCALAR_CALLS:
            return self._call_scalar(name, values, kwargs)
        if name == "print":
            _require(not kwargs)
            self._print(values)
            return _Value(None, True)
        if name == "publish":
            _require(not kwargs and len(values) == 2)
            self._publish(values[0].data, values[1].data)
            return _Value(None, True)
        _require(namespace in {"np", "torch"} and values)
        summary = all(value.summary for value in (*values, *kwargs.values()))
        return self._operation(namespace, operation, values, {key: value.data for key, value in kwargs.items()}, summary)

    def _call_array_join(self, operation, node):
        _require(len(node.args) in (1, 2) and isinstance(node.args[0], (ast.Tuple, ast.List)))
        _require(len(node.keywords) <= 2 - len(node.args) and all(kw.arg == "axis" for kw in node.keywords))
        sequence = node.args[0].elts
        _require(1 <= len(sequence) <= _MAX_JOIN_ARRAYS)
        values = [self._eval(item) for item in sequence]
        _require(all(type(value.data) is np.ndarray for value in values))
        arrays = [_numeric(value.data) for value in values]
        axis_value = _Value(0, True)
        if len(node.args) == 2:
            axis_value = self._eval(node.args[1])
        elif node.keywords:
            axis_value = self._eval(node.keywords[0].value)
        axis = _scalar_integer(axis_value.data)
        shape = arrays[0].shape
        rank = len(shape) + (operation == "stack")
        _require(type(axis) is int and -rank <= axis < rank)
        axis %= rank
        if operation == "stack":
            _require(all(array.shape == shape for array in arrays))
            _shape((*shape[:axis], len(arrays), *shape[axis:]))
            result = np.stack(arrays, axis=axis)
        else:
            other_dimensions = shape[:axis] + shape[axis + 1:]
            _require(all(array.ndim == rank and array.shape[:axis] + array.shape[axis + 1:] == other_dimensions
                         for array in arrays))
            _shape((*shape[:axis], sum(array.shape[axis] for array in arrays), *shape[axis + 1:]))
            result = np.concatenate(arrays, axis=axis)
        return _Value(_numeric(result), axis_value.summary and all(value.summary for value in values))

    def _call_array_method(self, method, receiver, values, kwargs):
        _require(type(receiver.data) is np.ndarray)
        summary = receiver.summary and all(value.summary for value in (*values, *kwargs.values()))
        if method == "astype":
            _require(len(values) == 1 and not kwargs or not values and set(kwargs) == {"dtype"})
            dtype = (values[0] if values else kwargs["dtype"]).data
            _require(type(dtype) is str and dtype in _DTYPES)
            if dtype == "int64" and receiver.data.dtype.kind == "u":
                _require(not (receiver.data > np.iinfo(np.int64).max).any())
            return self._operation("np", "asarray", [receiver], {"dtype": dtype}, summary)
        if method == "reshape":
            _require(values and not kwargs)
            if len(values) != 1 or not isinstance(values[0].data, tuple):
                values = [_Value(tuple(value.data for value in values))]
            return self._operation("np", method, [receiver, *values], {}, summary)
        named = {key: value.data for key, value in kwargs.items()}
        if values:
            _require(len(values) == 1 and "axis" not in named)
            named["axis"] = values[0].data
        return self._operation("np", method, [receiver], named, summary)

    @staticmethod
    def _call_scalar(name, values, kwargs):
        _require(not kwargs)
        if name in {"max", "min"}:
            _require(2 <= len(values) <= 16)
            args = [_numeric(value.data) for value in values]
            _require(all(arg.ndim == 0 and np.isfinite(arg) for arg in args))
            reducer = max if name == "max" else min
            return _Value(reducer(arg.item() for arg in args), all(value.summary for value in values))
        _require(len(values) == 1 or name == "round" and len(values) == 2)
        value = values[0]
        if name == "len":
            _require(type(value.data) is np.ndarray and value.data.ndim > 0)
            return _Value(value.data.shape[0], True)
        array = _numeric(value.data)
        _require(array.ndim == 0 and np.isfinite(array))
        if name == "bool":
            return _Value(bool(array.item()), value.summary)
        if name == "round" and len(values) == 2:
            digits = _scalar_integer(values[1].data)
            _require(type(digits) is int and -16 <= digits <= 16)
            result = round(array.item(), digits)
            _require(np.isfinite(_numeric(result)))
            return _Value(result, value.summary and values[1].summary)
        if name == "float":
            return _Value(float(array.item()), value.summary)
        integer = round(array.item()) if name == "round" else int(array.item())
        _require(-(2**63) <= integer < 2**63)
        return _Value(integer, value.summary)

    def _operation(self, namespace, operation, values, kwargs, summary):
        if operation == "arange":
            _require(len(values) in (1, 2) and not kwargs)
            if len(values) == 1:
                start, stop = 0, _scalar_integer(values[0].data)
            else:
                start, stop = _scalar_integer(values[0].data), _scalar_integer(values[1].data)
            _require(type(start) is int and type(stop) is int and stop >= start)
            _shape((stop - start,))
            return _Value(np.arange(start, stop, dtype=np.int64), summary)
        if operation in _CONSTRUCTORS or operation in {"zeros", "ones"}:
            _require(len(values) == 1 and set(kwargs) <= {"dtype"})
            dtype = kwargs.get("dtype")
            _require(dtype is None or type(dtype) is str and dtype in _DTYPES)
            if operation in {"zeros", "ones"}:
                dimensions = _scalar_integer(values[0].data)
                if type(dimensions) is int:
                    dimensions = (dimensions,)
                elif isinstance(dimensions, tuple):
                    dimensions = tuple(_scalar_integer(dim) for dim in dimensions)
                _require(isinstance(dimensions, tuple) and all(type(dim) is int for dim in dimensions))
                _shape(dimensions)
                constructor = np.zeros if operation == "zeros" else np.ones
                return _Value(constructor(dimensions, dtype=_DTYPES.get(dtype)), summary)
            if operation == "eye":
                n = _scalar_integer(values[0].data)
                _require(type(n) is int)
                _shape((n, n))
                return _Value(np.eye(n, dtype=_DTYPES.get(dtype)), summary)
            array = np.asarray(values[0].data, dtype=_DTYPES.get(dtype))
            return _Value(_numeric(array), summary)
        if operation == "nonzero" or operation == "where" and len(values) == 1 and namespace == "np":
            _require(len(values) == 1 and not kwargs)
            array = _numeric(values[0].data)
            _require(array.ndim > 0)
            # Each axis contributes at most one bounded integer vector. Keep the indices local.
            return _Value(tuple(_Value(_numeric(part)) for part in np.nonzero(array)))
        if operation == "where":
            _require(len(values) == 3 and not kwargs)
            condition, a, b = (_numeric(value.data) for value in values)
            _require(condition.dtype.kind == "b")
            _shape(np.broadcast_shapes(condition.shape, a.shape, b.shape))
            return _Value(np.where(condition, a, b), summary)
        if operation == "reshape":
            _require(len(values) == 2 and not kwargs)
            array = _numeric(values[0].data)
            dimensions = values[1].data
            if isinstance(dimensions, tuple):
                dimensions = tuple(_scalar_integer(dim) for dim in dimensions)
            _require(isinstance(dimensions, tuple) and len(dimensions) <= _MAX_DIMENSIONS
                     and all(type(dim) is int and -1 <= dim <= _MAX_ELEMENTS for dim in dimensions))
            return _Value(_numeric(array.reshape(dimensions)), summary)
        if operation == "shape":
            _require(len(values) == 1 and not kwargs)
            return _Value(_numeric(values[0].data).shape, True)
        if operation in {"argmax", "argmin"}:
            _require(len(values) in (1, 2) and set(kwargs) <= {"axis", "keepdims"}
                     and (len(values) == 1 or "axis" not in kwargs))
            axis = _scalar_integer(values[1].data if len(values) == 2 else kwargs.get("axis"))
            keep = kwargs.get("keepdims", False)
            _require((axis is None or type(axis) is int) and type(keep) is bool)
            reducer = np.argmax if operation == "argmax" else np.argmin
            return _Value(_numeric(reducer(_numeric(values[0].data), axis=axis, keepdims=keep)))
        if operation == "diag":
            _require(len(values) in (1, 2) and set(kwargs) <= {"k"} and (len(values) == 1 or "k" not in kwargs))
            array = _numeric(values[0].data)
            offset = _scalar_integer(values[1].data if len(values) == 2 else kwargs.get("k", 0))
            _require(array.ndim in (1, 2) and type(offset) is int and abs(offset) <= _MAX_ELEMENTS)
            if array.ndim == 1:
                side = array.size + abs(offset)
                _shape((side, side))
            return _Value(_numeric(np.diag(array, k=offset)), summary)
        if operation == "trace":
            _require(len(values) == 1 and not kwargs)
            array = _numeric(values[0].data)
            _require(array.ndim == 2)
            return _Value(_numeric(np.trace(array)), summary or min(array.shape) >= 2)
        if operation == "unique":
            _require(len(values) == 1 and set(kwargs) <= {"return_counts"})
            counts = kwargs.get("return_counts", False)
            _require(type(counts) is bool)
            result = np.unique(_numeric(values[0].data), return_counts=counts)
            if counts:
                return _Value(tuple(_Value(_numeric(part), summary) for part in result))
            return _Value(_numeric(result), summary)
        args = [_numeric(value.data) for value in values]
        if operation == "argsort":
            axis = kwargs.get("axis", -1)
            _require(len(args) == 1 and set(kwargs) <= {"axis"} and type(axis) is int)
            return _Value(np.argsort(args[0], axis=axis, kind="stable"))
        if operation == "percentile":
            q = values[1].data if len(values) == 2 else None
            _require(not kwargs and type(q) in (int, float) and 0 <= q <= 100)
            return _Value(_numeric(np.percentile(args[0], q)), summary or args[0].size >= 2)
        if operation in _REDUCTIONS:
            names = ("axis", "keepdims") if namespace == "np" else ("dim", "keepdim")
            _require(len(args) in (1, 2) and set(kwargs) <= set(names)
                     and (len(args) == 1 or names[0] not in kwargs))
            if len(args) == 2:
                axis = _scalar_integer(values[1].data)
            else:
                axis = kwargs.get(names[0], None)
            keep = kwargs.get(names[1], False)
            _require(axis is None or type(axis) is int or isinstance(axis, tuple)
                     and all(type(item) is int for item in axis))
            _require(type(keep) is bool)
            reducer = getattr(np, operation)
            result = _numeric(reducer(args[0], axis=axis, keepdims=keep))
            return _Value(result, summary or args[0].size >= 2 * result.size > 0)
        if operation in _ELEMENTWISE:
            _require(len(args) == 1 and not kwargs)
            return _Value(_numeric(getattr(np, operation)(args[0])), summary)
        if operation in {"ravel", "transpose"}:
            _require(len(args) == 1 and not kwargs)
            return _Value(args[0].ravel() if operation == "ravel" else args[0].T, summary)
        if operation in {"maximum", "minimum", "clip"}:
            _require(len(args) == (3 if operation == "clip" else 2) and not kwargs)
            _shape(np.broadcast_shapes(*(value.shape for value in args)))
            return _Value(_numeric(getattr(np, operation)(*args)), summary)
        if operation == "linalg.norm":
            _require(len(args) == 1 and not kwargs)
            array = args[0]
            return _Value(_numeric(np.linalg.norm(array.ravel())), summary or array.size >= 2)
        if operation in _MATRIX_PRODUCTS:
            _require(len(args) == 2 and not kwargs)
            self._matrix_product(*args)
            return _Value(_numeric(self._linear_operation(namespace, "matmul", args)), summary)
        if operation == "soft_project":
            _require(len(args) == 3 and not kwargs)
            covariance, rhs, lam = args
            _require(covariance.ndim == 2 and covariance.shape[0] == covariance.shape[1]
                     and 0 < covariance.shape[0] <= 1024 and lam.ndim == 0 and float(lam) > 0
                     and 1 <= rhs.ndim <= 2 and rhs.shape[0] == covariance.shape[0])
            system = covariance + float(lam) * np.eye(covariance.shape[0])
            projected = self._decomposition("np", "linalg.solve", [system, rhs], {})
            return _Value(_numeric(float(lam) * projected.data))
        if operation == "dual_kv_solve":
            _require(len(args) == 5 and not kwargs)
            covariance, keys, values, lam, ridge_rel = args
            _require(
                covariance.ndim == 2 and covariance.shape[0] == covariance.shape[1]
                and 0 < covariance.shape[0] <= 1024
                and keys.ndim == 2 and keys.shape[0] == covariance.shape[0] and keys.shape[1] > 0
                and values.ndim == 2 and values.shape[1] == keys.shape[1] and 0 < values.shape[0] <= 1024
                and lam.ndim == 0 and float(lam) > 0
                and ridge_rel.ndim == 0 and float(ridge_rel) > 0
            )
            d_in, n_samples = keys.shape
            lam_f = float(lam)
            ridge_f = float(ridge_rel)
            eye_d = np.eye(d_in, dtype=np.float64)
            system = covariance.astype(np.float64, copy=False) + lam_f * eye_d
            keys_f = keys.astype(np.float64, copy=False)
            values_f = values.astype(np.float64, copy=False)
            pk = lam_f * self._decomposition("np", "linalg.solve", [system, keys_f], {}).data
            tr_g = float(np.sum(pk * pk))
            mu = max(1e-8, ridge_f * (tr_g if tr_g > 0.0 else 1.0))
            if n_samples < d_in:
                gram = pk.T @ pk + mu * np.eye(n_samples, dtype=np.float64)
                dual = self._decomposition("np", "linalg.solve", [gram, values_f.T], {}).data
                right = (lam_f * self._decomposition("np", "linalg.solve", [system, pk @ dual], {}).data).T
            else:
                p_mat = lam_f * self._decomposition("np", "linalg.solve", [system, eye_d], {}).data
                p_mat = 0.5 * (p_mat + p_mat.T)
                gram = pk @ pk.T + mu * eye_d
                solved = self._decomposition("np", "linalg.solve", [gram, p_mat], {}).data
                right = (values_f @ pk.T) @ solved
            return _Value(_numeric(right))
        if operation in _DECOMPOSITIONS:
            return self._decomposition(namespace, operation, args, kwargs)
        if operation == "corrcoef":
            _require(len(args) == 2 and not kwargs
                     and args[0].ndim == args[1].ndim == 1 and len(args[0]) == len(args[1]) >= 2)
            return _Value(_numeric(np.corrcoef(*args)), True)
        raise AnalysisRejected("unsupported_operation")

    def _linear_operation(self, namespace, operation, args, **kwargs):
        if namespace == "torch":
            if self.torch is None:
                import torch

                torch.set_num_threads(1)
                self.torch = torch
            torch = self.torch
            operations = {"matmul": torch.matmul, "solve": torch.linalg.solve, "svd": torch.linalg.svd,
                          "svdvals": torch.linalg.svdvals}
            tensors = [torch.from_numpy(np.array(array, dtype=np.float64, copy=True, order="C")) for array in args]
            with torch.inference_mode():
                result = operations[operation](*tensors, **kwargs)
            return tuple(part.numpy() for part in result) if isinstance(result, tuple) else result.numpy()
        if operation == "svdvals":
            return np.linalg.svd(args[0], compute_uv=False)
        operations = {"matmul": np.matmul, "solve": np.linalg.solve, "svd": np.linalg.svd}
        return operations[operation](*args, **kwargs)

    def _decomposition(self, namespace, operation, args, kwargs):
        matrix = args[0]
        _require(matrix.ndim == 2 and 0 < min(matrix.shape) <= 1024
                 and max(matrix.shape) * min(matrix.shape) ** 2 <= _MAX_DECOMPOSITION_WORK)
        if operation == "linalg.solve":
            _require(len(args) == 2 and not kwargs and matrix.shape[0] == matrix.shape[1]
                     and 1 <= args[1].ndim <= 2 and args[1].shape[0] == matrix.shape[0])
            return _Value(_numeric(self._linear_operation(namespace, "solve", args)))
        _require(len(args) == 1 and set(kwargs) <= {"full_matrices", "compute_uv"})
        _require(kwargs.get("full_matrices", False) is False and type(kwargs.get("compute_uv", True)) is bool)
        if operation == "linalg.svdvals" or kwargs.get("compute_uv") is False:
            return _Value(_numeric(self._linear_operation(namespace, "svdvals", args)), True)
        u, singular_values, vh = self._linear_operation(namespace, "svd", args, full_matrices=False)
        return _Value((_Value(_numeric(u)), _Value(_numeric(singular_values), True), _Value(_numeric(vh))))

    def _print(self, values):
        parts = []
        for value in values:
            _require(value.summary, "print_disclosure")
            data = value.data
            if isinstance(data, (np.ndarray, np.generic)):
                array = _numeric(data)
                _require(array.size <= 16 and np.isfinite(array).all(), "print_disclosure")
                data = array.tolist()
            elif isinstance(data, tuple):
                _require(len(data) <= 16 and all(type(part) in (int, float, bool) for part in data), "print_disclosure")
            else:
                _require(type(data) in (str, int, float, bool, type(None)), "print_disclosure")
            parts.append(str(data))
        self.output = (self.output + (" ".join(parts) + "\n").encode("utf-8"))[:MAX_OUTPUT]

    def _publish(self, name, value):
        _require(_alias(name) and name not in self.handles and name not in self.published
                 and len(self.published) < _MAX_PUBLISHED)
        array = _copy_array(value)
        _require(sum(item.nbytes for item in self.published.values()) + array.nbytes <= _MAX_PUBLISH_BYTES)
        self.published[name] = array


def _worker(send, code, handles, handle_aliases):
    try:
        with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
            warnings.simplefilter("error", RuntimeWarning)
            result = _Interpreter(handles, handle_aliases).run(code)
    except AnalysisRejected as exc:
        result = exc.code
    except Exception:
        # Native exceptions may contain user code or input data.
        result = None
    try:
        send.send(result)
    except OSError:
        pass
    finally:
        send.close()


def _receive(connection, output):
    try:
        output.put(connection.recv())
    except (EOFError, OSError):
        output.put(None)


def run_script(
    code: str, handles: dict[str, np.ndarray], *, handle_aliases: dict[str, str] | None = None,
) -> tuple[str, dict[str, np.ndarray]]:
    """Return aggregate output and private arrays from declared handles.

    A bare declared alias is available until a local assignment shadows it.
    Inside STORE, declared aliases take precedence over trusted handle IDs.
    """
    if not isinstance(code, str) or not 0 < len(code) <= MAX_SCRIPT:
        raise ValueError("invalid analysis script length")
    if type(handles) is not dict or len(handles) > _MAX_HANDLES:
        raise ValueError("invalid analysis handles")
    if handle_aliases is None:
        handle_aliases = {}
    if type(handle_aliases) is not dict or len(handle_aliases) > len(handles):
        raise ValueError("invalid analysis handles")
    try:
        handle_aliases = handle_aliases.copy()
        for identifier, alias in handle_aliases.items():
            _require(type(identifier) is str and 0 < len(identifier) <= 128 and type(alias) is str and alias in handles)
        arrays = {}
        copies = {}
        total_bytes = 0
        for name, value in handles.items():
            _require(_alias(name) and type(value) is np.ndarray)
            identity = id(value)
            if identity not in copies:
                array = _numeric(value)
                total_bytes += array.nbytes
                _require(total_bytes <= _MAX_INPUT_BYTES)
                copies[identity] = _copy_array(array)
            arrays[name] = copies[identity]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid analysis handles") from None

    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    worker = context.Process(target=_worker, args=(send, code, arrays, handle_aliases), daemon=True)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    messages = queue.Queue(maxsize=1)
    receiver = threading.Thread(target=_receive, args=(receive, messages), daemon=True)
    try:
        try:
            worker.start()
        except (OSError, RuntimeError, TypeError):
            raise ValueError("analysis script worker unavailable") from None
        send.close()
        receiver.start()
        try:
            result = messages.get(timeout=max(0., deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError("analysis script exceeded 30 seconds") from None
        if isinstance(result, str):
            raise AnalysisRejected(result)
        if result is None:
            raise AnalysisRejected()
        stdout, published = result
        for array in published.values():
            array.flags.writeable = False
        return stdout, published
    finally:
        send.close()
        if worker.pid is not None:
            worker.join(timeout=0.05)
            if worker.is_alive():
                worker.kill()
                worker.join()
        receive.close()
        worker.close()
