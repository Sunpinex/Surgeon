"""Restricted Python expressions for local numerical diagnosis."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import multiprocessing
import operator
import time

import numpy as np


MAX_SCRIPT_LENGTH = 4096
MAX_OUTPUT_LENGTH = 3500
MAX_ARRAY_ELEMENTS = 1_000_000
SCRIPT_TIMEOUT = 30
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}
_REDUCERS = {"mean", "std", "sum", "min", "max"}
_ELEMENTWISE = {"abs", "sqrt", "square"}
_RESERVED = {"STORE", "np", "torch", "print"}


@dataclass(frozen=True)
class _Value:
    data: object
    summary: bool = False


def _plain_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _plain_name(node.value) + "." + node.attr
    raise ValueError("expected a named numerical operation")


def _bounded_shape(shape):
    if math.prod(shape) > MAX_ARRAY_ELEMENTS or len(shape) > 6:
        raise ValueError("analysis tensor is too large")


class _Script:
    def __init__(self, handles):
        self.handles = handles
        self.variables = {}
        self.output = ""
        self.torch = None

    def run(self, code):
        program = ast.parse(code)
        if sum(1 for _ in ast.walk(program)) > 256:
            raise ValueError("analysis script contains too many expressions")
        for statement in program.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                self._bind(statement.targets[0], self._eval(statement.value))
            elif isinstance(statement, ast.Expr):
                self._eval(statement.value)
            else:
                raise ValueError("unsupported analysis statement")
        return self.output

    def _bind(self, target, value):
        if isinstance(target, ast.Name) and target.id not in _RESERVED and not target.id.startswith("__"):
            self.variables[target.id] = value
        elif isinstance(target, ast.Tuple) and isinstance(value.data, tuple) and len(target.elts) == len(value.data):
            for name, part in zip(target.elts, value.data):
                self._bind(name, part if isinstance(part, _Value) else _Value(part, value.summary))
        else:
            raise ValueError("unsupported analysis assignment")

    def _eval(self, expression):
        if isinstance(expression, ast.Constant):
            value = expression.value
            if value is None or type(value) is bool or isinstance(value, str) and len(value) <= 128:
                return _Value(value, True)
            if type(value) in (int, float) and abs(value) <= 1e20:
                return _Value(value, True)
        if isinstance(expression, ast.Name) and expression.id in self.variables:
            return self.variables[expression.id]
        if isinstance(expression, ast.Tuple):
            values = [self._eval(item) for item in expression.elts]
            if len(values) <= 6 and all(type(value.data) is int for value in values):
                return _Value(tuple(value.data for value in values), all(value.summary for value in values))
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
            value = self._eval(expression.operand)
            return _Value(-value.data if isinstance(expression.op, ast.USub) else +value.data, value.summary)
        if isinstance(expression, ast.BinOp) and type(expression.op) in _BINARY:
            left, right = self._eval(expression.left), self._eval(expression.right)
            shapes = tuple(self._number_shape(v.data) for v in (left, right))
            _bounded_shape(np.broadcast_shapes(*shapes))
            data = _BINARY[type(expression.op)](left.data, right.data)
            if type(data) in (int, float) and abs(data) > 1e100:
                raise ValueError("analysis scalar is too large")
            return _Value(data, left.summary and right.summary)
        if isinstance(expression, ast.Attribute) and expression.attr in {"shape", "T"}:
            value = self._eval(expression.value)
            if expression.attr == "shape":
                return _Value(tuple(value.data.shape), True)
            return _Value(value.data.T, value.summary)
        if isinstance(expression, ast.Subscript):
            if isinstance(expression.value, ast.Name) and expression.value.id == "STORE":
                handle = self._eval(expression.slice).data
                if isinstance(handle, str) and handle in self.handles:
                    return _Value(self.handles[handle])
                raise ValueError("analysis handle was not declared")
            value = self._eval(expression.value)
            if isinstance(value.data, tuple) and not value.summary:
                result = value.data[self._index(expression.slice)]
                return result if isinstance(result, _Value) else _Value(result, value.summary)
            return _Value(value.data[self._index(expression.slice)], value.summary)
        if isinstance(expression, ast.Call):
            return self._call(expression)
        raise ValueError("unsupported analysis expression")

    def _index(self, expression):
        if isinstance(expression, ast.Tuple):
            return tuple(self._index(part) for part in expression.elts)
        if isinstance(expression, ast.Slice):
            parts = [self._index(part) if part is not None else None
                     for part in (expression.lower, expression.upper, expression.step)]
            return slice(*parts)
        value = self._eval(expression).data
        if type(value) is not int:
            raise ValueError("analysis indexes must be integers or slices")
        return value

    @staticmethod
    def _number_shape(data):
        if isinstance(data, (int, float, np.number)):
            return ()
        if isinstance(data, np.ndarray) or type(data).__module__ == "torch" and hasattr(data, "shape"):
            return tuple(data.shape)
        raise ValueError("expected a numerical tensor or scalar")

    def _call(self, expression):
        name = _plain_name(expression.func)
        values = [self._eval(arg) for arg in expression.args]
        if any(kw.arg is None for kw in expression.keywords):
            raise ValueError("keyword expansion is unavailable")
        kwargs = {kw.arg: self._eval(kw.value).data for kw in expression.keywords}
        args = [value.data for value in values]
        if name == "print" and not kwargs:
            self._print(values)
            return _Value(None, True)
        namespace, _, operation = name.partition(".")
        if namespace not in {"np", "torch"} or not args:
            raise ValueError("unsupported analysis operation")
        if namespace == "torch":
            # Load PyTorch only for scripts that request it. All tensors stay on CPU.
            if self.torch is None:
                import torch
                torch.set_num_threads(1)
                self.torch = torch
            library = self.torch
        else:
            library = np
        for arg in args:
            self._number_shape(arg)
        if operation in _REDUCERS and len(args) == 1:
            allowed = {"axis", "keepdims"} if namespace == "np" else {"dim", "keepdim"}
            if set(kwargs) <= allowed:
                reducer = {"min": "amin", "max": "amax"}.get(operation, operation) if namespace == "torch" else operation
                result = getattr(library, reducer)(*args, **kwargs)
                inputs = math.prod(self._number_shape(args[0]))
                outputs = math.prod(self._number_shape(result))
                return _Value(result, values[0].summary or inputs >= 2 * outputs > 0)
        if operation in _ELEMENTWISE and len(args) == 1 and not kwargs:
            return _Value(getattr(library, operation)(*args), values[0].summary)
        if name in {"torch.as_tensor", "np.asarray", "np.ravel"} and len(args) == 1 and not kwargs:
            return _Value(getattr(library, operation)(args[0]), values[0].summary)
        if name == "np.corrcoef" and len(args) == 2 and not kwargs and all(a.ndim == 1 and a.size >= 2 for a in args):
            return _Value(np.corrcoef(*args), True)
        if operation in {"linalg.svd", "linalg.svdvals"} and len(args) == 1:
            matrix = args[0]
            if matrix.ndim != 2 or min(matrix.shape) < 2 or max(matrix.shape) > 512:
                raise ValueError("analysis SVD needs a matrix with at most 512 rows and columns")
            if name == "torch.linalg.svdvals" and not kwargs:
                return _Value(library.linalg.svdvals(matrix), True)
            if operation == "linalg.svd" and set(kwargs) <= {"full_matrices", "compute_uv"}:
                if namespace == "np" and kwargs.get("compute_uv") is False:
                    return _Value(np.linalg.svd(matrix, compute_uv=False), True)
                if "compute_uv" not in kwargs:
                    u, singular, vh = library.linalg.svd(matrix, full_matrices=False)
                    return _Value((_Value(u), _Value(singular, True), _Value(vh)))
        raise ValueError("unsupported analysis operation or arguments")

    def _print(self, values):
        parts = []
        for value in values:
            if not value.summary:
                raise ValueError("analysis output must be a statistic, not a raw tensor")
            data = value.data
            if isinstance(data, np.ndarray):
                if data.size > 16 or not np.isfinite(data).all():
                    raise ValueError("analysis output has too many values")
                data = data.tolist()
            elif type(data).__module__ == "torch":
                if data.numel() > 16:
                    raise ValueError("analysis output has too many values")
                data = data.detach().numpy()
                if not np.isfinite(data).all():
                    raise ValueError("analysis output must be finite")
                data = data.tolist()
            elif isinstance(data, (float, np.floating)) and not math.isfinite(data):
                raise ValueError("analysis output must be finite")
            parts.append(str(data))
        self.output = (self.output + " ".join(parts) + "\n")[:MAX_OUTPUT_LENGTH]


def _worker(pipe, code, handles):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pipe.send((True, _Script(handles).run(code)))
    except (ArithmeticError, AttributeError, ImportError, IndexError, RuntimeError, SyntaxError, TypeError, ValueError):
        # Native exception messages can quote numeric inputs.
        pipe.send((False, None))
    finally:
        pipe.close()


def run_analysis_script(store, code, names):
    """Read only the explicitly named handles and stop the worker at its deadline."""
    if not isinstance(code, str) or not 0 < len(code) <= MAX_SCRIPT_LENGTH:
        raise ValueError("invalid analysis script length")
    if not 1 <= len(names) <= 2 or len(set(names)) != len(names):
        raise ValueError("analysis script needs one or two distinct handles")
    handles = {name: store.get(name) for name in names}
    for array in handles.values():
        _bounded_shape(array.shape)
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    worker = context.Process(target=_worker, args=(send, code, handles), daemon=True)
    deadline = time.monotonic() + SCRIPT_TIMEOUT
    try:
        worker.start()
        send.close()
        if not receive.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError("analysis script exceeded 30 seconds")
        try:
            ok, output = receive.recv()
        except EOFError:
            raise ValueError("analysis script worker stopped without a result") from None
        if not ok:
            raise ValueError("analysis script rejected")
        return {"stdout": output}
    finally:
        receive.close()
        send.close()
        if worker.pid is not None:
            worker.join(timeout=0.1)
            if worker.is_alive():
                worker.kill()
                worker.join()
        worker.close()
