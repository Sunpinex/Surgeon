"""Local-only tensor handles for bounded diagnostic analysis."""
from __future__ import annotations

import re

import numpy as np


_NAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.:/-]{0,100}\Z")


class TensorStore:
    def __init__(self, max_bytes=128 * 1024 * 1024):
        self._arrays = {}
        self.max_bytes = max_bytes
        self.nbytes = 0

    def put(self, prefix, tensors):
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,23}", prefix):
            raise ValueError("invalid handle prefix")
        if not tensors or len(tensors) > 512:
            raise ValueError("invalid tensor group")
        staged = {}
        total = self.nbytes
        for key, value in tensors.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise ValueError("invalid tensor name")
            name = f"{prefix}.{key}"
            if name in self._arrays:
                raise ValueError("handle already exists")
            if hasattr(value, "detach"):
                value = value.detach().cpu().float().numpy()
            array = np.asarray(value)
            if array.dtype.kind not in "fiub":
                raise ValueError("expected a numeric tensor")
            total += array.size * 4
            if total > self.max_bytes:
                raise ValueError("local tensor capacity exceeded")
            staged[name] = np.array(array, dtype=np.float32, copy=True)
        self._arrays.update(staged)
        self.nbytes = total
        return {name: list(value.shape) for name, value in staged.items()}

    def get(self, handle):
        if handle not in self._arrays:
            raise ValueError("unknown tensor handle")
        return self._arrays[handle]


def analyze(store, operation, handles):
    """Accept data references and operation names only. Matrices stay local."""
    arity = {"svd": 1, "summary": 1, "paired_svd": 2, "correlation": 2}
    if operation not in arity or len(handles) != arity[operation]:
        raise ValueError("invalid operation or number of handles")
    arrays = [store.get(name) for name in handles]
    a = arrays[0]
    if not a.size:
        raise ValueError("empty analysis input")
    if len(arrays) == 2 and a.shape != arrays[1].shape:
        raise ValueError("both handles need identical shape and aligned rows")
    if operation in {"correlation", "summary"}:
        x = a.reshape(-1)
        # The deterministic stride is shared for paired operands.
        stride = max(1, (x.size + 65535) // 65536)
        x = x[::stride].astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite analysis input")
        facts = {"sampled_elements": len(x), "input_shape": list(a.shape)}
        if operation == "summary":
            return {**facts, "mean": float(x.mean()), "std": float(x.std()),
                    "min": float(x.min()), "max": float(x.max())}
        y = arrays[1].reshape(-1)[::stride].astype(np.float64)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite analysis input")
        return {**facts, "pearson_r": (float(np.corrcoef(x, y)[0, 1])
                                      if x.std() > 0 and y.std() > 0 else None)}

    # Preserve the last axis as channels; uniformly subsample both axes before SVD.
    def sample(matrix):
        matrix = np.atleast_2d(matrix)
        matrix = matrix.reshape(-1, matrix.shape[-1])
        return matrix[::max(1, (len(matrix) + 127) // 128),
                      ::max(1, (matrix.shape[1] + 511) // 512)].astype(np.float64)

    x = sample(a)
    if operation == "paired_svd":
        x -= sample(arrays[1])
    if not np.isfinite(x).all():
        raise ValueError("nonfinite analysis input")
    x -= x.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(x, compute_uv=False)
    energy = singular ** 2
    return {"input_shape": list(a.shape), "sampled_shape": list(x.shape),
            "centered": True, "singular_values_top5": singular[:5].tolist(),
            "explained_energy_top5": (energy[:5] / energy.sum()).tolist()
            if energy.sum() else [0.] * min(5, len(singular))}
