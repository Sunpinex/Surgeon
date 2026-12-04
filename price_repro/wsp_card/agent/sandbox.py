"""Local tensors, bounded forward calls, and transactional static surgery."""

import ast
from collections.abc import Mapping, Sequence
from hashlib import sha256
from io import BytesIO
import json
import math
from numbers import Real
import re
from threading import RLock
from typing import Protocol

import numpy as np
import torch

from ..adapters.base import BaseCardAdapter
from . import analysis


_ROWS_PER_UNIT = 1024
_MAX_UNITS = 45
_MAX_PUBLIC_BYTES = 3000
_MAX_PATCH_BYTES = 500_000
_MAX_PATCH_LAYERS = 4
_MAX_HANDLES = 1024
_MAX_CAPTURE_LAYERS = 8
_MAX_STRUCTURE_LOOKUP = 16
_GRAM_BATCH_ROWS = 96
_MAX_ANALYSIS_INPUTS = 32
_MAX_ANALYSIS_OUTPUTS = 16
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_CHECKS = (
    "numeric_integrity", "validation_improved", "golden_safe", "compact_static",
)


class TrustedJudge(Protocol):
    """Evaluate the adapter owned by the sandbox and return aggregate evidence."""

    preview_rows: int
    judge_rows: int

    def preview(self, hook_fns: dict) -> dict: ...

    def evaluate(self, patch_bytes: int) -> dict: ...


class _StoreFull(ValueError):
    pass


def _array(value, *, mask=False):
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            value = value.double()
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.dtype.kind not in "bifu" or (mask and value.dtype.kind != "b"):
        raise ValueError("real numerical arrays and boolean masks are required")
    if value.dtype.kind != "b":
        value = value.astype(np.float64, copy=False)
    if not np.isfinite(value).all():
        raise ValueError("stored arrays must be finite")
    return value


def _row_values(values, size, *, counts=False):
    if values is None:
        return None
    array = _array(values)
    if array.shape != (size,) or array.dtype.kind == "b" or (array < 0).any():
        raise ValueError("metadata must contain one nonnegative number per row")
    if counts and ((array < 1).any() or (array != np.floor(array)).any()):
        raise ValueError("Golden occurrences must be positive integers")
    return np.array(array, copy=True)


def _support_arrays(values, size):
    if values is None:
        return {}
    if (not isinstance(values, Mapping) or len(values) > _MAX_ANALYSIS_INPUTS
            or any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in values)):
        raise ValueError("invalid support metadata fields")
    arrays = {name: _array(value) for name, value in values.items()}
    if any(array.ndim < 1 or array.shape[0] != size for array in arrays.values()):
        raise ValueError("support metadata must be aligned with the support rows")
    if "mean_l1" in arrays and arrays["mean_l1"].shape != (size, size):
        raise ValueError("pairwise distances must have a square support shape")
    return arrays


def _structure_catalog(values, structure):
    if values is None:
        return {}
    if (not isinstance(values, Mapping) or structure is None or structure.ndim != 1
            or structure.dtype.kind != "f" or (structure < 0).any()
            or (structure >= 2**53).any() or (structure != np.trunc(structure)).any()
            or set(map(int, structure)) != set(values) or any(type(uid) is not int for uid in values)):
        raise ValueError("support structure labels must identify the aligned structure codes")
    catalog = {}
    for uid, record in values.items():
        if not isinstance(record, Mapping) or set(record) != {"tables", "filter_columns"}:
            raise ValueError("support structures must contain only table and filter column names")
        fields = {}
        for field, names in record.items():
            if (not isinstance(names, (list, tuple)) or len(names) > 32
                    or any(not isinstance(name, str) or not 1 <= len(name) <= 128
                           or not name.isprintable() for name in names)):
                raise ValueError("invalid support structure name")
            fields[field] = tuple(names)
        catalog[uid] = fields
    return catalog


def _golden_features_only(example):
    fields = ("sql", "truth", "cardinality", "filtered_cartesian_bound")
    if isinstance(example, Mapping):
        return all(example.get(field) is None for field in fields)
    return all(getattr(example, field, None) is None for field in fields)


def _units(rows):
    return (rows + _ROWS_PER_UNIT - 1) // _ROWS_PER_UNIT


def _summary(values):
    if not values.size:
        return {"count": 0}
    p05, p50, p95 = np.percentile(values, (5, 50, 95))
    return {"count": int(values.size), "p05": float(p05), "p50": float(p50), "p95": float(p95)}


def _json_size(value):
    return len(json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode())


class FactorLineage:
    """Track the sources of individual published arrays across straight-line tool scripts."""

    def __init__(self, golden_rows):
        self.golden_rows = golden_rows
        self.sources = {}
        self.published = set()

    def capture(self, split, layers, gram, result):
        def register(value):
            if isinstance(value, dict):
                for child in value.values():
                    register(child)
            elif isinstance(value, str) and re.fullmatch(r"h[1-9][0-9]*", value):
                self.sources[value] = frozenset([split])

        register(result)
        if (split == "golden" and gram and len(layers) == 1 and result.get("rows") == self.golden_rows
                and "golden_covariance" in result):
            self.sources[result["golden_covariance"]] = frozenset(["golden", "full_golden_gram:" + layers[0]])

    def script(self, code, bindings, outputs):
        variables = {alias: self.sources.get(handle, frozenset()) for alias, handle in bindings.items()}
        store = {handle: handle for handle in bindings.values()} | bindings
        strings = {}

        def literal(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.Name):
                return strings.get(node.id)

        def sources(node):
            if isinstance(node, ast.Name):
                return variables.get(node.id, frozenset())
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "STORE":
                return self.sources.get(store.get(literal(node.slice)), frozenset())
            return frozenset().union(*(sources(child) for child in ast.iter_child_nodes(node)))

        def bind(target, value):
            if isinstance(target, ast.Name):
                variables[target.id] = sources(value)
                strings[target.id] = literal(value)
            elif isinstance(target, (ast.Tuple, ast.List)):
                values = value.elts if isinstance(value, (ast.Tuple, ast.List)) else [value] * len(target.elts)
                for child, item in zip(target.elts, values):
                    bind(child, item)

        for statement in ast.parse(code).body:
            expression = statement.value
            for node in ast.walk(expression):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "publish"
                        and len(node.args) == 2 and (name := literal(node.args[0])) in outputs):
                    handle = outputs[name]
                    self.sources[handle] = sources(node.args[1])
                    self.published.add(handle)
            if isinstance(statement, ast.Assign):
                bind(statement.targets[0], expression)

    def factors(self, specs):
        factors = []
        for layer, left, right in specs:
            if left not in self.published or right not in self.published:
                return None
            lhs, rhs = self.sources[left], self.sources[right]
            if not {"support", "full_golden_gram:" + layer} <= lhs | rhs:
                return None
            factors.append({"layer": layer, "left": left, "right": right,
                            "left_sources": sorted(lhs), "right_sources": sorted(rhs)})
        return factors


def guarded_score(score):
    quantiles = ("subquery_q_p99", "root_q_p99", "root_p_p99")
    return (type(score) is dict and all(type(score.get(prefix + key)) in (int, float)
            and math.isfinite(score[prefix + key]) and score[prefix + key] > 0
            for key in quantiles for prefix in ("", "baseline_"))
            and type(score.get("golden_q_p50_ratio")) in (int, float) and 0 < score["golden_q_p50_ratio"] <= 1.01
            and type(score.get("golden_regressions")) is int and score["golden_regressions"] == 0
            and type(score.get("golden_count")) is int and score["golden_count"] == 700
            and score["subquery_q_p99"] < score["baseline_subquery_q_p99"]
            and score["root_q_p99"] <= score["baseline_root_q_p99"]
            and score["root_p_p99"] <= score["baseline_root_p_p99"])


_SCORE_FIELDS = ("subquery_q_p99", "root_q_p99", "root_p_p99", "baseline_subquery_q_p99",
                 "baseline_root_q_p99", "baseline_root_p_p99", "golden_regressions",
                 "golden_count", "golden_q_p50_ratio")


def dominates(score, incumbent):
    keys = ("subquery_q_p99", "root_p_p99")
    return (all(score[k] <= incumbent[k] for k in keys)
            and any(score[k] < incumbent[k] for k in keys))


def _aggregate(values, depth=0):
    """Copy small numeric aggregates while keeping internal judge fields local."""
    if type(values) is not dict or depth > 5:
        return {}
    summary = {}
    for key, value in values.items():
        if len(summary) >= 16:
            break
        if (not isinstance(key, str) or not _NAME.fullmatch(key) or key.startswith("private")
                or key in {"sql", "uid", "statement_id", "truth", "cardinality", "plan_digests"}):
            continue
        if type(value) is bool or (type(value) is int and abs(value) < 2**63):
            summary[key] = value
        elif type(value) is float and math.isfinite(value):
            summary[key] = value
        elif type(value) is dict:
            nested = _aggregate(value, depth + 1)
            if nested:
                summary[key] = nested
    return summary


def _omit_last_aggregate(summary):
    key = next(reversed(summary))
    value = summary[key]
    if isinstance(value, dict) and value:
        _omit_last_aggregate(value)
        if value:
            return
    summary.pop(key)


def _join_batches(arrays, *, tokens=False):
    if len(arrays) == 1:
        return arrays[0]
    if tokens:
        width = max(value.shape[1] for value in arrays)
        arrays = [np.pad(value, [(0, 0), (0, width - value.shape[1])] + [(0, 0)] * (value.ndim - 2))
                  if value.shape[1] < width else value for value in arrays]
    return np.concatenate(arrays, axis=0)


def _weights_unchanged(snapshot, *, skip=None):
    if skip is None:
        skipped = ()
    elif isinstance(skip, torch.Tensor):
        skipped = (id(skip),)
    else:
        skipped = tuple(id(item) for item in skip)
    return all(id(weight) in skipped or torch.equal(weight, clean) for weight, clean in snapshot)


class SurgerySandbox:
    """Keep all row-level arrays in a bounded, session-local store.

    Only the four tool methods accept model-selected arguments. Construction,
    inventory, budget, and committed patch bytes belong to the local runner.
    The runner supplies feature-only Golden examples and a separate judge.
    """

    def __init__(self, adapter: BaseCardAdapter, *, support, golden, judge: TrustedJudge,
                 max_units=30, store_limit_bytes=128 * 1024**2, allowed_layers=(),
                 support_truth=None, golden_occurrences=None, support_metadata=None,
                 support_structures=None, write_authorized=True, max_judge_attempts=1):
        if type(max_units) is not int or not 0 <= max_units <= _MAX_UNITS:
            raise ValueError("forward budget must be an integer from 0 to 45")
        if type(max_judge_attempts) is not int or max_judge_attempts not in (1, 2):
            raise ValueError("max_judge_attempts must be 1 or 2")
        if type(store_limit_bytes) is not int or store_limit_bytes <= 0:
            raise ValueError("local storage limit must be a positive integer")
        if type(write_authorized) is not bool:
            raise ValueError("write authorization must be Boolean")
        preview_rows, judge_rows = judge.preview_rows, judge.judge_rows
        if any(type(count) is not int or count <= 0 for count in (preview_rows, judge_rows)):
            raise ValueError("trusted judge must declare positive forward row counts")
        self._adapter = adapter
        self._judge = judge
        self._datasets = {"support": tuple(support), "golden": tuple(golden)}
        if not all(map(_golden_features_only, self._datasets["golden"])):
            raise ValueError("Golden examples must contain features only")
        self._row_metadata = {
            "support": ("truth", _row_values(support_truth, len(self._datasets["support"]))),
            "golden": ("occurrences", _row_values(golden_occurrences, len(self._datasets["golden"]), counts=True)),
        }
        support_arrays = _support_arrays(support_metadata, len(self._datasets["support"]))
        self._support_structures = _structure_catalog(support_structures, support_arrays.get("structure"))
        support_bytes = sum(array.nbytes for array in support_arrays.values())
        if support_bytes > store_limit_bytes:
            raise ValueError("support metadata exceeds the local store limit")
        self._support_metadata = {name: np.array(array, copy=True) for name, array in support_arrays.items()}
        self._targets = dict(adapter.get_surgical_targets())
        self._bottlenecks = tuple(dict.fromkeys(adapter.get_patchable_bottlenecks()))
        self._capture_names = self._targets.keys() | set(self._bottlenecks)
        if any(not isinstance(name, str) or not 1 <= len(name) <= 128 for name in self._capture_names):
            raise ValueError("adapter layer names must be compact nonempty strings")
        self._allowed_layers = frozenset(allowed_layers)
        if not self._allowed_layers <= self._targets.keys():
            raise ValueError("diagnostic permission must identify surgical targets")
        self._write_authorized = write_authorized
        self.max_judge_attempts = max_judge_attempts
        self.refusal_step_limit = 8 if max_judge_attempts == 2 and not write_authorized else None
        self._attempts = 0
        self._lineage = FactorLineage(len(self._datasets["golden"])) if max_judge_attempts == 2 else None
        self._incumbent = None
        self._clean = self._weights() if max_judge_attempts == 2 else []
        self._preview_cost = _units(preview_rows)
        self._judge_cost = _units(judge_rows)
        self._limit = max_units
        self._used = 0
        self._store = {}
        self._store_bytes = support_bytes
        self._store_limit = store_limit_bytes
        self._committed_patch = None
        self._committed_snapshot = []
        self._closed = False
        self._lock = RLock()
        if _json_size(self.describe()) > _MAX_PUBLIC_BYTES:
            raise ValueError("adapter inventory exceeds the tool response limit")

    @property
    def committed_patch_bytes(self):
        with self._lock:
            return self._committed_patch

    @property
    def incumbent(self):
        with self._lock:
            return self._incumbent

    @property
    def budget(self):
        with self._lock:
            return {"used": self._used, "remaining": self._limit - self._used}

    def describe(self):
        """Return only the inventory needed to issue safe tool arguments."""
        with self._lock:
            inventory = {"rows": {split: len(rows) for split, rows in self._datasets.items()},
                         "targets": list(self._targets), "bottlenecks": list(self._bottlenecks),
                         "allowed_layers": sorted(self._allowed_layers),
                         "forward_cost": {"preview_hook": self._preview_cost,
                                          "apply_patch_and_judge": self._judge_cost},
                         "budget": self.budget}
            if self._support_metadata:
                inventory["support_metadata"] = sorted(self._support_metadata)
            if self.max_judge_attempts == 2:
                inventory["max_judge_attempts"] = 2
            return inventory

    @torch.no_grad()
    def rollback(self):
        """Let the trusted runner undo a commit if local persistence fails."""
        with self._lock:
            if self.max_judge_attempts == 2:
                self._incumbent = None
                self._committed_patch = None
                safe = self._restore(self._clean)
                self._closed = True
                return safe and _weights_unchanged(self._clean)
            if self._committed_patch is None:
                return not self._closed
            self._closed = True
            safe = self._restore(self._committed_snapshot)
            self._committed_patch = None
            self._committed_snapshot = []
            return safe

    def _reply(self, status, **body):
        result = {"status": status, "budget": self.budget, **body}
        if _json_size(result) > _MAX_PUBLIC_BYTES and "output" in result:
            output = result["output"]
            lo, hi = 0, len(output)
            result["output"] = ""
            if _json_size(result) <= _MAX_PUBLIC_BYTES:
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    result["output"] = output[:mid]
                    if _json_size(result) <= _MAX_PUBLIC_BYTES:
                        lo = mid
                    else:
                        hi = mid - 1
                result["output"] = output[:lo]
        summary = result.get("summary")
        while summary and _json_size(result) > _MAX_PUBLIC_BYTES:
            _omit_last_aggregate(summary)
        if _json_size(result) > _MAX_PUBLIC_BYTES:
            return {"status": "error", "code": "summary_too_large", "budget": self.budget}
        return result

    def _unavailable(self):
        if self._closed:
            return self._reply("error", code="sandbox_closed")
        if self._committed_patch is not None:
            return self._reply("error", code="sandbox_committed")
        return None

    def _charge(self, cost):
        if self._used + cost > self._limit:
            return False
        self._used += cost
        return True

    def _handle(self, name):
        if not isinstance(name, str):
            raise ValueError("invalid handle")
        return self._store[name]

    def _publish(self, values):
        arrays = {name: _array(value) for name, value in values.items()}
        size = sum(array.nbytes for array in arrays.values())
        if self._store_bytes + size > self._store_limit or len(self._store) + len(arrays) > _MAX_HANDLES:
            raise _StoreFull("local tensor storage exhausted")
        handles = {}
        staged = {}
        for serial, (name, array) in enumerate(arrays.items(), start=len(self._store) + 1):
            handle = f"h{serial}"
            local = np.array(array, copy=True, order="C")
            local.setflags(write=False)
            staged[handle] = local
            handles[name] = handle
        self._store.update(staged)
        self._store_bytes += size
        return handles

    def _requests(self, split, row_indices, layers, *, allow_duplicates=False):
        if not isinstance(split, str) or split not in self._datasets:
            raise ValueError("invalid split")
        batch = self._datasets[split]
        maximum = _MAX_UNITS * _ROWS_PER_UNIT
        if isinstance(row_indices, str):
            stored = self._handle(row_indices)
            if (stored.ndim != 1 or not 1 <= stored.size <= maximum or stored.dtype.kind != "f"
                    or (stored < 0).any() or (stored >= len(batch)).any() or (stored != np.trunc(stored)).any()):
                raise ValueError("invalid row index handle")
            row_indices = list(map(int, stored))
        elif isinstance(row_indices, Mapping) and set(row_indices) == {"start", "stop"}:
            start, stop = row_indices["start"], row_indices["stop"]
            if (type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(batch)
                    or stop - start > maximum):
                raise ValueError("invalid row range")
            row_indices = range(start, stop)
        if (not isinstance(row_indices, Sequence) or isinstance(row_indices, (str, bytes))
                or not 1 <= len(row_indices) <= maximum):
            raise ValueError("invalid rows")
        if (any(type(index) is not int or not 0 <= index < len(batch) for index in row_indices)
                or (not allow_duplicates and len(set(row_indices)) != len(row_indices))):
            raise ValueError("invalid or duplicate row indices")
        if (not isinstance(layers, Sequence) or isinstance(layers, (str, bytes))
                or len(layers) > _MAX_CAPTURE_LAYERS
                or any(not isinstance(name, str) or name not in self._capture_names for name in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError("invalid or duplicate capture layers")
        return batch, row_indices

    def _structure_lookup(self, split, row_indices, layers, ids):
        if (split != "support" or not isinstance(row_indices, (list, tuple)) or row_indices
                or not isinstance(layers, (list, tuple)) or layers):
            return self._reply("error", code="invalid_request")
        if isinstance(ids, str):
            stored = self._store.get(ids)
            if (stored is None or stored.ndim != 1 or not 1 <= stored.size <= _MAX_STRUCTURE_LOOKUP
                    or stored.dtype.kind != "f" or (stored != np.trunc(stored)).any()):
                return self._reply("error", code="invalid_request")
            ids = list(map(int, stored))
        if (not isinstance(ids, (list, tuple)) or not 1 <= len(ids) <= _MAX_STRUCTURE_LOOKUP
                or any(type(uid) is not int or uid not in self._support_structures for uid in ids)
                or len(set(ids)) != len(ids)):
            return self._reply("error", code="invalid_request")
        return self._reply("ok", structures={str(uid): self._support_structures[uid].copy() for uid in ids})

    def _intervention(self, split, values, rows):
        if (split != "support" or not isinstance(values, Mapping)
                or set(values) != {"layer", "operation", "values"}):
            raise ValueError("invalid support intervention")
        layer, operation = values["layer"], values["operation"]
        if (not isinstance(layer, str) or layer not in self._capture_names
                or operation not in ("add", "replace") or (operation == "replace" and layer not in self._bottlenecks)):
            raise ValueError("invalid support intervention site")
        proposal = self._handle(values["values"])
        if (proposal.dtype.kind != "f" or not proposal.size or not 1 <= proposal.ndim <= 3
                or (operation == "replace" and proposal.ndim != 2)
                or (proposal.ndim > 1 and proposal.shape[0] != rows)):
            raise ValueError("invalid support intervention values")
        return layer, operation, proposal

    def _intervention_hooks(self, intervention, start, stop):
        layer, operation, values = intervention
        proposal = values if values.ndim == 1 else values[start:stop]

        def intervene(observed):
            if not observed.is_floating_point() or observed.ndim not in (2, 3):
                raise ValueError("unsupported intervention activation")
            replacement = torch.tensor(proposal, device=observed.device, dtype=observed.dtype)
            if replacement.shape == observed.shape:
                result = replacement if operation == "replace" else observed + replacement
            elif operation == "add" and replacement.shape == observed.shape[-1:]:
                result = observed + replacement
            elif operation == "add" and observed.ndim == 3 and replacement.shape == observed[:, 0].shape:
                result = observed.clone()
                result[:, 0] += replacement
            else:
                raise ValueError("intervention shape differs from the observed activation")
            if not torch.isfinite(result).all():
                raise ValueError("intervention produced nonfinite activations")
            return result

        return {layer: intervene}

    @torch.no_grad()
    def forward_capture(self, *, split, row_indices, layers, structure_ids=None, intervention=None,
                        golden_gram=False, first_token=False):
        """Capture selected rows only from support or feature-only Golden data."""
        with self._lock:
            unavailable = self._unavailable()
            if unavailable:
                return unavailable
            if type(golden_gram) is not bool or type(first_token) is not bool:
                return self._reply("error", code="invalid_request")
            if structure_ids is not None:
                if intervention is not None or golden_gram or first_token:
                    return self._reply("error", code="invalid_request")
                return self._structure_lookup(split, row_indices, layers, structure_ids)
            try:
                batched_add = (split == "support" and isinstance(intervention, Mapping)
                               and intervention.get("operation") == "add")
                batch, indices = self._requests(split, row_indices, layers, allow_duplicates=batched_add)
                probe = self._intervention(split, intervention, len(indices)) if intervention is not None else None
                if golden_gram and (split != "golden" or len(layers) != 1 or layers[0] not in self._targets
                                    or self._row_metadata[split][1] is None):
                    raise ValueError("Golden covariance requires weighted examples at one linear layer")
                if first_token and split != "support" and not (split == "golden" and golden_gram):
                    raise ValueError("first-token capture is limited to support or golden_gram")
            except (KeyError, ValueError):
                return self._reply("error", code="invalid_request")
            if not self._charge(_units(len(indices))):
                return self._reply("error", code="budget_exhausted")
            snapshot = []
            try:
                if golden_gram:
                    result = self._golden_gram(batch, indices, layers[0], first_token=first_token)
                else:
                    snapshot = self._weights() if probe is not None else []
                    result = self._capture(batch, split, indices, layers, probe, snapshot, first_token=first_token)
            except _StoreFull:
                result = self._reply("error", code="store_full")
            except Exception:
                result = self._reply("error", code="capture_failed")
            finally:
                changed = not _weights_unchanged(snapshot)
                if changed:
                    self._restore(snapshot)
            if self._closed:
                return self._reply("error", code="rollback_failed")
            if changed:
                return self._reply("error", code="capture_failed")
            if self._lineage is not None and result["status"] == "ok":
                self._lineage.capture(split, layers, golden_gram, result)
            return result

    def _capture(self, batch, split, indices, layers, probe, snapshot, *, first_token):
        score_batches = []
        by_layer = {name: [] for name in layers}
        capture_bytes = 0
        for start in range(0, len(indices), _ROWS_PER_UNIT):
            chosen = indices[start:start + _ROWS_PER_UNIT]
            args = {} if probe is None else {"hook_fns": self._intervention_hooks(probe, start, start + len(chosen))}
            scores, captured = self._adapter.forward_with_hooks([batch[index] for index in chosen], layers, **args)
            score_array = _array(scores)
            if score_array.shape != (len(chosen),) or score_array.dtype.kind == "b" or (score_array < 0).any():
                raise ValueError("expected one finite nonnegative log cardinality per row")
            if set(captured) != set(layers):
                raise ValueError("the adapter did not return the requested activations")
            score_batches.append(score_array)
            capture_bytes += score_array.nbytes
            for name in layers:
                entry = captured[name]
                mask, output, source = entry["valid_mask"], entry["output"], entry["input"]
                if first_token and mask.ndim == 2:
                    mask, output = mask[:, :1], output[:, :1]
                    if source is not None:
                        source = source[:, :1]
                mask, output = _array(mask, mask=True), _array(output)
                source = None if source is None else _array(source)
                if (mask.ndim not in (1, 2) or mask.shape != output.shape[:-1]
                        or mask.shape[0] != len(chosen)
                        or (source is not None and mask.shape != source.shape[:-1])):
                    raise ValueError("activation and validity mask shapes differ")
                by_layer[name].append((source, output, mask))
                capture_bytes += output.nbytes + mask.nbytes + (source.nbytes if source is not None else 0)
            if self._store_bytes + capture_bytes > self._store_limit:
                raise _StoreFull("capture exceeds the local store limit")

        arrays = {"predictions": _join_batches(score_batches)}
        metadata_name, metadata = self._row_metadata[split]
        selected = list(indices)
        has_duplicates = len(set(selected)) != len(selected)
        if metadata is not None and not has_duplicates:
            arrays[metadata_name] = metadata[selected]
        fields = self._support_metadata if split == "support" and not has_duplicates else {}
        for name, values in fields.items():
            arrays["metadata", name] = values[np.ix_(selected, selected)] if name == "mean_l1" else values[selected]
        details = {}
        for name, parts in by_layer.items():
            sources, outputs, masks = zip(*parts)
            tokens = masks[0].ndim == 2
            mask = arrays[name, "valid_mask"] = _join_batches(masks, tokens=tokens)
            output = arrays[name, "output"] = _join_batches(outputs, tokens=tokens)
            details[name] = {"shape": list(output.shape), **_summary(output[mask])}
            if any(source is None for source in sources) != all(source is None for source in sources):
                raise ValueError("layer input availability changed between batches")
            if sources[0] is not None:
                arrays[name, "input"] = _join_batches(sources, tokens=tokens)
            if name in self._targets:
                arrays[name, "weight"] = self._targets[name].weight

        if not _weights_unchanged(snapshot):
            raise ValueError("support intervention changed a model weight")
        handles = self._publish(arrays)
        captures = {name: {kind: handles.get((name, kind)) for kind in ("input", "output", "valid_mask", "weight")}
                    for name in layers}
        extra = {metadata_name: handles[metadata_name]} if metadata_name in handles else {}
        if fields:
            extra["metadata"] = {name: handles["metadata", name] for name in fields}
        result = self._reply("ok", rows=len(indices), predictions=handles["predictions"], captures=captures,
                             **extra, summary={"predictions": _summary(arrays["predictions"]), "layers": details})
        if result["status"] != "ok":
            for handle in handles.values():
                self._store_bytes -= self._store.pop(handle).nbytes
        return result

    def _golden_gram(self, batch, indices, layer, *, first_token=False):
        occurrences = self._row_metadata["golden"][1]
        width = self._targets[layer].weight.shape[1]
        if self._store_bytes + width * width * 8 > self._store_limit:
            raise _StoreFull("Golden covariance exceeds the local store limit")
        count = 0
        gram = None
        for start in range(0, len(indices), _GRAM_BATCH_ROWS):
            chosen = list(indices[start:start + _GRAM_BATCH_ROWS])
            _, captures = self._adapter.forward_with_hooks([batch[index] for index in chosen], [layer])
            source, mask = captures[layer]["input"], captures[layer]["valid_mask"]
            if (not isinstance(source, torch.Tensor) or not source.is_floating_point()
                    or not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim not in (1, 2)
                    or mask.shape[0] != len(chosen) or source.shape != (*mask.shape, width)):
                raise ValueError("Golden covariance input and valid-token mask must align")
            weights = torch.as_tensor(occurrences[chosen], dtype=torch.float64, device=source.device)
            if first_token and mask.ndim == 2:
                if not mask[:, 0].all():
                    raise ValueError("Golden first-token covariance requires valid token zero")
                multiplicities = weights
                values = source[:, 0].double() * multiplicities.sqrt().unsqueeze(1)
            else:
                multiplicities = weights[torch.where(mask)[0]]
                values = source[mask].double() * multiplicities.sqrt().unsqueeze(1)
            batch_gram = values.T @ values
            gram = batch_gram if gram is None else gram.add_(batch_gram)
            count += int(multiplicities.sum().item())
        if not count:
            raise ValueError("Golden covariance has no valid token occurrences")
        handle = self._publish({"golden_covariance": gram / count})["golden_covariance"]
        return self._reply("ok", rows=len(indices), golden_covariance=handle, valid_token_occurrences=count)

    @torch.no_grad()
    def run_python(self, *, code, handles):
        """Run restricted numerical analysis over explicitly bound aliases and handle IDs."""
        with self._lock:
            unavailable = self._unavailable()
            if unavailable:
                return unavailable
            if (not isinstance(code, str) or not isinstance(handles, Mapping)
                    or len(handles) > _MAX_ANALYSIS_INPUTS
                    or any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in handles)):
                return self._reply("error", code="invalid_request")
            try:
                inputs = {}
                handle_aliases = {}
                for alias, handle in handles.items():
                    inputs[alias] = self._handle(handle)
                    handle_aliases.setdefault(handle, alias)
            except (KeyError, ValueError):
                return self._reply("error", code="invalid_handle")
            try:
                output, published = analysis.run_script(code, inputs, handle_aliases=handle_aliases)
                if (not isinstance(output, str) or type(published) is not dict
                        or len(published) > _MAX_ANALYSIS_OUTPUTS
                        or any(not isinstance(name, str) or not _NAME.fullmatch(name)
                               or name in inputs for name in published)):
                    raise ValueError("invalid analysis output")
                retained = self._publish(published)
                if self._lineage is not None:
                    self._lineage.script(code, handles, retained)
                return self._reply("ok", output=output[:_MAX_PUBLIC_BYTES], handles=retained)
            except TimeoutError:
                return self._reply("error", code="analysis_timeout")
            except _StoreFull:
                return self._reply("error", code="store_full")
            except analysis.AnalysisRejected as exc:
                return self._reply("error", code="analysis_rejected", analysis_reason=exc.code)
            except Exception:
                return self._reply("error", code="analysis_rejected")

    def _weights(self):
        return [(layer.weight, layer.weight.detach().clone()) for layer in self._targets.values()]

    def _restore(self, snapshot):
        safe = True
        try:
            self._adapter.rollback()
        except Exception:
            safe = False
        for weight, clean in snapshot:
            try:
                if not torch.equal(weight, clean):
                    weight.copy_(clean)
            except Exception:
                safe = False
        if not safe:
            self._closed = True
        return safe

    @torch.no_grad()
    def preview_hook(self, *, layer, center, direction, limit):
        """Apply a centered coordinate clamp during the judge's forward pass."""
        with self._lock:
            unavailable = self._unavailable()
            if unavailable:
                return unavailable
            if self.max_judge_attempts == 2:
                return self._reply("rejected", code="validation_feedback_requires_full_candidate")
            try:
                hook = self._clamp(layer, center, direction, limit)
            except (KeyError, ValueError):
                return self._reply("error", code="invalid_request")
            if not self._charge(self._preview_cost):
                return self._reply("error", code="budget_exhausted")
            snapshot = []
            changed = False
            try:
                snapshot = self._weights()
                report = self._judge.preview({layer: hook})
                if type(report) is not dict:
                    raise ValueError("expected an aggregate judge summary")
                visible = report.get("summary", report.get("metrics", report if "status" not in report else None))
                status = report.get("status", "verified")
                if status == "verified" and report.get("numeric_integrity") is not False:
                    result = self._reply("ok", summary=_aggregate(visible))
                else:
                    result = self._reply("rejected", code="preview_rejected", summary=_aggregate(visible))
            except Exception:
                result = self._reply("error", code="preview_failed")
            finally:
                changed = not _weights_unchanged(snapshot)
                if changed:
                    self._restore(snapshot)
            if self._closed:
                return self._reply("error", code="rollback_failed")
            return self._reply("error", code="preview_failed") if changed else result

    def _clamp(self, layer, center, direction, limit):
        if (not isinstance(layer, str) or layer not in self._bottlenecks
                or isinstance(limit, (bool, np.bool_)) or not isinstance(limit, Real)
                or not math.isfinite(limit) or limit < 0):
            raise ValueError("invalid clamp layer or limit")
        center, direction = self._handle(center), self._handle(direction)
        if (center.ndim != 1 or center.shape != direction.shape or not center.size
                or center.dtype.kind != "f" or direction.dtype.kind != "f"):
            raise ValueError("center and direction must have the same finite vector shape")
        scale = np.abs(direction).max()
        if scale == 0:
            raise ValueError("clamp direction must be nonzero")
        unit = direction / scale
        unit /= np.linalg.norm(unit)
        cached = {}

        @torch.no_grad()
        def clamp(observed):
            if not observed.is_floating_point() or observed.ndim < 2 or observed.shape[-1] != len(unit):
                raise ValueError("clamp vector width differs from observed activations")
            if observed.device not in cached:
                cached[observed.device] = (
                    torch.tensor(center, dtype=torch.float64, device=observed.device),
                    torch.tensor(unit, dtype=torch.float64, device=observed.device),
                )
            origin, axis = cached[observed.device]
            values = observed.double()
            coordinate = (values - origin) @ axis
            clipped = coordinate.clamp(-limit, limit)
            replacement = (values + (clipped - coordinate).unsqueeze(-1) * axis).to(observed)
            if not torch.isfinite(replacement).all():
                raise ValueError("clamp produced nonfinite activations")
            return replacement

        return clamp

    def _patch_entry(self, layer, left, right):
        first, second = self._handle(left), self._handle(right)
        shape = self._targets[layer].weight.shape
        if (first.ndim != 2 or second.ndim != 2 or first.dtype.kind != "f" or second.dtype.kind != "f"
                or first.shape[0] != shape[0] or second.shape[1] != shape[1]
                or first.shape[1] != second.shape[0] or not 0 < first.shape[1] <= min(shape)
                or first.nbytes + second.nbytes >= _MAX_PATCH_BYTES):
            raise ValueError("invalid compact low-rank factors")
        first_t, second_t = torch.tensor(first), torch.tensor(second)
        delta = first_t @ second_t
        if not torch.isfinite(delta).all() or not torch.any(delta != 0):
            raise ValueError("the patch must provide a finite nonzero update")
        return delta, first_t, second_t

    def _patch_specs(self, layer, left, right, patches):
        if patches is not None:
            if any(arg is not None for arg in (layer, left, right)):
                raise ValueError("specify either layer/left/right or patches, not both")
            if (not isinstance(patches, Sequence) or isinstance(patches, (str, bytes))
                    or not 1 <= len(patches) <= _MAX_PATCH_LAYERS):
                raise ValueError("patches must list 1 to 4 layer updates")
            specs = []
            seen = set()
            for item in patches:
                if (not isinstance(item, Mapping) or set(item) != {"layer", "left", "right"}
                        or not isinstance(item["layer"], str) or item["layer"] not in self._targets
                        or item["layer"] in seen):
                    raise ValueError("each patch entry must target a distinct valid layer")
                seen.add(item["layer"])
                specs.append((item["layer"], item["left"], item["right"]))
            return specs
        if not isinstance(layer, str) or layer not in self._targets or left is None or right is None:
            raise ValueError("invalid single-layer patch request")
        return [(layer, left, right)]

    def _build_patches(self, specs):
        deltas = []
        serialized_layers = {}
        total_raw_bytes = 0
        for layer, left, right in specs:
            delta, first_t, second_t = self._patch_entry(layer, left, right)
            total_raw_bytes += first_t.element_size() * first_t.numel() + second_t.element_size() * second_t.numel()
            if total_raw_bytes >= _MAX_PATCH_BYTES:
                raise ValueError("combined low-rank factors exceed the size limit")
            deltas.append((layer, delta))
            serialized_layers[layer] = {"left": first_t, "right": second_t, "rank": int(first_t.shape[1])}
        buffer = BytesIO()
        if len(specs) == 1:
            only_layer = specs[0][0]
            only = serialized_layers[only_layer]
            torch.save({"layer": only_layer, "left": only["left"], "right": only["right"]}, buffer)
        else:
            torch.save({"schema": 2, "layers": serialized_layers}, buffer)
        payload = buffer.getvalue()
        if not 0 < len(payload) < _MAX_PATCH_BYTES:
            raise ValueError("the serialized patch exceeds the size limit")
        return deltas, payload

    @torch.no_grad()
    def apply_patch_and_judge(self, *, layer=None, left=None, right=None, patches=None):
        """Merge a static single- or multi-layer patch and preserve it only after all judge checks pass."""
        with self._lock:
            unavailable = self._unavailable()
            if unavailable:
                return unavailable
            dual = self.max_judge_attempts == 2
            if dual and self._attempts == self.max_judge_attempts:
                return self._reply("error", code="judge_limit")
            try:
                specs = self._patch_specs(layer, left, right, patches)
            except ValueError:
                return self._reply("error", code="invalid_request")
            if not self._write_authorized or any(name not in self._allowed_layers for name, _, _ in specs):
                return self._reply("rejected", code="diagnostic_permission_required")
            if dual:
                if not all(isinstance(handle, str) for _, left, right in specs for handle in (left, right)):
                    return self._reply("error", code="invalid_patch")
                factors = self._lineage.factors(specs)
                if factors is None:
                    return self._reply("rejected", code="factor_lineage_required")
                if not _weights_unchanged(self._clean):
                    self._closed = True
                    self._restore(self._clean)
                    return self._reply("error", code="clean_state_mismatch")
            try:
                deltas, payload = self._build_patches(specs)
            except (KeyError, ValueError):
                return self._reply("error", code="invalid_patch")
            except Exception:
                return self._reply("error", code="patch_failed")
            if not self._charge(self._judge_cost):
                return self._reply("error", code="budget_exhausted")
            if dual:
                self._attempts += 1
                attempt = {"attempt": self._attempts, "patch_bytes": len(payload),
                           "patch_sha256": sha256(payload).hexdigest()}
            snapshot = []
            try:
                snapshot = self._weights()
                clean_by_id = {id(weight): clean for weight, clean in snapshot}
                touched = []
                for layer_name, delta in deltas:
                    self._adapter.apply_delta(layer_name, delta)
                    touched.append(self._targets[layer_name].weight)
                if (any(torch.equal(weight, clean_by_id[id(weight)]) for weight in touched)
                        or not _weights_unchanged(snapshot, skip=touched)):
                    raise ValueError("the native update must change exactly the selected weights")
                merged = [(weight, weight.detach().clone()) for weight in touched]
                report = self._judge.evaluate(len(payload))
                if (any(not torch.equal(weight, expected) for weight, expected in merged)
                        or not _weights_unchanged(snapshot, skip=touched)):
                    raise ValueError("the staged weights changed during evaluation")
                checks = report.get("checks") if type(report) is dict else None
                if (type(checks) is not dict or set(checks) != set(_CHECKS)
                        or any(type(value) is not bool for value in checks.values())):
                    raise ValueError("expected all four exact boolean judge checks")
                summary = _aggregate(report.get("summary", report.get("metrics")))
                verified = report.get("status") == "verified" and all(checks.values())
                if dual:
                    raw = report.get("score", {})
                    score = {k: raw[k] for k in _SCORE_FIELDS if k in raw and type(raw[k]) in (int, float)
                             and math.isfinite(raw[k])}
                    if verified and guarded_score(score):
                        if self._incumbent is None or dominates(score, self._incumbent["score"]):
                            self._incumbent = {**attempt, "payload": payload, "score": score,
                                               "factors": factors}
                            status = "incumbent"
                        else:
                            status = "retained"
                        result = self._reply(status, checks=checks, score=score)
                    else:
                        result = self._reply("rejected", code="judge_rejected", checks=checks, score=score)
                elif verified:
                    result = self._reply("committed", checks=checks, patch_bytes=len(payload), summary=summary)
                    self._committed_snapshot = snapshot
                    self._committed_patch = payload
                else:
                    failed = [check for check in _CHECKS if not checks[check]]
                    result = self._reply("rejected", code="judge_rejected", checks=checks,
                                         failed_checks=failed, summary=summary)
            except Exception:
                result = self._reply("error", code="judge_failed")
            finally:
                if self._committed_patch is None and snapshot:
                    self._restore(snapshot)
            if self._closed:
                return self._reply("error", code="rollback_failed")
            if dual:
                result.update(attempt, selected_attempt=self._incumbent["attempt"] if self._incumbent else None)
            return result

    @torch.no_grad()
    def finalize_selection(self):
        """Materialize the exact retained bytes once the feedback loop is over."""
        with self._lock:
            if self._closed or self._incumbent is None or not _weights_unchanged(self._clean):
                raise RuntimeError("cannot finalize the selected patch on clean weights")
            payload = self._incumbent["payload"]
            artifact = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            layers = artifact["layers"] if "layers" in artifact else {artifact["layer"]: artifact}
            try:
                for layer, values in layers.items():
                    self._adapter.apply_delta(layer, values["left"] @ values["right"])
                self._committed_patch = payload
                self._committed_snapshot = self._clean
            except BaseException:
                self.rollback()
                raise
            return payload
