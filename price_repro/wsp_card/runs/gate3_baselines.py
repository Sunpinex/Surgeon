"""Prepare the fixed-parameter Day 6 comparator on signed development data."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from pathlib import Path

import torch

from cardest_doctor.framework.pg_audit import _atomic_json
from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.runs.gate1_data import FitData
from wsp_card.runs.gate1_local_surgery import _LAYER, _capture, _golden_projection, _save


_RANK = 4
_SCALE = 0.5
_MAX_TARGETS = 256
_MIN_OVERESTIMATE = 2.0
_MAX_CLEAN_ERROR = 0.3
_MAX_TRUTH_GAP = 0.5


def _support_pairs(fit):
    clean, overestimates = [], []
    for row in fit.support.values():
        if row.table_count < 2:
            continue
        truth = row.record.true_log_card
        residual = math.log(max(1.0, row.baseline)) - truth
        if abs(residual) < _MAX_CLEAN_ERROR:
            clean.append((truth, row.statement_id, row))
        elif residual > _MIN_OVERESTIMATE:
            overestimates.append((-residual, row.statement_id, row))

    clean.sort()
    truths = [truth for truth, _, _ in clean]
    pairs = []
    for _, _, target in sorted(overestimates):
        truth = target.record.true_log_card
        start = bisect_right(truths, truth - _MAX_TRUTH_GAP)
        stop = bisect_left(truths, truth + _MAX_TRUTH_GAP)
        if start < stop:
            _, _, reference = min(clean[start:stop], key=lambda item: (abs(item[0] - truth), item[1]))
            pairs.append((target, reference))
            if len(pairs) == _MAX_TARGETS:
                break
    if len(pairs) < _RANK:
        raise ValueError("signed support has too few matched overestimates for a rank-four cut")
    return pairs


def _fit_directions(fit, adapter, batch_size):
    pairs = _support_pairs(fit)
    rows = {row.statement_id: row for pair in pairs for row in pair}
    positions = {statement_id: index for index, statement_id in enumerate(rows)}
    _, activations = _capture(adapter, list(rows.values()), batch_size)
    targets = [positions[target.statement_id] for target, _ in pairs]
    references = [positions[reference.statement_id] for _, reference in pairs]
    differences = activations[targets].double() - activations[references].double()
    _, singular_values, right_vectors = torch.linalg.svd(differences, full_matrices=False)
    tolerance = singular_values[0] * max(differences.shape) * torch.finfo(differences.dtype).eps
    if len(singular_values) < _RANK or singular_values[_RANK - 1] <= tolerance:
        raise ValueError("paired support contrasts do not identify four independent FFN directions")
    return right_vectors[:_RANK].mT.contiguous(), len(pairs)


@torch.no_grad()
def prepare_fixed_wsp(fit: FitData, adapter: BaseCardAdapter, output: Path, *, batch_size: int = 96) -> dict:
    """Fit one rank-four ablation with a fixed FFN and Golden eigenvalue Q25."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("a positive batch size is required")
    target = adapter.get_surgical_targets().get(_LAYER)
    if target is None:
        raise ValueError("the signed checkpoint must expose the fixed FFN layer")

    directions, pair_count = _fit_directions(fit, adapter, batch_size)
    projection, lam, occurrences = _golden_projection(adapter, fit, batch_size)
    left = -_SCALE * directions
    right = (directions.mT @ target.weight.double()) @ projection

    output = Path(output)
    output.mkdir(parents=True, mode=0o700)
    filename = "fixed-wsp.pt"
    report = {
        "schema": 1,
        "manifest_sha256": fit.manifest_sha256,
        "layer": _LAYER,
        "cut_strength": _SCALE,
        "lambda_percentile": 25,
        "lambda": lam,
        "support_fit": {"target_cap": _MAX_TARGETS, "min_overestimate": _MIN_OVERESTIMATE,
                        "max_clean_error": _MAX_CLEAN_ERROR, "max_true_log_gap": _MAX_TRUTH_GAP,
                        "order": "descending signed overestimate, then statement ID",
                        "pairs": pair_count},
        "golden_intermediates": len(fit.golden_examples),
        "golden_valid_token_occurrences": occurrences,
        "artifact": {"file": filename, **_save(output / filename, left, right)},
    }
    _atomic_json(output / "report.json", report)
    return report
