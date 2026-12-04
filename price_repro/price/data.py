"""Unpadded query features, official artifact import and per-minibatch padding."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import pickle
from typing import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class Example:
    """PRICE tokens, cardinalities and an optional exact filtered row-count product."""

    features: Sequence
    pg_estimate: float
    cardinality: float | None = None
    filtered_cartesian_bound: int | None = None

    def __post_init__(self):
        if len(self.features) != 4:
            raise ValueError("expected four feature groups: join histograms, fanout, tables, filters")
        if not isfinite(self.pg_estimate) or self.pg_estimate < 0:
            raise ValueError("pg_estimate must be finite and nonnegative")
        if self.cardinality is not None and (not isfinite(self.cardinality) or self.cardinality < 0):
            raise ValueError("cardinality must be finite and nonnegative")
        if self.filtered_cartesian_bound is not None and (
                type(self.filtered_cartesian_bound) is not int or self.filtered_cartesian_bound < 0):
            raise ValueError("filtered Cartesian bound must be an exact nonnegative integer")


def load_official_features(path: str | Path, bins: int = 40) -> list[Example]:
    """Read a features<B>.pkl produced by the authors' setup/features_generate.py.

    The legacy format uses Python pickle. Only open a file you generated or trust.
    """
    if bins < 1:
        raise ValueError("bins must be positive")
    with open(path, "rb") as stream:
        dataset = pickle.load(stream)
    fields = ("data_features", "true_cards", "pg_est_cards", "n_join_cols",
              "n_fanouts", "n_tables", "n_filter_cols")
    if not isinstance(dataset, dict) or not all(field in dataset for field in fields):
        raise ValueError("expected an official PRICE feature dictionary")
    size = len(dataset["data_features"])
    if any(len(dataset[field]) != size for field in fields):
        raise ValueError("inconsistent lengths in feature dictionary")

    examples = []
    for index, groups in enumerate(dataset["data_features"]):
        if len(groups) != 4:
            raise ValueError(f"expected four feature groups in example {index}")
        matrices = []
        for group, name, width in zip(groups, fields[3:], (bins, bins, 4, bins + 3)):
            count = int(dataset[name][index])
            if group is None:
                group = []
            tensor = torch.as_tensor(group, dtype=torch.float32)
            if count < 0 or tensor.numel() != count * width:
                raise ValueError(f"inconsistent {name} or bin count in example {index}")
            matrices.append(tensor.reshape(count, width))
        examples.append(Example(tuple(matrices), float(dataset["pg_est_cards"][index]),
                                float(dataset["true_cards"][index])))
    return examples


def collate(examples: Sequence[Example], bins: int):
    """Build CPU model inputs. A 1 in the joint token mask means valid."""
    padded = []
    masks = [torch.ones(len(examples), 1, dtype=torch.bool)]
    for index, width in enumerate((bins, bins, 4, bins + 3)):
        matrices = []
        for example in examples:
            matrix = torch.as_tensor(example.features[index], dtype=torch.float32)
            if matrix.ndim == 1 and matrix.numel() == 0:
                matrix = matrix.reshape(0, width)
            if matrix.ndim != 2 or matrix.shape[1] != width:
                raise ValueError(f"feature group {index} must have shape (tokens, {width})")
            if index == 2 and matrix.shape[0] == 0:
                raise ValueError("each query must include at least one table")
            matrices.append(matrix)
        # Pad before concatenating groups, leaving table-size padding at zero.
        group = pad_sequence(matrices, batch_first=True)
        lengths = torch.tensor([matrix.size(0) for matrix in matrices])
        masks.append(torch.arange(group.size(1)).unsqueeze(0) < lengths.unsqueeze(1))
        padded.append(group)
    estimates = torch.tensor([row.pg_estimate for row in examples], dtype=torch.float32)
    return (*padded, torch.cat(masks, dim=1), estimates)


def true_cards(examples: Sequence[Example]) -> list[float]:
    if any(row.cardinality is None for row in examples):
        raise ValueError("a true cardinality is required for each training or evaluation query")
    return [float(row.cardinality) for row in examples]
