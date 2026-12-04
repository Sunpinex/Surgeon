"""Forward-only adapter interface for weight-space surgery."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TypedDict

import numpy as np
from torch import Tensor, nn


class LayerCapture(TypedDict):
    input: Tensor | None
    output: Tensor
    valid_mask: Tensor


class BaseCardAdapter(ABC):
    @abstractmethod
    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        """Return the named linear layers open to weight edits."""

    @abstractmethod
    def get_patchable_bottlenecks(self) -> list[str]:
        """Return fixed-dimension activations available to causal probes."""

    @abstractmethod
    def forward_with_hooks(
        self,
        batch: Sequence,
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        """Return WSP log cardinalities and selected forward activations."""

    @abstractmethod
    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        """Merge a static delta into an in-memory weight."""

    @abstractmethod
    def rollback(self) -> None:
        """Restore every edited weight to the clean snapshot."""
