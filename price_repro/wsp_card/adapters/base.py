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

    def default_head_layer(self) -> str:
        """Return the model's final readout linear layer name for diagnosis & surgery."""
        targets = self.get_surgical_targets()
        if not targets:
            raise ValueError("adapter must expose at least one surgical target layer")
        return list(targets)[-1]

    def default_diagnostic_layers(self) -> tuple[str, ...]:
        """Return candidate linear layers for white-box linear editability checks."""
        return tuple(self.get_surgical_targets().keys())

    def native_readout_target(self, truth_cards: np.ndarray, head_layer: str) -> np.ndarray | None:
        """Optional exact linear-space target for direct analytic readout surgery.

        Return ``None`` when ``head_layer`` feeds a nonlinear readout (e.g., sigmoid
        or Monte Carlo sampling), in which case the engine automatically uses
        two-sided finite-difference probing through ``forward_with_hooks``.
        """
        return None

    def default_surgery_stage_specs(self, *, plan_critical: bool = False) -> tuple[dict, ...]:
        """Return model-agnostic default ``PreFusionStageConfig`` keyword dictionaries.

        Concrete adapters may override this to provide architecture-verified defaults;
        any custom ``BaseCardAdapter`` automatically gets a safe penultimate -> head
        two-stage soft-nullspace schedule without editing the core pipeline.
        """
        targets = self.get_surgical_targets()
        if not targets:
            raise ValueError("adapter must expose at least one surgical target layer")
        names = list(targets.keys())
        head = self.default_head_layer()
        if head not in targets:
            head = names[-1]
        base = {
            "anchor_weight": 5.0,
            "error_threshold": 1.0,
            "clean_threshold": 0.3,
            "residual_clamp": 4.5,
            "use_soft_nullspace": True,
            "depth_matched_c0": True,
            "max_per_sign": 2000,
            "seed": 42,
        }
        if plan_critical:
            base.update({"width_weight_power": 0.5, "tail_weight_beta": 1.0})
        pre_layers = [n for n in names if n != head]
        if pre_layers:
            penult = pre_layers[-1]
            p_mod = targets[penult]
            h_mod = targets[head]
            return (
                {
                    "layer": penult,
                    "rank": max(1, min(16, int(p_mod.weight.shape[0]), int(p_mod.weight.shape[1]))),
                    "lam_rel": 1e-4,
                    "mu_rel": 0.12,
                    **base,
                },
                {
                    "layer": head,
                    "rank": max(1, min(8, int(h_mod.weight.shape[0]), int(h_mod.weight.shape[1]))),
                    "lam_rel": 1e-4,
                    "mu_rel": 0.08,
                    **base,
                },
            )
        h_mod = targets[head]
        return (
            {
                "layer": head,
                "rank": max(1, min(8, int(h_mod.weight.shape[0]), int(h_mod.weight.shape[1]))),
                "lam_rel": 1e-4,
                "mu_rel": 0.10,
                **base,
            },
        )
