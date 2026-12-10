"""Forward-only capability-tiered adapter interface for WSP-Card Universal."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any, TypedDict

import numpy as np
import torch
from torch import Tensor, nn


class CapabilityTier(str, Enum):
    """Architectural editability tiers for model-agnostic routing."""

    TIER1_E2E_WHITEBOX = "TIER1_E2E_WHITEBOX"
    TIER2_DECOUPLED = "TIER2_DECOUPLED"  # Reserved enum slot (not edited internally in V-Universal)
    TIER3_BLACKBOX = "TIER3_BLACKBOX"


class LayerCapture(TypedDict):
    input: Tensor | None
    output: Tensor
    valid_mask: Tensor


class BaseCardAdapter(ABC):
    @abstractmethod
    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        """Return the named linear layers open to weight edits (empty for Tier-3 blackbox)."""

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

    def capability_tier(self) -> CapabilityTier:
        """Declare architectural capability tier for the Universal Causal Router."""
        return (
            CapabilityTier.TIER1_E2E_WHITEBOX
            if self.get_surgical_targets()
            else CapabilityTier.TIER3_BLACKBOX
        )

    def predict_cardinalities(self, batch: Sequence) -> np.ndarray:
        """Predict positive scalar cardinalities (default decodes ``forward_with_hooks``)."""
        log_cards, _ = self.forward_with_hooks(batch, ())
        return np.maximum(1.0, np.exp(np.asarray(log_cards, dtype=np.float64)))

    def forward_with_oracle_table_dist(
        self,
        batch: Sequence,
        table_name: str,
        true_table_dist: Any,
    ) -> np.ndarray | None:
        """Optional read-only diagnostic hook for Tier-3 decoupled models (e.g. DistJoin).

        Replaces a single table's estimated distribution with its exact ground-truth
        distribution during read-only forward evaluation to decompose single-table
        estimation bias vs cross-table conditional independence failure.
        """
        return None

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

    @torch.no_grad()
    def tail_forward_from_layer(
        self,
        layer_name: str,
        layer_output: Tensor,
        *,
        target_layer: str | None = None,
    ) -> Tensor | None:
        """Optional exact post-layer forward pass bypassing frozen upstream encoders.

        Returns ``shape (B,)`` float64 scores matching either ``forward_with_hooks`` log
        cardinalities (when ``target_layer is None``) or ``target_layer`` scalar output
        ``output[:, 0]`` (when ``target_layer`` is given), or ``None`` when downstream
        computation depends on skip connections or upstream context.
        """
        return None

    @torch.no_grad()
    def forward_from_layer_input(
        self,
        first_layer: str,
        first_input: Tensor,
        capture_layers: Sequence[str] = (),
    ) -> tuple[np.ndarray, dict[str, LayerCapture]] | None:
        """Optional exact suffix forward pass starting from cached ``first_layer`` inputs.

        Returns ``(log_cardinalities, captures)`` matching ``forward_with_hooks`` whenever
        the sub-graph from ``first_layer`` to output is self-contained (no external skip
        inputs), or ``None`` to fall back cleanly to full ``forward_with_hooks``.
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


class BlackboxCardAdapter(BaseCardAdapter):
    """Base adapter for ``TIER3_BLACKBOX`` / decoupled estimators routed directly to Track B."""

    def capability_tier(self) -> CapabilityTier:
        return CapabilityTier.TIER3_BLACKBOX

    def get_surgical_targets(self) -> dict[str, nn.Linear]:
        return {}

    def get_patchable_bottlenecks(self) -> list[str]:
        return []

    @abstractmethod
    def predict_cardinalities(self, batch: Sequence) -> np.ndarray:
        """Return nonnegative estimated cardinalities for each query in ``batch``."""

    def forward_with_hooks(
        self,
        batch: Sequence,
        capture_layers: Sequence[str],
        hook_fns: Mapping[str, Callable[[Tensor], Tensor]] | None = None,
    ) -> tuple[np.ndarray, dict[str, LayerCapture]]:
        if capture_layers or hook_fns:
            raise NotImplementedError("TIER3_BLACKBOX adapters do not expose internal weight/layer hooks")
        cards = np.asarray(self.predict_cardinalities(batch), dtype=np.float64)
        return np.log(np.maximum(1.0, cards)), {}

    def apply_delta(self, layer_name: str, delta_W: Tensor) -> None:
        raise NotImplementedError("TIER3_BLACKBOX adapters route strictly to Track B without weight edits")

    def rollback(self) -> None:
        return None
