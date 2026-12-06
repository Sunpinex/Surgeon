"""WSP-Card: Zero-backprop pre-fusion weight-space surgery for cardinality estimators.

Primary deterministic mainline exports:
- Forward-only adapters (``BaseCardAdapter``, ``PRICEAdapter``, ``MSCNAdapter``)
- Three-tier honest diagnostic gate (``DiagnosticConfig``, ``WorkloadDiagnosisResult``,
  ``diagnose_workload``)
- Pre-fusion high-dimensional soft-nullspace sequential surgery
  (``PreFusionStageConfig``, ``default_price_stages``, ``default_mscn_stages``,
  ``fit_pre_fusion_stage``, ``fit_pre_fusion_sequential``, ``save_lowrank_patch``,
  ``load_lowrank_patch``)
- Unified closed-form pipeline entrypoint (``WSPCardPipelineConfig``, ``WSPCardResult``,
  ``JudgeVerdict``, ``run_wsp_card_pipeline``)

Optional exploratory LLM agent baselines live separately under ``wsp_card.agent`` and
are intentionally decoupled from the top-level package imports.
"""

from wsp_card.adapters import (
    ALECE,
    ALECEAdapter,
    ALECEConfig,
    ALECEExample,
    ALECEFeatures,
    BaseCardAdapter,
    MSCNAdapter,
    PRICEAdapter,
)
from wsp_card.core.pre_fusion_surgery import (
    DEFAULT_HEAD_LAYER,
    MAX_PATCH_BYTES,
    InsufficientFitError,
    PreFusionStageConfig,
    RouteAndUnfoldConfig,
    capture_layer_state,
    compute_plan_critical_weights,
    default_alece_stages,
    default_mscn_stages,
    default_price_plan_critical_stages,
    default_price_route_and_unfold_config,
    default_price_stages,
    default_stages_for_adapter,
    factorize_lowrank_patch,
    fit_pre_fusion_sequential,
    fit_pre_fusion_stage,
    fit_route_and_unfold,
    golden_uncentered_covariance,
    load_lowrank_patch,
    reconstruct_lowrank_deltas,
    save_lowrank_patch,
    summarize_subgraph_pathology,
)
from wsp_card.pipeline import (
    DiagnosticConfig,
    JudgeCallback,
    JudgeVerdict,
    WorkloadDiagnosisResult,
    WSPCardPipelineConfig,
    WSPCardResult,
    diagnose_workload,
    run_wsp_card_pipeline,
)

__all__ = [
    "ALECE",
    "ALECEAdapter",
    "ALECEConfig",
    "ALECEExample",
    "ALECEFeatures",
    "BaseCardAdapter",
    "DEFAULT_HEAD_LAYER",
    "DiagnosticConfig",
    "InsufficientFitError",
    "JudgeCallback",
    "JudgeVerdict",
    "MAX_PATCH_BYTES",
    "MSCNAdapter",
    "PRICEAdapter",
    "PreFusionStageConfig",
    "RouteAndUnfoldConfig",
    "WSPCardPipelineConfig",
    "WSPCardResult",
    "WorkloadDiagnosisResult",
    "capture_layer_state",
    "compute_plan_critical_weights",
    "default_alece_stages",
    "default_mscn_stages",
    "default_price_plan_critical_stages",
    "default_price_route_and_unfold_config",
    "default_price_stages",
    "default_stages_for_adapter",
    "diagnose_workload",
    "factorize_lowrank_patch",
    "fit_pre_fusion_sequential",
    "fit_pre_fusion_stage",
    "fit_route_and_unfold",
    "golden_uncentered_covariance",
    "load_lowrank_patch",
    "reconstruct_lowrank_deltas",
    "run_wsp_card_pipeline",
    "save_lowrank_patch",
    "summarize_subgraph_pathology",
]
