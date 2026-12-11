"""Unified zero-backprop closed-form mainline pipeline for WSP-Card.

This module is the primary deterministic entrypoint for WSP-Card:
1. Three-tier honest diagnostic gate (active-dimension collision check, OOF linear
   editability + clean-anchor drift, and causal shared-shift restoration).
2. Pre-fusion high-dimensional soft-nullspace multi-layer sequential surgery
   (two-sided finite-difference curvature filtering + uncentered depth-matched
   Golden covariance nullspace projection + closed-form KV weight injection).
3. Compact static low-rank patch serialization (< 500 KB, zero inference latency
   overhead) with optional external judge verification and exact rollback on rejection.

The mainline runs strictly under ``@torch.no_grad()`` and has zero dependency on
``wsp_card.agent`` (cloud LLM baselines remain isolated as optional comparison tools).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from wsp_card.adapters.base import BaseCardAdapter
from wsp_card.core.honest_boundary import (
    CleanPair,
    ClusterDiagnosis,
    diagnose_clusters_v2,
)
from wsp_card.core.pre_fusion_surgery import (
    DEFAULT_HEAD_LAYER,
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
    fit_route_and_unfold,
    reconstruct_lowrank_deltas,
    summarize_subgraph_pathology,
)


@dataclass(frozen=True)
class DiagnosticConfig:
    """Configuration for the three-tier honest diagnostic gate."""

    candidate_layers: tuple[str, ...] | None = None
    causal_layers: tuple[str, ...] | None = None
    run_tree_probe: bool = False
    min_control_coverage: float = 0.80
    min_directional_coherence: float = 0.15
    min_linear_recovery: float = 0.15
    max_clean_anchor_drift: float = 0.35
    allow_intermediate_probe: bool = True
    batch_size: int = 128


@dataclass(frozen=True)
class WorkloadDiagnosisResult:
    """Structured outcome of the three-tier honest diagnostic gate."""

    approved: bool
    approved_clusters: tuple[str, ...]
    rejected_clusters: tuple[str, ...]
    recommended_layers: tuple[str, ...]
    collision_uids: tuple[str, ...]
    excluded_uids: tuple[str, ...]
    cluster_diagnoses: tuple[ClusterDiagnosis, ...] = field(repr=False)
    refusal_report: dict[str, Any] | None = None

    def as_report(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "approved_clusters": list(self.approved_clusters),
            "rejected_clusters": list(self.rejected_clusters),
            "recommended_layers": list(self.recommended_layers),
            "collision_count": len(self.collision_uids),
            "excluded_count": len(self.excluded_uids),
            "clusters": [diag.as_report() for diag in self.cluster_diagnoses],
            "refusal_report": self.refusal_report,
        }


class PipelineState(str, Enum):
    """Strict verification lifecycle states for WSP-Card patches.

    Omitting ``judge_fn`` produces ``LOCAL_PATCH_READY`` and never marks a patch
    as formally verified (``VAL_JUDGE_PASSED`` or ``HOLDOUT_VERIFIED``).
    """

    LOCAL_PATCH_READY = "LOCAL_PATCH_READY"
    VAL_JUDGE_PASSED = "VAL_JUDGE_PASSED"
    HOLDOUT_VERIFIED = "HOLDOUT_VERIFIED"
    REFUSED = "refused"
    INSUFFICIENT_FIT = "insufficient_fit"
    JUDGE_REJECTED = "judge_rejected"


@dataclass(frozen=True)
class JudgeVerdict:
    """Outcome returned by an external judge callback (e.g., 4-gate PG EXPLAIN judge)."""

    passed: bool
    summary: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    scope: str = "val_judge"  # "val_judge" | "holdout"


@dataclass(frozen=True)
class RiskAcceptanceGate:
    """Synchronized Step-5 PostgreSQL EXPLAIN acceptance gate parameterized by risk profile.

    Enforces matching Golden regression-rate and median Q-error drift tolerances across
    ``strict`` (0% Golden regressions, r50 <= 1.01), ``balanced`` (<= 1% Golden regressions,
    r50 <= 1.03), and ``aggressive`` (<= 3% Golden regressions, r50 <= 1.06).
    """

    risk_profile: str = "strict"
    max_golden_regression_rate: float = 0.0
    max_golden_q50_ratio: float = 1.01
    require_nonpositive_cost_change: bool = False

    def evaluate(
        self,
        *,
        golden_same_regressions: int,
        golden_same_total: int,
        golden_q50_ratio: float,
        golden_cross_regressions: int = 0,
        golden_cross_total: int = 0,
        total_cost_change_pct: float | None = None,
        scope: str = "val_judge",
    ) -> JudgeVerdict:
        same_rate = (
            float(golden_same_regressions) / float(golden_same_total)
            if golden_same_total > 0
            else 0.0
        )
        cross_rate = (
            float(golden_cross_regressions) / float(golden_cross_total)
            if golden_cross_total > 0
            else 0.0
        )
        failures: list[str] = []
        if same_rate > self.max_golden_regression_rate + 1e-12:
            failures.append(
                f"same_golden_reg_rate={same_rate:.4f}>{self.max_golden_regression_rate:.4f}"
            )
        if golden_cross_total > 0 and cross_rate > self.max_golden_regression_rate + 1e-12:
            failures.append(
                f"cross_golden_reg_rate={cross_rate:.4f}>{self.max_golden_regression_rate:.4f}"
            )
        if float(golden_q50_ratio) > self.max_golden_q50_ratio + 1e-12:
            failures.append(
                f"golden_q50_ratio={float(golden_q50_ratio):.4f}>{self.max_golden_q50_ratio:.4f}"
            )
        if (
            self.require_nonpositive_cost_change
            and total_cost_change_pct is not None
            and float(total_cost_change_pct) > 0.0
        ):
            failures.append(f"total_cost_change_pct={float(total_cost_change_pct):.4f}>0.0")
        passed = len(failures) == 0
        summary = {
            "risk_profile": self.risk_profile,
            "same_golden_regressions": int(golden_same_regressions),
            "same_golden_total": int(golden_same_total),
            "same_golden_reg_rate": round(same_rate, 5),
            "cross_golden_regressions": int(golden_cross_regressions),
            "cross_golden_total": int(golden_cross_total),
            "cross_golden_reg_rate": round(cross_rate, 5),
            "golden_q50_ratio": round(float(golden_q50_ratio), 5),
            "max_golden_regression_rate": float(self.max_golden_regression_rate),
            "max_golden_q50_ratio": float(self.max_golden_q50_ratio),
            "total_cost_change_pct": total_cost_change_pct,
        }
        return JudgeVerdict(
            passed=passed,
            summary=summary,
            reason="" if passed else "; ".join(failures),
            scope=scope,
        )


def acceptance_gate_for_risk_profile(
    profile: str = "strict",
    *,
    require_nonpositive_cost_change: bool = False,
) -> RiskAcceptanceGate:
    """Return the Step-5 acceptance gate synchronized with ``AutoCalibrateConfig.for_risk_profile``."""
    key = str(profile).strip().lower()
    if key == "strict":
        return RiskAcceptanceGate(
            risk_profile="strict",
            max_golden_regression_rate=0.0,
            max_golden_q50_ratio=1.01,
            require_nonpositive_cost_change=require_nonpositive_cost_change,
        )
    if key == "balanced":
        return RiskAcceptanceGate(
            risk_profile="balanced",
            max_golden_regression_rate=0.01,
            max_golden_q50_ratio=1.03,
            require_nonpositive_cost_change=require_nonpositive_cost_change,
        )
    if key == "aggressive":
        return RiskAcceptanceGate(
            risk_profile="aggressive",
            max_golden_regression_rate=0.03,
            max_golden_q50_ratio=1.06,
            require_nonpositive_cost_change=require_nonpositive_cost_change,
        )
    raise ValueError(f"Unsupported risk profile {profile!r}; expected 'strict', 'balanced', or 'aggressive'")


JudgeCallback = Callable[[BaseCardAdapter, int], JudgeVerdict | Mapping[str, Any]]


@dataclass(frozen=True)
class WSPCardPipelineConfig:
    """End-to-end configuration for deterministic zero-backprop WSP-Card surgery."""

    stage_configs: tuple[PreFusionStageConfig, ...] | None = None
    use_plan_critical_preset: bool = False
    diagnostic: DiagnosticConfig = field(default_factory=DiagnosticConfig)
    head_layer: str | None = None
    golden_extra_weights: float = 1.0
    max_patch_rank: int = 16
    batch_size: int = 128
    apply_on_commit: bool = True


@dataclass(frozen=True)
class WSPCardResult:
    """Structured result of ``run_wsp_card_pipeline``."""

    status: str
    diagnosis: WorkloadDiagnosisResult
    deltas: dict[str, Tensor] = field(repr=False)
    stage_metas: tuple[dict[str, Any], ...] = ()
    patch_bytes: int = 0
    patch_sha256: str | None = None
    patch_ranks: dict[str, int] = field(default_factory=dict)
    patch_path: str | None = None
    judge_report: dict[str, Any] | None = None
    refusal_report: dict[str, Any] | None = None

    @property
    def is_formally_verified(self) -> bool:
        return self.status in (PipelineState.VAL_JUDGE_PASSED.value, PipelineState.HOLDOUT_VERIFIED.value)

    def as_summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "is_formally_verified": self.is_formally_verified,
            "patch_bytes": self.patch_bytes,
            "patch_sha256": self.patch_sha256,
            "patch_ranks": dict(self.patch_ranks),
            "patch_path": self.patch_path,
            "layers": sorted(self.deltas.keys()),
            "diagnosis": self.diagnosis.as_report(),
            "judge_report": self.judge_report,
            "refusal_report": self.refusal_report,
        }


def _batches(items: Sequence, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def _infer_head_layer(adapter: BaseCardAdapter, explicit: str | None = None) -> str:
    targets = adapter.get_surgical_targets()
    if explicit is not None:
        if explicit not in targets:
            raise ValueError(f"head_layer {explicit!r} is not exposed by adapter")
        return explicit
    return adapter.default_head_layer()


def _infer_candidate_layers(
    adapter: BaseCardAdapter,
    explicit: tuple[str, ...] | None,
) -> tuple[str, ...]:
    targets = adapter.get_surgical_targets()
    if explicit is not None:
        missing = [name for name in explicit if name not in targets]
        if missing:
            raise ValueError(f"diagnostic candidate layers not exposed by adapter: {missing}")
        return tuple(dict.fromkeys(explicit))
    layers = tuple(name for name in adapter.default_diagnostic_layers() if name in targets)
    return layers if layers else tuple(targets.keys())


def _infer_causal_layers(
    adapter: BaseCardAdapter,
    head_layer: str,
    explicit: tuple[str, ...] | None,
) -> tuple[str, ...]:
    valid = set(adapter.get_surgical_targets()) | set(adapter.get_patchable_bottlenecks())
    if explicit is not None:
        missing = [name for name in explicit if name not in valid]
        if missing:
            raise ValueError(f"causal layers not exposed by adapter: {missing}")
        return tuple(dict.fromkeys(explicit))
    return tuple(dict.fromkeys((*adapter.get_patchable_bottlenecks(), head_layer)))


def _resolve_stage_configs(
    adapter: BaseCardAdapter,
    config: WSPCardPipelineConfig,
) -> tuple[PreFusionStageConfig, ...]:
    targets = adapter.get_surgical_targets()
    if config.stage_configs is not None:
        stages = tuple(config.stage_configs)
        if not stages:
            raise ValueError("stage_configs cannot be empty")
        missing = [cfg.layer for cfg in stages if cfg.layer not in targets]
        if missing:
            raise ValueError(f"stage target layers not exposed by adapter: {missing}")
        return stages
    stages = default_stages_for_adapter(adapter, plan_critical=config.use_plan_critical_preset)
    missing = [cfg.layer for cfg in stages if cfg.layer not in targets]
    if missing:
        raise ValueError(f"default stage target layers not exposed by adapter: {missing}")
    return stages


def _cluster_membership(records: Sequence, log_preds: np.ndarray) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    for rec, pred in zip(records, log_preds, strict=True):
        err = float(pred) - float(rec.true_log_card)
        if abs(err) > 2.0:
            sign = "over_est" if err > 0 else "under_est"
            depth = "join3orless" if rec.num_joins <= 3 else "join4plus"
            clusters.setdefault(f"{sign}_{depth}", []).append(rec.uid)
    return clusters


def _build_refusal_report(diagnoses: Sequence[ClusterDiagnosis]) -> dict[str, Any]:
    if not diagnoses:
        return {
            "status": "refused",
            "reason_codes": ["NO_HIGH_ERROR_CLUSTERS"],
            "clusters": [],
            "actionable_recommendations": [
                "当前支持集未检测到绝对对数误差大于 2.0 的高误差子簇，保持原有权重不变。"
            ],
        }
    reports = [diag.as_report() for diag in diagnoses]
    reason_codes = list(dict.fromkeys(rep["reason_code"] for rep in reports))
    recommendations = list(dict.fromkeys(rep["actionable_recommendation"] for rep in reports))
    return {
        "status": "refused",
        "reason_codes": reason_codes,
        "clusters": reports,
        "actionable_recommendations": recommendations,
    }


def _parse_judge_verdict(raw: JudgeVerdict | Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    if isinstance(raw, JudgeVerdict):
        return bool(raw.passed), {
            "passed": bool(raw.passed),
            "reason": raw.reason,
            "summary": dict(raw.summary),
        }
    if isinstance(raw, Mapping) and "passed" in raw:
        return bool(raw["passed"]), dict(raw)
    raise TypeError("judge_fn must return a JudgeVerdict or a mapping containing a boolean 'passed' key")


@torch.no_grad()
def diagnose_workload(
    adapter: BaseCardAdapter,
    support_rows: Sequence,
    config: DiagnosticConfig = DiagnosticConfig(),
    *,
    head_layer: str | None = None,
    probe_result: dict | None = None,
    sources_by_uid: Mapping[str, Iterable[str]] | None = None,
) -> WorkloadDiagnosisResult:
    """Run the three-tier honest diagnostic gate via forward-only adapter hooks."""
    if not support_rows:
        raise ValueError("support_rows must contain at least one support subquery")
    resolved_head = _infer_head_layer(adapter, head_layer)
    candidate_layers = _infer_candidate_layers(adapter, config.candidate_layers)
    causal_layers = _infer_causal_layers(adapter, resolved_head, config.causal_layers)
    capture_layers = tuple(dict.fromkeys((*candidate_layers, *causal_layers)))

    records = [row.record for row in support_rows]
    examples = [row.example for row in support_rows]
    uids = [rec.uid for rec in records]
    uid_to_idx = {uid: idx for idx, uid in enumerate(uids)}

    layouts_raw = [getattr(row, "layout", None) for row in support_rows]
    layouts = (
        dict(zip(uids, layouts_raw, strict=True))
        if all(isinstance(layout, str) and layout for layout in layouts_raw)
        else None
    )

    state = capture_layer_state(
        adapter,
        examples,
        capture_layers,
        head_layer=resolved_head,
        batch_size=config.batch_size,
    )
    log_preds = state["_log_pred"]
    predicted_log_by_uid = {uid: float(val) for uid, val in zip(uids, log_preds, strict=True)}

    activations_by_layer = {
        layer: dict(zip(uids, state[layer]["output"], strict=True))
        for layer in candidate_layers
    }
    layer_inputs_by_layer = {
        layer: dict(zip(uids, state[layer]["input"], strict=True))
        for layer in candidate_layers
        if state[layer]["input"] is not None
    }

    def restore_shared_shift(layer_name: str, pairs: tuple[CleanPair, ...]) -> list[float]:
        bad_idx = [uid_to_idx[pair.bad_uid] for pair in pairs]
        cln_idx = [uid_to_idx[pair.clean_uid] for pair in pairs]
        layer_out = state[layer_name]["output"].double()
        shift = (layer_out[bad_idx] - layer_out[cln_idx]).mean(dim=0, keepdim=True)
        preds: list[float] = []
        for part in _batches(pairs, config.batch_size):
            bad_examples = [examples[uid_to_idx[pair.bad_uid]] for pair in part]

            def shift_hook(values: Tensor, s=shift):
                if values.ndim == 3:
                    patched = values.clone()
                    patched[:, 0] = patched[:, 0] - s.to(values)
                    return patched
                return values - s.to(values)

            out, _ = adapter.forward_with_hooks(bad_examples, (), {layer_name: shift_hook})
            preds.extend(np.maximum(0.0, out).tolist())
        return preds

    diagnoses = diagnose_clusters_v2(
        records,
        predicted_log_by_uid,
        activations_by_layer,
        layer_inputs_by_layer=layer_inputs_by_layer or None,
        alignment_layout_by_uid=layouts,
        sources_by_uid=sources_by_uid,
        probe_result=probe_result,
        run_tree_probe=config.run_tree_probe,
        min_control_coverage=config.min_control_coverage,
        min_directional_coherence=config.min_directional_coherence,
        min_linear_recovery=config.min_linear_recovery,
        max_clean_anchor_drift=config.max_clean_anchor_drift,
        shared_shift_layers=causal_layers,
        restore_shared_shift=restore_shared_shift,
        allow_intermediate_probe=config.allow_intermediate_probe,
    )

    approved_clusters = tuple(diag.cluster_id for diag in diagnoses if diag.decision == "GO")
    rejected_clusters = tuple(diag.cluster_id for diag in diagnoses if diag.decision != "GO")

    recommended_layers_acc: list[str] = []
    collision_uids_acc: set[str] = set()
    members_by_cluster = _cluster_membership(records, log_preds)
    excluded_uids_acc: set[str] = set()

    for diag in diagnoses:
        collision_uids_acc.update(diag.collision_uids)
        excluded_uids_acc.update(diag.collision_uids)
        if diag.decision == "GO":
            for layer in diag.evidence.get("recommended_layers", ()):
                if layer not in recommended_layers_acc:
                    recommended_layers_acc.append(layer)
        elif diag.reason_code == "INPUT_FEATURE_BLINDSPOT":
            excluded_uids_acc.update(members_by_cluster.get(diag.cluster_id, ()))

    approved = len(approved_clusters) > 0
    refusal_report = None if approved else _build_refusal_report(diagnoses)
    return WorkloadDiagnosisResult(
        approved=approved,
        approved_clusters=approved_clusters,
        rejected_clusters=rejected_clusters,
        recommended_layers=tuple(recommended_layers_acc),
        collision_uids=tuple(sorted(collision_uids_acc)),
        excluded_uids=tuple(sorted(excluded_uids_acc)),
        cluster_diagnoses=diagnoses,
        refusal_report=refusal_report,
    )


@torch.no_grad()
def run_wsp_card_pipeline(
    adapter: BaseCardAdapter,
    support_rows: Sequence,
    golden_examples: Sequence,
    golden_occurrences: Sequence[float | int],
    config: WSPCardPipelineConfig = WSPCardPipelineConfig(),
    *,
    judge_fn: JudgeCallback | None = None,
    judge_scope: str = "val_judge",
    patch_output_path: str | Path | None = None,
    probe_result: dict | None = None,
    sources_by_uid: Mapping[str, Iterable[str]] | None = None,
) -> WSPCardResult:
    """Execute the full deterministic zero-backprop WSP-Card mainline pipeline.

    Stages:
    1. Run the three-tier honest diagnostic gate. If no cluster is approved, return
       ``status="refused"`` with ``patch_bytes=0`` and bit-for-bit untouched weights.
    2. Exclude colliding / blindspot UIDs from surgical fitting while keeping clean
       anchors intact, then fit sequential pre-fusion soft-nullspace deltas.
    3. Factorize deltas into a compact float32 static low-rank patch (< 500 KB),
       reconstruct exact deployed deltas, and apply them to ``adapter``.
    4. If ``judge_fn`` is provided, verify the patched adapter. On judge rejection,
       roll back ``adapter`` bit-for-bit and return ``status="judge_rejected"``.
    5. On commit, optionally write the verified low-rank patch to ``patch_output_path``.
    """
    resolved_head = _infer_head_layer(adapter, config.head_layer)
    stage_configs = _resolve_stage_configs(adapter, config)

    diagnosis = diagnose_workload(
        adapter,
        support_rows,
        config.diagnostic,
        head_layer=resolved_head,
        probe_result=probe_result,
        sources_by_uid=sources_by_uid,
    )
    if not diagnosis.approved:
        return WSPCardResult(
            status="refused",
            diagnosis=diagnosis,
            deltas={},
            stage_metas=(),
            patch_bytes=0,
            refusal_report=diagnosis.refusal_report,
        )

    excluded = set(diagnosis.excluded_uids)
    eligible_rows = [row for row in support_rows if row.record.uid not in excluded]
    if not eligible_rows:
        report = {
            "status": "refused",
            "reason_codes": ["NO_ELIGIBLE_SUPPORT_ROWS"],
            "clusters": [diag.as_report() for diag in diagnosis.cluster_diagnoses],
            "actionable_recommendations": [
                "排除碰撞样本后无剩余可编辑支持集样本，保持原有权重不变。"
            ],
        }
        return WSPCardResult(
            status="insufficient_fit",
            diagnosis=diagnosis,
            deltas={},
            stage_metas=(),
            patch_bytes=0,
            refusal_report=report,
        )

    try:
        raw_deltas, stage_metas = fit_pre_fusion_sequential(
            adapter,
            eligible_rows,
            golden_examples,
            golden_occurrences,
            stage_configs,
            head_layer=resolved_head,
            batch_size=config.batch_size,
            golden_extra_weights=config.golden_extra_weights,
        )
    except InsufficientFitError as exc:
        adapter.rollback()
        report = {
            "status": "refused",
            "reason_codes": ["INSUFFICIENT_SURGICAL_EVIDENCE"],
            "detail": str(exc),
            "clusters": [diag.as_report() for diag in diagnosis.cluster_diagnoses],
            "actionable_recommendations": [
                "当前过滤后的高误差样本不足以构造稳定的曲率过滤闭式补丁，保持原有权重不变。"
            ],
        }
        return WSPCardResult(
            status="insufficient_fit",
            diagnosis=diagnosis,
            deltas={},
            stage_metas=(),
            patch_bytes=0,
            refusal_report=report,
        )

    payload, raw_bytes = factorize_lowrank_patch(raw_deltas, max_rank=config.max_patch_rank)
    deployed_deltas = reconstruct_lowrank_deltas(payload)
    patch_bytes = len(raw_bytes)
    patch_sha256 = sha256(raw_bytes).hexdigest()
    patch_ranks = {name: int(spec["rank"]) for name, spec in payload["layers"].items()}

    if judge_scope not in ("val_judge", "holdout"):
        raise ValueError("judge_scope must be 'val_judge' or 'holdout'")
    judge_report: dict[str, Any] | None = None
    final_status = PipelineState.LOCAL_PATCH_READY.value
    try:
        for layer_name, delta in deployed_deltas.items():
            adapter.apply_delta(layer_name, delta)
        if judge_fn is not None:
            raw_verdict = judge_fn(adapter, patch_bytes)
            passed, judge_report = _parse_judge_verdict(raw_verdict)
            if not passed:
                adapter.rollback()
                return WSPCardResult(
                    status=PipelineState.JUDGE_REJECTED.value,
                    diagnosis=diagnosis,
                    deltas=deployed_deltas,
                    stage_metas=tuple(stage_metas),
                    patch_bytes=patch_bytes,
                    patch_sha256=patch_sha256,
                    patch_ranks=patch_ranks,
                    judge_report=judge_report,
                )
            resolved_scope = raw_verdict.scope if isinstance(raw_verdict, JudgeVerdict) else judge_scope
            if resolved_scope == "holdout" or judge_scope == "holdout":
                final_status = PipelineState.HOLDOUT_VERIFIED.value
            else:
                final_status = PipelineState.VAL_JUDGE_PASSED.value
    except Exception:
        adapter.rollback()
        raise

    saved_path: str | None = None
    if patch_output_path is not None:
        destination = Path(patch_output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw_bytes)
        saved_path = str(destination)

    if not config.apply_on_commit:
        adapter.rollback()

    return WSPCardResult(
        status=final_status,
        diagnosis=diagnosis,
        deltas=deployed_deltas,
        stage_metas=tuple(stage_metas),
        patch_bytes=patch_bytes,
        patch_sha256=patch_sha256,
        patch_ranks=patch_ranks,
        patch_path=saved_path,
        judge_report=judge_report,
    )


__all__ = [
    "DiagnosticConfig",
    "JudgeCallback",
    "JudgeVerdict",
    "PipelineState",
    "RiskAcceptanceGate",
    "RouteAndUnfoldConfig",
    "WSPCardPipelineConfig",
    "WSPCardResult",
    "WorkloadDiagnosisResult",
    "acceptance_gate_for_risk_profile",
    "compute_plan_critical_weights",
    "default_price_plan_critical_stages",
    "default_price_route_and_unfold_config",
    "diagnose_workload",
    "fit_route_and_unfold",
    "run_wsp_card_pipeline",
    "summarize_subgraph_pathology",
]
