"""Universal four-way zero-gradient causal router & agent claim verifier.

Routes any cardinality estimator implementing ``BaseCardAdapter`` through three
zero-gradient diagnostic gates (strictly ``@torch.no_grad()``):

  - **Gate 0 (Plan-Criticality & Width Screening)**: Aggregates support rows by
    ``(width, join_subgraph_sig, filter_cols_sig)``, prioritizes critical join widths
    ``w in {2, 3}`` and optional Joint Oracle Replacement cost leverage, skipping flat
    subgraphs whose join order does not benefit.
  - **Gate 1 (Nonparametric 1-D Probe + Tri-State Dual Witness)**: Leave-One-Parent-Out
    Nadaraya-Watson kernel / adaptive k-NN + closed-form ridge probe on quantile-normalized
    active 1-D features with sample-size guardrail (``< 30`` independent parents ->
    ``INSUFFICIENT_DATA``), plus tri-state dual witness (``COLLIDING`` / ``VERIFIED_CLEAN`` /
    ``LOW_COVERAGE`` using ``|ln(max(y1, 10)) - ln(max(y2, 10))| > 2``).
  - **Gate 2 (Architecture-Aware Causal Attribution)**:
      * ``TIER1_E2E_WHITEBOX`` (PRICE / MSCN / ALECE-PyTorch): strips clean common-mode mean
        before anomaly SVD, checks OOF linear editability -> ``ROUTE_TRACK_A`` or fallback
        ``ROUTE_TRACK_B``.
      * ``TIER3_BLACKBOX`` (DistJoin / PG Native / statistical estimators): skips internal
        weight surgery cleanly -> ``ROUTE_TRACK_B``, optionally running read-only
        ``forward_with_oracle_table_dist()`` to quantify single-table bias vs cross-table
        independence failure.

Also provides ``ClaimVerifier`` to audit agent-reported metrics against ground-truth
sandbox/judge receipts with zero factual exaggeration.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np
import torch

from wsp_card.adapters.base import BaseCardAdapter, CapabilityTier
from wsp_card.core.honest_boundary import (
    evaluate_linear_editability,
    evaluate_nonparametric_1d_probe,
    evaluate_tristate_dual_witness,
    extract_common_mode_stripped_directions,
)
from wsp_card.core.pre_fusion_surgery import capture_layer_state


class RouteDecision(str, Enum):
    ROUTE_TRACK_A = "ROUTE_TRACK_A"
    ROUTE_TRACK_B = "ROUTE_TRACK_B"
    REJECT = "REJECT"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class RouterConfig:
    """Thresholds for the universal four-way zero-gradient causal router."""

    error_threshold: float = 1.5
    min_high_error_count: int = 5
    min_independent_parents: int = 30
    probe_go_threshold: float = 0.45
    probe_reject_threshold: float = 0.25
    probe_max_abs_err: float = 1.0
    witness_radius: float = 0.05
    witness_conflict_gap: float = 2.0
    witness_card_floor: float = 10.0
    witness_min_clean_neighbors: int = 2
    min_linear_recovery: float = 0.15
    max_clean_anchor_drift: float = 0.35
    min_oracle_cost_gain_pct: float = 0.5
    batch_size: int = 128


@dataclass(frozen=True)
class GroupRouteDecision:
    """Routing decision and full diagnostic receipt for one (width, subgraph, filter) group."""

    width: int
    join_subgraph_sig: str
    filter_cols_sig: str
    decision: RouteDecision
    reason_code: str
    capability_tier: str
    n_samples: int
    n_independent_parents: int
    high_error_count: int
    q_p95: float
    q_p99: float
    gate0_plan_leverage: dict[str, Any]
    gate1_probe: dict[str, Any]
    gate1_witness: dict[str, Any]
    gate2_attribution: dict[str, Any]
    recommended_layers: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["decision"] = self.decision.value
        d["recommended_layers"] = list(self.recommended_layers)
        return d


@dataclass(frozen=True)
class WorkloadRouteReport:
    """Aggregate workload-level routing plan produced by ``UniversalCausalRouter``."""

    capability_tier: str
    track_a_groups: tuple[GroupRouteDecision, ...]
    track_b_groups: tuple[GroupRouteDecision, ...]
    rejected_groups: tuple[GroupRouteDecision, ...]
    insufficient_data_groups: tuple[GroupRouteDecision, ...]
    recommended_track_a_layers: tuple[str, ...]
    track_b_signatures: tuple[tuple[str, str], ...]
    oracle_table_decomposition: dict[str, Any] | None = None
    track_b_strategy: str = "exact_signature"
    track_b_strategy_meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "capability_tier": self.capability_tier,
            "counts": {
                "route_track_a": len(self.track_a_groups),
                "route_track_b": len(self.track_b_groups),
                "reject": len(self.rejected_groups),
                "insufficient_data": len(self.insufficient_data_groups),
            },
            "recommended_track_a_layers": list(self.recommended_track_a_layers),
            "track_b_signatures": [list(s) for s in self.track_b_signatures],
            "track_b_strategy": self.track_b_strategy,
            "track_b_strategy_meta": dict(self.track_b_strategy_meta),
            "oracle_table_decomposition": self.oracle_table_decomposition,
            "track_a_groups": [g.as_dict() for g in self.track_a_groups],
            "track_b_groups": [g.as_dict() for g in self.track_b_groups],
            "rejected_groups": [g.as_dict() for g in self.rejected_groups],
            "insufficient_data_groups": [g.as_dict() for g in self.insufficient_data_groups],
        }


def _row_parent_id(row: Any, fallback_idx: int) -> str:
    rec = getattr(row, "record", None)
    if rec is not None:
        rid = getattr(rec, "root_sql_id", None)
        if rid:
            return str(rid)
        uid = getattr(rec, "uid", None)
        if uid:
            return str(uid)
    return f"row_{fallback_idx}"


def _row_width(row: Any) -> int:
    if hasattr(row, "table_count"):
        return int(row.table_count)
    rec = getattr(row, "record", None)
    if rec is not None and hasattr(rec, "num_joins"):
        return int(rec.num_joins) + 1
    return 2


def _row_truth(row: Any) -> float:
    if hasattr(row, "truth"):
        return float(row.truth)
    return float(math.exp(float(row.record.true_log_card)))


class UniversalCausalRouter:
    """Four-way zero-gradient causal router supporting Tier-1 whitebox & Tier-3 blackbox adapters."""

    def __init__(self, config: RouterConfig = RouterConfig()):
        self.config = config

    @torch.no_grad()
    def route_workload(
        self,
        adapter: BaseCardAdapter,
        support_rows: Sequence[Any],
        *,
        joint_oracle_cost_gains: Mapping[tuple[str, str], float] | None = None,
        oracle_table_dists: Mapping[str, Any] | None = None,
        min_width: int = 2,
    ) -> WorkloadRouteReport:
        """Run Gate 0 -> Gate 1 -> Gate 2 across all support subgraph groups."""
        cfg = self.config
        tier = adapter.capability_tier()
        n = len(support_rows)
        if n == 0:
            return WorkloadRouteReport(
                capability_tier=tier.value,
                track_a_groups=(),
                track_b_groups=(),
                rejected_groups=(),
                insufficient_data_groups=(),
                recommended_track_a_layers=(),
                track_b_signatures=(),
            )

        examples = [row.example for row in support_rows]
        truths = np.asarray([_row_truth(r) for r in support_rows], dtype=np.float64)
        true_logs = np.log(np.maximum(1.0, truths))
        widths = np.asarray([_row_width(r) for r in support_rows], dtype=np.int64)
        parents = [_row_parent_id(r, i) for i, r in enumerate(support_rows)]

        # Forward pass strictly under @torch.no_grad()
        cand_layers: tuple[str, ...] = ()
        layer_inputs: dict[str, dict[str, np.ndarray]] = {}
        layer_outputs: dict[str, dict[str, np.ndarray]] = {}
        if tier == CapabilityTier.TIER1_E2E_WHITEBOX and adapter.get_surgical_targets():
            cand_layers = tuple(adapter.default_diagnostic_layers())
            head = adapter.default_head_layer()
            state = capture_layer_state(
                adapter, examples, cand_layers, head_layer=head, batch_size=cfg.batch_size
            )
            base_logs = np.asarray(state["_log_pred"], dtype=np.float64)
            for lname in cand_layers:
                if state[lname]["input"] is not None:
                    inp_np = state[lname]["input"].detach().cpu().double().numpy()
                    layer_inputs[lname] = {str(support_rows[i].record.uid): inp_np[i] for i in range(n)}
                out_np = state[lname]["output"].detach().cpu().double().numpy()
                layer_outputs[lname] = {str(support_rows[i].record.uid): out_np[i] for i in range(n)}
        else:
            preds = []
            for s in range(0, n, cfg.batch_size):
                preds.append(np.asarray(adapter.predict_cardinalities(examples[s : s + cfg.batch_size]), dtype=np.float64))
            base_cards = np.concatenate(preds, axis=0)
            base_logs = np.log(np.maximum(1.0, base_cards))

        errors = base_logs - true_logs
        error_by_uid = {str(support_rows[i].record.uid): float(errors[i]) for i in range(n)}
        clean_uids_all = [str(support_rows[i].record.uid) for i in range(n) if abs(errors[i]) < 0.3]
        if len(clean_uids_all) > 2000:
            step_idx = np.linspace(0, len(clean_uids_all) - 1, 2000, dtype=np.int64)
            clean_uids = [clean_uids_all[int(k)] for k in step_idx]
        else:
            clean_uids = clean_uids_all

        # Optional Tier-3 read-only single-table Oracle distribution decomposition (e.g. DistJoin)
        oracle_decomp: dict[str, Any] | None = None
        if oracle_table_dists:
            abs_base = np.abs(errors)
            base_mae = float(np.median(abs_base))
            base_mean_abs = float(np.mean(abs_base))
            base_q99 = float(np.percentile(np.exp(abs_base), 99))
            per_table: dict[str, dict[str, float]] = {}
            for tname, tdist in sorted(oracle_table_dists.items()):
                o_cards = adapter.forward_with_oracle_table_dist(examples, tname, tdist)
                if o_cards is None:
                    continue
                o_logs = np.log(np.maximum(1.0, np.asarray(o_cards, dtype=np.float64)))
                o_err = np.abs(o_logs - true_logs)
                o_mae = float(np.median(o_err))
                o_mean_abs = float(np.mean(o_err))
                o_q99 = float(np.percentile(np.exp(o_err), 99))
                gain = max(0.0, (base_mean_abs - o_mean_abs) / max(1e-9, base_mean_abs))
                per_table[tname] = {
                    "median_abs_log_err": round(o_mae, 4),
                    "mean_abs_log_err": round(o_mean_abs, 4),
                    "q99": round(o_q99, 2),
                    "error_explained_frac": round(gain, 4),
                }
            all_cards = adapter.forward_with_oracle_table_dist(examples, "__ALL__", oracle_table_dists)
            all_table_res = None
            if all_cards is not None:
                a_logs = np.log(np.maximum(1.0, np.asarray(all_cards, dtype=np.float64)))
                a_err = np.abs(a_logs - true_logs)
                a_mae = float(np.median(a_err))
                a_mean_abs = float(np.mean(a_err))
                a_q99 = float(np.percentile(np.exp(a_err), 99))
                single_table_share = float(np.clip((base_mean_abs - a_mean_abs) / max(1e-9, base_mean_abs), 0.0, 1.0))
                cross_table_share = float(np.clip(1.0 - single_table_share, 0.0, 1.0))
                all_table_res = {
                    "median_abs_log_err": round(a_mae, 4),
                    "mean_abs_log_err": round(a_mean_abs, 4),
                    "q99": round(a_q99, 2),
                }
            elif per_table:
                single_table_share = float(np.clip(sum(v["error_explained_frac"] for v in per_table.values()), 0.0, 1.0))
                cross_table_share = float(np.clip(1.0 - single_table_share, 0.0, 1.0))
            if per_table or all_table_res is not None:
                oracle_decomp = {
                    "baseline_median_abs_log_err": round(base_mae, 4),
                    "baseline_mean_abs_log_err": round(base_mean_abs, 4),
                    "baseline_q99": round(base_q99, 2),
                    "all_tables_oracle_replacement": all_table_res,
                    "per_table_oracle_replacement": per_table,
                    "estimated_single_table_bias_share": round(single_table_share, 4),
                    "estimated_cross_table_independence_share": round(cross_table_share, 4),
                }

        # Group by (width, join_subgraph_sig, filter_cols_sig, feat_len) so aligned coordinates
        # are always dimensionally consistent (e.g., 1-bound vs 2-bound predicates on the same column).
        raw_grouped: dict[tuple[int, str, str], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(support_rows):
            if widths[i] < min_width:
                continue
            flen = int(np.asarray(row.record.aligned_feat_vec).size)
            key = (int(widths[i]), str(row.record.join_subgraph_sig), str(row.record.filter_cols_sig))
            raw_grouped[key][flen].append(i)

        grouped: dict[tuple[int, str, str, int], list[int]] = {}
        for (w, sub_sig, flt_sig), by_len in raw_grouped.items():
            for flen, idxs in by_len.items():
                grouped[(w, sub_sig, flt_sig, flen)] = idxs

        track_a: list[GroupRouteDecision] = []
        track_b: list[GroupRouteDecision] = []
        rejected: list[GroupRouteDecision] = []
        insuff: list[GroupRouteDecision] = []
        rec_layers_all: list[str] = []

        # Prioritize bottom-up critical widths (w=2,3 first) and highest tail error
        def _priority(kv):
            (w, _, _, _), idxs = kv
            q99 = float(np.percentile(np.exp(np.abs(errors[idxs])), 99))
            critical = 0 if w in (2, 3) else 1
            return (critical, -q99, w)

        for (w, sub_sig, flt_sig, _flen), idxs in sorted(grouped.items(), key=_priority):
            idx_arr = np.asarray(idxs, dtype=np.int64)
            grp_err = errors[idx_arr]
            high_mask = np.abs(grp_err) > cfg.error_threshold
            high_n = int(high_mask.sum())
            q_vals = np.exp(np.abs(grp_err))
            q95 = float(np.percentile(q_vals, 95))
            q99 = float(np.percentile(q_vals, 99))
            grp_parents = [parents[i] for i in idxs]
            n_parents = len(set(grp_parents))

            # ---- Gate 0: Plan-criticality & Joint Oracle leverage screening ----
            oracle_gain = None if joint_oracle_cost_gains is None else joint_oracle_cost_gains.get((sub_sig, flt_sig))
            gate0 = {
                "width": w,
                "is_critical_join_edge": w in (2, 3),
                "high_error_count": high_n,
                "joint_oracle_cost_gain_pct": oracle_gain,
            }
            if high_n < cfg.min_high_error_count:
                rejected.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.REJECT, reason_code="CLUSTER_NOT_HIGH_ERROR",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe={}, gate1_witness={}, gate2_attribution={},
                    )
                )
                continue
            if oracle_gain is not None and float(oracle_gain) < cfg.min_oracle_cost_gain_pct:
                rejected.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.REJECT, reason_code="LOW_PLAN_LEVERAGE",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe={}, gate1_witness={}, gate2_attribution={},
                    )
                )
                continue

            # ---- Gate 1: Pure zero-gradient nonparametric 1-D probe + tri-state dual witness ----
            feat_mat = np.stack([np.asarray(support_rows[i].record.aligned_feat_vec, dtype=np.float64) for i in idxs])
            probe = evaluate_nonparametric_1d_probe(
                feat_mat,
                true_logs[idx_arr],
                base_logs[idx_arr],
                grp_parents,
                min_independent_parents=cfg.min_independent_parents,
                go_threshold=cfg.probe_go_threshold,
                reject_threshold=cfg.probe_reject_threshold,
                max_abs_err=cfg.probe_max_abs_err,
            )
            witness = evaluate_tristate_dual_witness(
                feat_mat,
                truths[idx_arr],
                grp_parents,
                radius=cfg.witness_radius,
                conflict_log_gap=cfg.witness_conflict_gap,
                min_card_floor=cfg.witness_card_floor,
                min_clean_neighbors=cfg.witness_min_clean_neighbors,
            )
            witness_compact = {k: v for k, v in witness.items() if k != "per_sample_states"}

            if probe["status"] == "INSUFFICIENT_DATA":
                insuff.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.INSUFFICIENT_DATA, reason_code="INSUFFICIENT_DATA",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe=probe, gate1_witness=witness_compact, gate2_attribution={},
                    )
                )
                continue

            # Tier-3 blackbox models always route straight to Track B (never mutate internal weights)
            if tier != CapabilityTier.TIER1_E2E_WHITEBOX:
                track_b.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.ROUTE_TRACK_B,
                        reason_code="TIER3_BLACKBOX_ROUTED_TRACK_B",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe=probe, gate1_witness=witness_compact,
                        gate2_attribution={"skipped_internal_edit": True, "oracle_decomposition_available": oracle_decomp is not None},
                    )
                )
                continue

            if probe["status"] == "INPUT_FEATURE_BLINDSPOT" or witness["state"] == "COLLIDING":
                track_b.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.ROUTE_TRACK_B,
                        reason_code="INPUT_FEATURE_BLINDSPOT",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe=probe, gate1_witness=witness_compact,
                        gate2_attribution={"skipped_internal_edit": True},
                    )
                )
                continue

            # ---- Gate 2 (Tier 1 Whitebox): Common-mode stripped SVD + OOF linear editability ----
            bad_uids = [str(support_rows[int(i)].record.uid) for i in idx_arr[high_mask]]
            lin_eval = evaluate_linear_editability(
                layer_inputs,
                error_by_uid,
                bad_uids,
                clean_uids,
                min_linear_recovery=cfg.min_linear_recovery,
                max_clean_anchor_drift=cfg.max_clean_anchor_drift,
            )
            cm_stats: dict[str, dict[str, float]] = {}
            for lname in cand_layers:
                if lname in layer_outputs and bad_uids:
                    b_mat = np.stack([layer_outputs[lname][u] for u in bad_uids])
                    c_mat = np.stack([layer_outputs[lname][u] for u in clean_uids]) if clean_uids else b_mat
                    cm = extract_common_mode_stripped_directions(b_mat, c_mat, max_rank=5)
                    cm_stats[lname] = {
                        "effective_rank": int(cm["effective_rank"]),
                        "stripped_E5": round(float(cm["E5"]), 4),
                    }

            passed_layers = tuple(
                lname for lname, st in lin_eval.items() if st.get("passed")
            )
            gate2 = {
                "linear_editability": lin_eval,
                "common_mode_stripped_svd": cm_stats,
                "passed_layers": list(passed_layers),
            }
            if passed_layers and probe["status"] in ("IDENTIFIABLE", "BORDERLINE"):
                for lname in passed_layers:
                    if lname not in rec_layers_all:
                        rec_layers_all.append(lname)
                track_a.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.ROUTE_TRACK_A,
                        reason_code="CAUSAL_DIRECTION_CONFIRMED",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe=probe, gate1_witness=witness_compact,
                        gate2_attribution=gate2, recommended_layers=passed_layers,
                    )
                )
            else:
                track_b.append(
                    GroupRouteDecision(
                        width=w, join_subgraph_sig=sub_sig, filter_cols_sig=flt_sig,
                        decision=RouteDecision.ROUTE_TRACK_B,
                        reason_code="NONLINEAR_COUPLING_FALLBACK_TRACK_B",
                        capability_tier=tier.value, n_samples=len(idxs), n_independent_parents=n_parents,
                        high_error_count=high_n, q_p95=q95, q_p99=q99,
                        gate0_plan_leverage=gate0, gate1_probe=probe, gate1_witness=witness_compact,
                        gate2_attribution=gate2,
                    )
                )

        tb_sigs = tuple(dict.fromkeys((g.join_subgraph_sig, g.filter_cols_sig) for g in track_b))
        # Select Track-B mode automatically by high-error signature concentration:
        # dense repeated blindspot templates -> exact_signature; sparse multi-table workloads -> factorized_soft_nullspace
        total_hi_err = int(sum(g.high_error_count for g in (*track_a, *track_b, *rejected, *insuff)))
        dense_tb_hi_err = int(sum(g.high_error_count for g in track_b if g.n_independent_parents >= cfg.min_independent_parents))
        dense_frac = float(dense_tb_hi_err / max(1, total_hi_err))
        if (tier == CapabilityTier.TIER3_BLACKBOX or len(track_b) > 0) and total_hi_err > 0 and dense_frac < 0.50:
            tb_strategy = "factorized_soft_nullspace"
        else:
            tb_strategy = "exact_signature"
        tb_strategy_meta = {
            "total_high_error_rows": total_hi_err,
            "dense_track_b_high_error_rows": dense_tb_hi_err,
            "dense_signature_concentration": round(dense_frac, 4),
            "n_unique_groups": len(track_a) + len(track_b) + len(rejected) + len(insuff),
        }
        return WorkloadRouteReport(
            capability_tier=tier.value,
            track_a_groups=tuple(track_a),
            track_b_groups=tuple(track_b),
            rejected_groups=tuple(rejected),
            insufficient_data_groups=tuple(insuff),
            recommended_track_a_layers=tuple(rec_layers_all),
            track_b_signatures=tb_sigs,
            oracle_table_decomposition=oracle_decomp,
            track_b_strategy=tb_strategy,
            track_b_strategy_meta=tb_strategy_meta,
        )


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Audit verdict produced by ``ClaimVerifier`` against tool/judge receipts."""

    verified: bool
    checked_fields: int
    violations: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "checked_fields": self.checked_fields,
            "violation_count": len(self.violations),
            "violations": list(self.violations),
        }


class ClaimVerifier:
    """Verify structured agent claims strictly against ground-truth tool/judge receipts.

    Blocks any numeric exaggeration, fabricated holdout verification, or misreported
    Golden safety status before an agent response can be accepted.
    """

    def __init__(self, *, abs_tol: float = 1e-2, rel_tol: float = 1e-2):
        self.abs_tol = float(abs_tol)
        self.rel_tol = float(rel_tol)

    def verify(
        self,
        claims: Mapping[str, Any],
        receipts: Mapping[str, Any],
    ) -> ClaimVerificationResult:
        violations: list[dict[str, Any]] = []
        checked = 0

        for key, claimed in claims.items():
            if key not in receipts or receipts[key] is None:
                violations.append({
                    "field": key,
                    "code": "UNSUPPORTED_CLAIM_MISSING_RECEIPT",
                    "claimed": claimed,
                    "actual": None,
                })
                continue
            actual = receipts[key]
            checked += 1

            # Strict boolean & integer exact checks (e.g. golden_regressions, holdout_verified)
            if isinstance(actual, bool):
                if bool(claimed) is not actual:
                    violations.append({
                        "field": key,
                        "code": "BOOLEAN_MISMATCH",
                        "claimed": claimed,
                        "actual": actual,
                    })
            elif isinstance(actual, int) and not isinstance(actual, bool):
                if not isinstance(claimed, (int, float)) or isinstance(claimed, bool) or int(round(claimed)) != actual:
                    violations.append({
                        "field": key,
                        "code": "INTEGER_MISMATCH",
                        "claimed": claimed,
                        "actual": actual,
                    })
            elif isinstance(actual, float):
                if not isinstance(claimed, (int, float)) or isinstance(claimed, bool) or not math.isfinite(float(claimed)):
                    violations.append({
                        "field": key,
                        "code": "INVALID_NUMERIC_CLAIM",
                        "claimed": claimed,
                        "actual": actual,
                    })
                else:
                    tol = max(self.abs_tol, self.rel_tol * abs(actual))
                    if abs(float(claimed) - actual) > tol:
                        violations.append({
                            "field": key,
                            "code": "NUMERIC_EXAGGERATION_OR_MISMATCH",
                            "claimed": float(claimed),
                            "actual": actual,
                            "diff": round(float(claimed) - actual, 5),
                            "tol": round(tol, 5),
                        })
            elif str(claimed) != str(actual):
                violations.append({
                    "field": key,
                    "code": "CATEGORY_MISMATCH",
                    "claimed": claimed,
                    "actual": actual,
                })

        return ClaimVerificationResult(
            verified=(len(violations) == 0 and checked > 0),
            checked_fields=checked,
            violations=tuple(violations),
        )


__all__ = [
    "ClaimVerificationResult",
    "ClaimVerifier",
    "GroupRouteDecision",
    "RouteDecision",
    "RouterConfig",
    "UniversalCausalRouter",
    "WorkloadRouteReport",
]
