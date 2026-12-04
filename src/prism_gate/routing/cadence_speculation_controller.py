"""CADENCE SLA-Slack Speculative Decoding Controller & Verified Workflow Unit Economics.

Implements two multi-tenant LLM gateway control-plane primitives:
1. ``CadenceSpeculationController`` (grounded in CADENCE, arXiv:2612.04294):
   Bounds per-step speculative draft verification depth ``draft_k`` by the tightest
   co-batched tenant Inter-Token Latency (ITL) budget so speculative decoding never
   inflicts tail-latency externalities on co-scheduled interactive tenants.
2. ``compute_workflow_unit_economics``:
   Computes verified ``$ / completed workflow`` net of retries, semantic cache savings,
   and human review escalations rather than raw per-million-token spend.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CoBatchedTenantSlot:
    """One active request slot inside a continuous-batching decode step."""

    request_id: str
    target_itl_ms: float
    elapsed_step_budget_ms: float = 0.0
    speculative_eligible: bool = False
    draft_acceptance_alpha: float = 0.72


@dataclass(frozen=True, slots=True)
class CadenceStepDecision:
    """Per-step speculative verification budget bounded by co-batch SLA slack."""

    draft_k: int
    mode: str
    tightest_request_id: str
    tightest_remaining_budget_ms: float
    effective_verify_cost_ms: float
    estimated_step_ms: float
    expected_tokens_per_step: float
    would_static_k_violate_sla: bool
    static_k_step_ms: float


@dataclass(frozen=True, slots=True)
class WorkflowUnitEconomics:
    """Verified cost per completed workflow net of retries, cache hits, and escalations."""

    total_workflows: int
    verified_completed_workflows: int
    verified_completion_rate: float
    gross_ai_run_cost_usd: float
    cost_per_verified_workflow_usd: float
    naive_token_cost_per_attempt_usd: float
    unit_cost_understatement_multiple: float
    net_margin_vs_manual_pct: float


class CadenceSpeculationController:
    """Regulates speculative decoding draft length ``k`` under multi-tenant co-batching."""

    def __init__(
        self,
        *,
        base_step_ms: float = 12.0,
        verify_cost_per_token_ms: float = 0.85,
        batch_interference_slope: float = 0.12,
        max_draft_k: int = 6,
        safety_headroom_ratio: float = 0.92,
        min_marginal_acceptance: float = 0.28,
    ) -> None:
        if base_step_ms <= 0.0:
            raise ValueError("base_step_ms must be > 0")
        if verify_cost_per_token_ms <= 0.0:
            raise ValueError("verify_cost_per_token_ms must be > 0")
        if batch_interference_slope < 0.0:
            raise ValueError("batch_interference_slope must be >= 0")
        if max_draft_k < 1:
            raise ValueError("max_draft_k must be >= 1")
        if not (0.5 <= safety_headroom_ratio <= 1.0):
            raise ValueError("safety_headroom_ratio must lie in [0.5, 1.0]")
        if not (0.05 <= min_marginal_acceptance <= 0.99):
            raise ValueError("min_marginal_acceptance must lie in [0.05, 0.99]")

        self.base_step_ms = base_step_ms
        self.verify_cost_per_token_ms = verify_cost_per_token_ms
        self.batch_interference_slope = batch_interference_slope
        self.max_draft_k = max_draft_k
        self.safety_headroom_ratio = safety_headroom_ratio
        self.min_marginal_acceptance = min_marginal_acceptance

    def plan_step(self, co_batch: Sequence[CoBatchedTenantSlot]) -> CadenceStepDecision:
        """Select ``draft_k`` so the co-batched decode step respects every slot's ITL SLO."""
        if not co_batch:
            raise ValueError("co_batch must contain at least one tenant slot")

        for slot in co_batch:
            if not slot.request_id.strip():
                raise ValueError("slot.request_id must be non-empty")
            if slot.target_itl_ms <= 0.0:
                raise ValueError("slot.target_itl_ms must be > 0")
            if slot.elapsed_step_budget_ms < 0.0:
                raise ValueError("slot.elapsed_step_budget_ms must be >= 0")
            if not (0.0 <= slot.draft_acceptance_alpha <= 1.0):
                raise ValueError("slot.draft_acceptance_alpha must lie in [0.0, 1.0]")

        batch_scale = 1.0 + self.batch_interference_slope * max(0, len(co_batch) - 1)
        eff_verify_ms = self.verify_cost_per_token_ms * batch_scale

        tightest_slot = min(
            co_batch,
            key=lambda s: self.safety_headroom_ratio * s.target_itl_ms - s.elapsed_step_budget_ms,
        )
        tightest_raw_limit_ms = min(s.target_itl_ms - s.elapsed_step_budget_ms for s in co_batch)
        tightest_guarded_ms = (
            self.safety_headroom_ratio * tightest_slot.target_itl_ms
            - tightest_slot.elapsed_step_budget_ms
        )

        eligible_slots = [s for s in co_batch if s.speculative_eligible]
        static_k_step_ms = self.base_step_ms + self.max_draft_k * eff_verify_ms
        would_static_violate = bool(eligible_slots) and static_k_step_ms > tightest_raw_limit_ms

        slack_ms = tightest_guarded_ms - self.base_step_ms
        if not eligible_slots or slack_ms < eff_verify_ms:
            return CadenceStepDecision(
                draft_k=0,
                mode="BYPASS_SPECULATION",
                tightest_request_id=tightest_slot.request_id,
                tightest_remaining_budget_ms=round(tightest_guarded_ms, 4),
                effective_verify_cost_ms=round(eff_verify_ms, 4),
                estimated_step_ms=round(self.base_step_ms, 4),
                expected_tokens_per_step=1.0,
                would_static_k_violate_sla=would_static_violate,
                static_k_step_ms=round(static_k_step_ms, 4),
            )

        k_sla = math.floor(slack_ms / eff_verify_ms)
        mean_alpha = sum(s.draft_acceptance_alpha for s in eligible_slots) / len(eligible_slots)
        if mean_alpha <= 0.0:
            k_alpha = 0
        elif mean_alpha >= 1.0:
            k_alpha = self.max_draft_k
        else:
            k_alpha = max(0, math.floor(math.log(self.min_marginal_acceptance, mean_alpha)))

        draft_k = min(self.max_draft_k, k_sla, k_alpha)
        if draft_k == 0:
            mode = "BYPASS_SPECULATION"
            expected_tokens = 1.0
        else:
            mode = "BOUNDED_SPECULATION" if draft_k < self.max_draft_k else "MAX_SPECULATION"
            if mean_alpha >= 0.999999:
                expected_tokens = float(draft_k + 1)
            else:
                expected_tokens = (1.0 - (mean_alpha ** (draft_k + 1))) / (1.0 - mean_alpha)

        est_step_ms = self.base_step_ms + draft_k * eff_verify_ms
        return CadenceStepDecision(
            draft_k=draft_k,
            mode=mode,
            tightest_request_id=tightest_slot.request_id,
            tightest_remaining_budget_ms=round(tightest_guarded_ms, 4),
            effective_verify_cost_ms=round(eff_verify_ms, 4),
            estimated_step_ms=round(est_step_ms, 4),
            expected_tokens_per_step=round(expected_tokens, 4),
            would_static_k_violate_sla=would_static_violate,
            static_k_step_ms=round(static_k_step_ms, 4),
        )


def compute_workflow_unit_economics(
    *,
    total_workflows: int,
    verified_completed_workflows: int,
    token_spend_usd: float,
    retry_token_spend_usd: float = 0.0,
    gateway_cache_savings_usd: float = 0.0,
    human_escalations: int = 0,
    cost_per_human_escalation_usd: float = 14.50,
    manual_baseline_cost_per_workflow_usd: float = 8.00,
) -> WorkflowUnitEconomics:
    """Compute true ``$ / verified completed workflow`` net of retries & escalations."""
    if total_workflows < 1:
        raise ValueError("total_workflows must be >= 1")
    if not (1 <= verified_completed_workflows <= total_workflows):
        raise ValueError("verified_completed_workflows must lie in [1, total_workflows]")
    if token_spend_usd < 0.0 or retry_token_spend_usd < 0.0 or gateway_cache_savings_usd < 0.0:
        raise ValueError("spend and savings figures must be >= 0")
    if human_escalations < 0 or cost_per_human_escalation_usd < 0.0:
        raise ValueError("human escalation count and unit cost must be >= 0")
    if manual_baseline_cost_per_workflow_usd <= 0.0:
        raise ValueError("manual_baseline_cost_per_workflow_usd must be > 0")

    net_compute_usd = max(
        0.0,
        token_spend_usd + retry_token_spend_usd - gateway_cache_savings_usd,
    )
    gross_ai_run_cost = net_compute_usd + human_escalations * cost_per_human_escalation_usd
    cost_per_verified = gross_ai_run_cost / verified_completed_workflows
    naive_per_attempt = token_spend_usd / total_workflows
    understatement = cost_per_verified / naive_per_attempt if naive_per_attempt > 0.0 else 1.0
    completion_rate = verified_completed_workflows / total_workflows
    net_margin_pct = (
        (manual_baseline_cost_per_workflow_usd - cost_per_verified)
        / manual_baseline_cost_per_workflow_usd
        * 100.0
    )
    return WorkflowUnitEconomics(
        total_workflows=total_workflows,
        verified_completed_workflows=verified_completed_workflows,
        verified_completion_rate=round(completion_rate, 6),
        gross_ai_run_cost_usd=round(gross_ai_run_cost, 6),
        cost_per_verified_workflow_usd=round(cost_per_verified, 6),
        naive_token_cost_per_attempt_usd=round(naive_per_attempt, 6),
        unit_cost_understatement_multiple=round(understatement, 4),
        net_margin_vs_manual_pct=round(net_margin_pct, 4),
    )
