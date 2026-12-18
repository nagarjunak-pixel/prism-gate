"""Agent Model-Handoff Switch Router & Parallel Fan-Out FinOps Controller (v1.5.0).

Deterministic small-to-frontier model switching for multi-step agent loops:
1. Evaluates per-turn confidence, structured-schema failures, tool-error cascades,
   domain risk tier, anti-oscillation cooldowns, and hard workflow USD budget caps
   before escalating a turn from a low-cost small model to a frontier model.
2. Compares ``K`` parallel low-effort sub-agents plus synthesis against a single
   high-effort frontier call under an explicit domain accuracy floor, preventing
   benchmark-blind routing onto domains where small models underperform.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DomainRiskTier = Literal["low", "medium", "high"]
SelectedRouteTier = Literal[
    "small_local",
    "frontier_escalation",
    "budget_clamped_small",
]
RecommendedTopology = Literal["parallel_small_fanout", "single_frontier"]


@dataclass(frozen=True, slots=True)
class AgentTurnSignals:
    """Observable runtime signals for a single agent turn prior to model handoff."""

    turn_id: str
    small_model_confidence: float
    tool_error_count: int = 0
    schema_validation_failed: bool = False
    consecutive_retries: int = 0
    domain_risk_tier: DomainRiskTier = "low"
    estimated_turn_tokens: int = 2000
    turns_since_last_handoff: int = 99
    workflow_spend_so_far_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class HandoffSwitchDecision:
    """Deterministic small-vs-frontier routing verdict with budget accounting."""

    turn_id: str
    selected_tier: SelectedRouteTier
    trigger_reason: str
    projected_turn_cost_usd: float
    remaining_workflow_budget_usd: float
    escalation_allowed: bool
    anti_oscillation_active: bool


@dataclass(frozen=True, slots=True)
class FanoutVsFrontierComparison:
    """Unit-economics and latency comparison between K parallel small agents and 1 frontier call."""

    parallel_workers: int
    parallel_total_tokens: int
    frontier_single_tokens: int
    parallel_total_cost_usd: float
    frontier_single_cost_usd: float
    cost_reduction_pct: float
    parallel_wall_clock_ms: float
    frontier_wall_clock_ms: float
    wall_clock_speedup: float
    meets_accuracy_floor: bool
    recommended_topology: RecommendedTopology


class ModelHandoffSwitchRouter:
    """Deterministic small-to-frontier model handoff & fan-out budget controller."""

    def __init__(
        self,
        *,
        confidence_floor: float = 0.72,
        high_risk_confidence_floor: float = 0.88,
        max_tool_errors_before_handoff: int = 2,
        anti_oscillation_cooldown_turns: int = 2,
        workflow_budget_cap_usd: float = 0.50,
        small_cpm_usd: float = 0.30,
        frontier_cpm_usd: float = 15.00,
    ) -> None:
        if not (0.0 < confidence_floor < 1.0):
            raise ValueError("confidence_floor must lie strictly inside (0.0, 1.0)")
        if not (confidence_floor <= high_risk_confidence_floor < 1.0):
            raise ValueError("high_risk_confidence_floor must lie in [confidence_floor, 1.0)")
        if max_tool_errors_before_handoff < 1:
            raise ValueError("max_tool_errors_before_handoff must be >= 1")
        if anti_oscillation_cooldown_turns < 0:
            raise ValueError("anti_oscillation_cooldown_turns must be >= 0")
        if workflow_budget_cap_usd <= 0.0:
            raise ValueError("workflow_budget_cap_usd must be > 0")
        if small_cpm_usd <= 0.0 or frontier_cpm_usd <= small_cpm_usd:
            raise ValueError("Require 0 < small_cpm_usd < frontier_cpm_usd")

        self.confidence_floor = confidence_floor
        self.high_risk_confidence_floor = high_risk_confidence_floor
        self.max_tool_errors_before_handoff = max_tool_errors_before_handoff
        self.anti_oscillation_cooldown_turns = anti_oscillation_cooldown_turns
        self.workflow_budget_cap_usd = workflow_budget_cap_usd
        self.small_cpm_usd = small_cpm_usd
        self.frontier_cpm_usd = frontier_cpm_usd

    def _estimate_cost_usd(self, tokens: int, cpm_usd: float) -> float:
        return (tokens / 1_000_000.0) * cpm_usd

    def decide_turn_handoff(self, signals: AgentTurnSignals) -> HandoffSwitchDecision:
        """Decide whether to serve a turn on the small tier or escalate to frontier."""
        if not signals.turn_id.strip():
            raise ValueError("turn_id must be non-empty")
        if not (0.0 <= signals.small_model_confidence <= 1.0):
            raise ValueError("small_model_confidence must lie in [0.0, 1.0]")
        if signals.tool_error_count < 0 or signals.consecutive_retries < 0:
            raise ValueError("tool_error_count and consecutive_retries must be >= 0")
        if signals.estimated_turn_tokens < 1:
            raise ValueError("estimated_turn_tokens must be >= 1")
        if signals.turns_since_last_handoff < 0:
            raise ValueError("turns_since_last_handoff must be >= 0")
        if signals.workflow_spend_so_far_usd < 0.0:
            raise ValueError("workflow_spend_so_far_usd must be >= 0.0")

        small_cost = self._estimate_cost_usd(signals.estimated_turn_tokens, self.small_cpm_usd)
        frontier_cost = self._estimate_cost_usd(
            signals.estimated_turn_tokens, self.frontier_cpm_usd
        )

        hard_trigger: str | None = None
        soft_trigger: str | None = None

        if signals.schema_validation_failed:
            hard_trigger = "SCHEMA_VALIDATION_FAILURE"
        elif (
            signals.tool_error_count >= self.max_tool_errors_before_handoff
            or signals.consecutive_retries >= 2
        ):
            hard_trigger = "TOOL_ERROR_CASCADE"
        elif (
            signals.domain_risk_tier == "high"
            and signals.small_model_confidence < self.high_risk_confidence_floor
        ):
            soft_trigger = "HIGH_RISK_LOW_CONFIDENCE"
        elif signals.small_model_confidence < self.confidence_floor:
            soft_trigger = "LOW_CONFIDENCE_HANDOFF"

        if hard_trigger is None and soft_trigger is None:
            rem = max(
                0.0, self.workflow_budget_cap_usd - (signals.workflow_spend_so_far_usd + small_cost)
            )
            return HandoffSwitchDecision(
                turn_id=signals.turn_id,
                selected_tier="small_local",
                trigger_reason="CONFIDENT_SMALL_EXECUTION",
                projected_turn_cost_usd=round(small_cost, 6),
                remaining_workflow_budget_usd=round(rem, 6),
                escalation_allowed=False,
                anti_oscillation_active=False,
            )

        # Prevent rapid small <-> frontier thrashing on soft confidence dips
        if (
            hard_trigger is None
            and signals.turns_since_last_handoff < self.anti_oscillation_cooldown_turns
        ):
            rem = max(
                0.0, self.workflow_budget_cap_usd - (signals.workflow_spend_so_far_usd + small_cost)
            )
            return HandoffSwitchDecision(
                turn_id=signals.turn_id,
                selected_tier="small_local",
                trigger_reason="COOLDOWN_DEFERRED_TO_SMALL",
                projected_turn_cost_usd=round(small_cost, 6),
                remaining_workflow_budget_usd=round(rem, 6),
                escalation_allowed=False,
                anti_oscillation_active=True,
            )

        trigger = hard_trigger or soft_trigger or "LOW_CONFIDENCE_HANDOFF"

        # Enforce hard workflow USD FinOps cap before authorizing frontier spend
        if signals.workflow_spend_so_far_usd + frontier_cost > self.workflow_budget_cap_usd:
            rem = max(
                0.0, self.workflow_budget_cap_usd - (signals.workflow_spend_so_far_usd + small_cost)
            )
            return HandoffSwitchDecision(
                turn_id=signals.turn_id,
                selected_tier="budget_clamped_small",
                trigger_reason=f"BUDGET_CAP_CLAMPED_FROM_{trigger}",
                projected_turn_cost_usd=round(small_cost, 6),
                remaining_workflow_budget_usd=round(rem, 6),
                escalation_allowed=False,
                anti_oscillation_active=False,
            )

        rem = max(
            0.0, self.workflow_budget_cap_usd - (signals.workflow_spend_so_far_usd + frontier_cost)
        )
        return HandoffSwitchDecision(
            turn_id=signals.turn_id,
            selected_tier="frontier_escalation",
            trigger_reason=trigger,
            projected_turn_cost_usd=round(frontier_cost, 6),
            remaining_workflow_budget_usd=round(rem, 6),
            escalation_allowed=True,
            anti_oscillation_active=False,
        )

    def compare_fanout_vs_frontier(
        self,
        *,
        parallel_workers: int = 4,
        small_worker_tokens: int = 4000,
        synthesis_tokens: int = 1500,
        frontier_single_tokens: int = 12000,
        small_worker_latency_ms: float = 950.0,
        synthesis_latency_ms: float = 350.0,
        frontier_latency_ms: float = 3800.0,
        expected_parallel_pass_rate: float = 0.74,
        min_domain_accuracy_floor: float = 0.65,
    ) -> FanoutVsFrontierComparison:
        """Compare K parallel small sub-agents + synthesis against 1 high-effort frontier call."""
        if not (2 <= parallel_workers <= 16):
            raise ValueError("parallel_workers must lie in [2, 16]")
        if small_worker_tokens < 1 or synthesis_tokens < 0 or frontier_single_tokens < 1:
            raise ValueError("token counts must be positive (synthesis_tokens >= 0)")
        if (
            small_worker_latency_ms <= 0.0
            or synthesis_latency_ms < 0.0
            or frontier_latency_ms <= 0.0
        ):
            raise ValueError("latencies must be positive (synthesis_latency_ms >= 0)")
        if not (0.0 <= expected_parallel_pass_rate <= 1.0):
            raise ValueError("expected_parallel_pass_rate must lie in [0.0, 1.0]")
        if not (0.0 <= min_domain_accuracy_floor <= 1.0):
            raise ValueError("min_domain_accuracy_floor must lie in [0.0, 1.0]")

        parallel_tokens = (parallel_workers * small_worker_tokens) + synthesis_tokens
        parallel_cost = self._estimate_cost_usd(parallel_tokens, self.small_cpm_usd)
        frontier_cost = self._estimate_cost_usd(frontier_single_tokens, self.frontier_cpm_usd)
        cost_reduction_pct = ((frontier_cost - parallel_cost) / frontier_cost) * 100.0

        parallel_wall_ms = small_worker_latency_ms + synthesis_latency_ms
        speedup = frontier_latency_ms / parallel_wall_ms
        meets_floor = expected_parallel_pass_rate >= min_domain_accuracy_floor

        recommended: RecommendedTopology = (
            "parallel_small_fanout"
            if (meets_floor and (parallel_cost <= frontier_cost or speedup >= 1.2))
            else "single_frontier"
        )
        return FanoutVsFrontierComparison(
            parallel_workers=parallel_workers,
            parallel_total_tokens=parallel_tokens,
            frontier_single_tokens=frontier_single_tokens,
            parallel_total_cost_usd=round(parallel_cost, 6),
            frontier_single_cost_usd=round(frontier_cost, 6),
            cost_reduction_pct=round(cost_reduction_pct, 2),
            parallel_wall_clock_ms=round(parallel_wall_ms, 2),
            frontier_wall_clock_ms=round(frontier_latency_ms, 2),
            wall_clock_speedup=round(speedup, 4),
            meets_accuracy_floor=meets_floor,
            recommended_topology=recommended,
        )
