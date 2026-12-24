"""Compact Local Worker Tier, Cross-Provider Failover & Span-Attributed FinOps (v1.6.0).

Deterministic routing and OpenTelemetry-compatible unit-economics accounting for
heterogeneous inference fleets combining compact local looped/unified-memory
workers, self-hosted mid-tier replicas, and frontier API providers:
1. Filters candidate endpoints deterministically across health, context window,
   local memory budget, zero-retention policy, quality floor, and latency SLO.
2. Builds a cross-provider failover chain prioritizing distinct ``provider_family``
   siblings so a single vendor outage cannot stall production workflows.
3. Emits zero-dependency OpenTelemetry GenAI semantic-convention span attributes
   tracking honest ``cost_per_verified_task_usd`` (including retries, failover
   attempts, amortized local hardware cost, and human escalation spend).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

WorkerTier = Literal["local_compact_looped", "self_hosted_mid", "frontier_api"]
RouteStatus = Literal["routed", "routed_via_failover", "no_eligible_endpoint"]
OtelScalar = str | int | float | bool


@dataclass(frozen=True, slots=True)
class CompactWorkerEndpoint:
    """Inference endpoint profile participating in tiered local/cloud routing."""

    endpoint_id: str
    tier: WorkerTier
    model_name: str
    provider_family: str
    max_context_tokens: int
    vram_gb: float
    usd_per_million_tokens: float
    effective_pass_rate: float
    median_latency_ms: float
    supports_zero_retention: bool = False
    healthy: bool = True
    amortized_local_usd_per_task: float = 0.0


@dataclass(frozen=True, slots=True)
class LocalFailoverRequest:
    """Per-task routing constraints for compact-local and cross-provider failover."""

    task_id: str
    estimated_context_tokens: int
    complexity_score: float
    available_local_memory_gb: float = 64.0
    requires_zero_retention: bool = False
    min_pass_rate_floor: float = 0.65
    max_latency_ms: float = 5000.0
    preferred_endpoint_id: str | None = None
    estimated_total_tokens: int = 2400
    retry_count: int = 0
    verification_passed: bool = True
    manual_escalation_cost_usd: float = 0.25


@dataclass(frozen=True, slots=True)
class FailoverRouteDecision:
    """Deterministic routing verdict with cross-provider failover chain and audit trail."""

    task_id: str
    status: RouteStatus
    primary_endpoint: CompactWorkerEndpoint | None
    failover_chain: tuple[str, ...]
    failover_used: bool
    distinct_providers_in_chain: int
    blocked_reasons: dict[str, str]


@dataclass(frozen=True, slots=True)
class TaskAttributionSpan:
    """Zero-dependency OpenTelemetry GenAI semantic-convention attribution record."""

    trace_id: str
    span_id: str
    task_id: str
    endpoint_id: str
    provider_family: str
    model_name: str
    tier: WorkerTier
    failover_used: bool
    attempts: int
    memory_fit_gb: float
    verification_passed: bool
    raw_token_cost_usd: float
    total_attempt_cost_usd: float
    amortized_local_cost_usd: float
    human_review_cost_usd: float
    cost_per_verified_task_usd: float
    frontier_pin_cost_usd: float
    savings_vs_frontier_pin_pct: float

    def to_otel_dict(self) -> dict[str, OtelScalar]:
        """Return flat OTel-ready scalar attributes for ``span.set_attributes(...)``."""
        return {
            "gen_ai.system": self.provider_family,
            "gen_ai.request.model": self.model_name,
            "prism.trace_id": self.trace_id,
            "prism.span_id": self.span_id,
            "prism.task_id": self.task_id,
            "prism.routing.endpoint_id": self.endpoint_id,
            "prism.routing.tier": self.tier,
            "prism.routing.failover_used": self.failover_used,
            "prism.routing.attempts": self.attempts,
            "prism.memory.fit_gb": self.memory_fit_gb,
            "prism.eval.verification_passed": self.verification_passed,
            "prism.finops.raw_token_cost_usd": self.raw_token_cost_usd,
            "prism.finops.total_attempt_cost_usd": self.total_attempt_cost_usd,
            "prism.finops.amortized_local_cost_usd": self.amortized_local_cost_usd,
            "prism.finops.human_review_cost_usd": self.human_review_cost_usd,
            "prism.finops.cost_per_verified_task_usd": self.cost_per_verified_task_usd,
            "prism.finops.frontier_pin_cost_usd": self.frontier_pin_cost_usd,
            "prism.finops.savings_vs_frontier_pin_pct": self.savings_vs_frontier_pin_pct,
        }


@dataclass(frozen=True, slots=True)
class LedgerAttributionSummary:
    """Rolling summary across span-attributed task outcomes."""

    total_tasks: int
    verified_tasks: int
    local_share_pct: float
    failover_rate_pct: float
    mean_cost_per_verified_task_usd: float
    frontier_pin_savings_pct: float


def _tier_rank(tier: WorkerTier) -> int:
    return {
        "local_compact_looped": 0,
        "self_hosted_mid": 1,
        "frontier_api": 2,
    }[tier]


def _default_fleet() -> tuple[CompactWorkerEndpoint, ...]:
    return (
        CompactWorkerEndpoint(
            endpoint_id="local-looped-4b",
            tier="local_compact_looped",
            model_name="compact-looped-4b-q4",
            provider_family="local",
            max_context_tokens=32768,
            vram_gb=4.5,
            usd_per_million_tokens=0.0,
            effective_pass_rate=0.71,
            median_latency_ms=420.0,
            supports_zero_retention=True,
            healthy=True,
            amortized_local_usd_per_task=0.0008,
        ),
        CompactWorkerEndpoint(
            endpoint_id="local-unified-32b",
            tier="self_hosted_mid",
            model_name="qwen-32b-unified",
            provider_family="open_weights",
            max_context_tokens=65536,
            vram_gb=24.0,
            usd_per_million_tokens=0.18,
            effective_pass_rate=0.82,
            median_latency_ms=980.0,
            supports_zero_retention=True,
            healthy=True,
            amortized_local_usd_per_task=0.0022,
        ),
        CompactWorkerEndpoint(
            endpoint_id="cloud-frontier-a",
            tier="frontier_api",
            model_name="frontier-reasoning-a",
            provider_family="provider_a",
            max_context_tokens=200000,
            vram_gb=0.0,
            usd_per_million_tokens=15.0,
            effective_pass_rate=0.93,
            median_latency_ms=2100.0,
            supports_zero_retention=True,
            healthy=True,
        ),
        CompactWorkerEndpoint(
            endpoint_id="cloud-frontier-b",
            tier="frontier_api",
            model_name="frontier-reasoning-b",
            provider_family="provider_b",
            max_context_tokens=200000,
            vram_gb=0.0,
            usd_per_million_tokens=14.0,
            effective_pass_rate=0.91,
            median_latency_ms=1950.0,
            supports_zero_retention=False,
            healthy=True,
        ),
    )


def _derive_w3c_ids(task_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(task_id.encode("utf-8")).hexdigest()
    return digest[:32], digest[32:48]


class LocalWorkerFailoverRouter:
    """Routes tasks across compact local workers and diverse cloud failover siblings."""

    def __init__(
        self,
        endpoints: tuple[CompactWorkerEndpoint, ...] | list[CompactWorkerEndpoint] | None = None,
        *,
        local_complexity_ceiling: float = 0.50,
        mid_complexity_ceiling: float = 0.78,
        frontier_pin_cpm_usd: float = 15.0,
    ) -> None:
        fleet = tuple(endpoints) if endpoints is not None else _default_fleet()
        if not fleet:
            raise ValueError("endpoints must be non-empty")
        seen_ids: set[str] = set()
        for ep in fleet:
            if not ep.endpoint_id.strip() or not ep.provider_family.strip():
                raise ValueError("endpoint_id and provider_family must be non-empty")
            if ep.endpoint_id in seen_ids:
                raise ValueError(f"Duplicate endpoint_id: {ep.endpoint_id}")
            if ep.max_context_tokens < 1:
                raise ValueError("max_context_tokens must be >= 1")
            if ep.vram_gb < 0.0 or ep.usd_per_million_tokens < 0.0:
                raise ValueError("vram_gb and usd_per_million_tokens must be >= 0")
            if ep.amortized_local_usd_per_task < 0.0:
                raise ValueError("amortized_local_usd_per_task must be >= 0")
            if not (0.0 <= ep.effective_pass_rate <= 1.0):
                raise ValueError("effective_pass_rate must lie in [0.0, 1.0]")
            if ep.median_latency_ms <= 0.0:
                raise ValueError("median_latency_ms must be > 0")
            seen_ids.add(ep.endpoint_id)

        if not (0.0 < local_complexity_ceiling < mid_complexity_ceiling < 1.0):
            raise ValueError("Require 0 < local_complexity_ceiling < mid_complexity_ceiling < 1")
        if frontier_pin_cpm_usd <= 0.0:
            raise ValueError("frontier_pin_cpm_usd must be > 0")

        self.endpoints: tuple[CompactWorkerEndpoint, ...] = fleet
        self.local_complexity_ceiling = local_complexity_ceiling
        self.mid_complexity_ceiling = mid_complexity_ceiling
        self.frontier_pin_cpm_usd = frontier_pin_cpm_usd
        self._ledger: list[TaskAttributionSpan] = []

    def _validate_request(self, req: LocalFailoverRequest) -> None:
        if not req.task_id.strip():
            raise ValueError("task_id must be non-empty")
        if req.estimated_context_tokens < 1 or req.estimated_total_tokens < 1:
            raise ValueError("token estimates must be >= 1")
        if not (0.0 <= req.complexity_score <= 1.0):
            raise ValueError("complexity_score must lie in [0.0, 1.0]")
        if req.available_local_memory_gb < 0.0:
            raise ValueError("available_local_memory_gb must be >= 0")
        if not (0.0 <= req.min_pass_rate_floor <= 1.0):
            raise ValueError("min_pass_rate_floor must lie in [0.0, 1.0]")
        if req.max_latency_ms <= 0.0:
            raise ValueError("max_latency_ms must be > 0")
        if req.retry_count < 0:
            raise ValueError("retry_count must be >= 0")
        if req.manual_escalation_cost_usd < 0.0:
            raise ValueError("manual_escalation_cost_usd must be >= 0")

    def _eligibility_error(
        self,
        ep: CompactWorkerEndpoint,
        req: LocalFailoverRequest,
    ) -> str | None:
        if not ep.healthy:
            return "ENDPOINT_UNHEALTHY"
        if req.estimated_context_tokens > ep.max_context_tokens:
            return "CONTEXT_WINDOW_EXCEEDED"
        if (
            ep.tier in ("local_compact_looped", "self_hosted_mid")
            and ep.vram_gb > req.available_local_memory_gb
        ):
            return "INSUFFICIENT_LOCAL_MEMORY"
        if req.requires_zero_retention and not ep.supports_zero_retention:
            return "RETENTION_POLICY_VIOLATION"
        if ep.effective_pass_rate < req.min_pass_rate_floor:
            return "BELOW_PASS_RATE_FLOOR"
        if ep.median_latency_ms > req.max_latency_ms:
            return "LATENCY_SLO_EXCEEDED"
        return None

    def _required_min_tier(self, complexity_score: float) -> int:
        if complexity_score <= self.local_complexity_ceiling:
            return 0
        if complexity_score <= self.mid_complexity_ceiling:
            return 1
        return 2

    def _order_failover_chain(
        self,
        primary: CompactWorkerEndpoint,
        eligible: list[CompactWorkerEndpoint],
    ) -> tuple[str, ...]:
        others = [ep for ep in eligible if ep.endpoint_id != primary.endpoint_id]
        others.sort(
            key=lambda ep: (
                0 if ep.provider_family != primary.provider_family else 1,
                ep.usd_per_million_tokens + ep.amortized_local_usd_per_task * 100.0,
                ep.median_latency_ms,
                ep.endpoint_id,
            )
        )
        chain: list[str] = [primary.endpoint_id]
        seen_providers: set[str] = {primary.provider_family}
        deferred_same_provider: list[str] = []
        for ep in others:
            if ep.provider_family not in seen_providers:
                chain.append(ep.endpoint_id)
                seen_providers.add(ep.provider_family)
            else:
                deferred_same_provider.append(ep.endpoint_id)
        chain.extend(deferred_same_provider)
        return tuple(chain)

    def route(self, req: LocalFailoverRequest) -> FailoverRouteDecision:
        """Select primary endpoint and build cross-provider failover chain."""
        self._validate_request(req)
        blocked: dict[str, str] = {}
        eligible: list[CompactWorkerEndpoint] = []
        for ep in self.endpoints:
            err = self._eligibility_error(ep, req)
            if err is not None:
                blocked[ep.endpoint_id] = err
            else:
                eligible.append(ep)

        if not eligible:
            return FailoverRouteDecision(
                task_id=req.task_id,
                status="no_eligible_endpoint",
                primary_endpoint=None,
                failover_chain=(),
                failover_used=False,
                distinct_providers_in_chain=0,
                blocked_reasons=blocked,
            )

        min_rank = self._required_min_tier(req.complexity_score)
        tier_matched = [ep for ep in eligible if _tier_rank(ep.tier) >= min_rank]
        pool = tier_matched if tier_matched else eligible

        preferred_missed = False
        if req.preferred_endpoint_id is not None:
            pref_eligible = next(
                (ep for ep in eligible if ep.endpoint_id == req.preferred_endpoint_id),
                None,
            )
            if pref_eligible is not None and _tier_rank(pref_eligible.tier) >= min_rank:
                primary = pref_eligible
            else:
                preferred_missed = True
                if req.preferred_endpoint_id not in blocked and pref_eligible is not None:
                    blocked[req.preferred_endpoint_id] = "COMPLEXITY_EXCEEDS_PREFERRED_TIER"
                pool.sort(
                    key=lambda ep: (
                        ep.usd_per_million_tokens + ep.amortized_local_usd_per_task * 100.0,
                        _tier_rank(ep.tier),
                        ep.median_latency_ms,
                        ep.endpoint_id,
                    )
                )
                primary = pool[0]
        else:
            pool.sort(
                key=lambda ep: (
                    ep.usd_per_million_tokens + ep.amortized_local_usd_per_task * 100.0,
                    _tier_rank(ep.tier),
                    ep.median_latency_ms,
                    ep.endpoint_id,
                )
            )
            primary = pool[0]
            if not tier_matched:
                preferred_missed = True

        chain = self._order_failover_chain(primary, eligible)
        by_id = {ep.endpoint_id: ep for ep in eligible}
        distinct_providers = len({by_id[eid].provider_family for eid in chain})
        status: RouteStatus = "routed_via_failover" if preferred_missed else "routed"
        return FailoverRouteDecision(
            task_id=req.task_id,
            status=status,
            primary_endpoint=primary,
            failover_chain=chain,
            failover_used=preferred_missed,
            distinct_providers_in_chain=distinct_providers,
            blocked_reasons=blocked,
        )

    def build_attribution_span(
        self,
        req: LocalFailoverRequest,
        decision: FailoverRouteDecision,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> TaskAttributionSpan:
        """Compute honest ``cost_per_verified_task_usd`` and OTel attribution span."""
        self._validate_request(req)
        if decision.primary_endpoint is None:
            raise ValueError("Cannot build attribution span without an eligible primary endpoint")

        ep = decision.primary_endpoint
        attempts = 1 + req.retry_count + (1 if decision.failover_used else 0)
        raw_token_cost = (req.estimated_total_tokens / 1_000_000.0) * ep.usd_per_million_tokens
        total_attempt_cost = raw_token_cost * attempts
        amortized_local_cost = ep.amortized_local_usd_per_task * attempts
        human_cost = 0.0 if req.verification_passed else req.manual_escalation_cost_usd
        cost_per_verified = total_attempt_cost + amortized_local_cost + human_cost
        frontier_pin_cost = (req.estimated_total_tokens / 1_000_000.0) * self.frontier_pin_cpm_usd
        savings_pct = ((frontier_pin_cost - cost_per_verified) / frontier_pin_cost) * 100.0

        auto_trace, auto_span = _derive_w3c_ids(req.task_id)
        return TaskAttributionSpan(
            trace_id=trace_id if trace_id else auto_trace,
            span_id=span_id if span_id else auto_span,
            task_id=req.task_id,
            endpoint_id=ep.endpoint_id,
            provider_family=ep.provider_family,
            model_name=ep.model_name,
            tier=ep.tier,
            failover_used=decision.failover_used,
            attempts=attempts,
            memory_fit_gb=round(ep.vram_gb, 2),
            verification_passed=req.verification_passed,
            raw_token_cost_usd=round(raw_token_cost, 6),
            total_attempt_cost_usd=round(total_attempt_cost, 6),
            amortized_local_cost_usd=round(amortized_local_cost, 6),
            human_review_cost_usd=round(human_cost, 6),
            cost_per_verified_task_usd=round(cost_per_verified, 6),
            frontier_pin_cost_usd=round(frontier_pin_cost, 6),
            savings_vs_frontier_pin_pct=round(savings_pct, 2),
        )

    def route_and_record(
        self, req: LocalFailoverRequest
    ) -> tuple[
        FailoverRouteDecision,
        TaskAttributionSpan | None,
    ]:
        """Route a task, build its OTel span when eligible, and append to the local ledger."""
        decision = self.route(req)
        if decision.primary_endpoint is None:
            return decision, None
        span = self.build_attribution_span(req, decision)
        self._ledger.append(span)
        return decision, span

    def summarize_ledger(self) -> LedgerAttributionSummary:
        """Summarize rolling FinOps, local share, and failover rate across recorded tasks."""
        if not self._ledger:
            return LedgerAttributionSummary(
                total_tasks=0,
                verified_tasks=0,
                local_share_pct=0.0,
                failover_rate_pct=0.0,
                mean_cost_per_verified_task_usd=0.0,
                frontier_pin_savings_pct=0.0,
            )
        total = len(self._ledger)
        verified = sum(1 for s in self._ledger if s.verification_passed)
        local_count = sum(
            1 for s in self._ledger if s.tier in ("local_compact_looped", "self_hosted_mid")
        )
        failover_count = sum(1 for s in self._ledger if s.failover_used)
        sum_cost = sum(s.cost_per_verified_task_usd for s in self._ledger)
        sum_frontier = sum(s.frontier_pin_cost_usd for s in self._ledger)
        savings_pct = (
            ((sum_frontier - sum_cost) / sum_frontier) * 100.0 if sum_frontier > 0.0 else 0.0
        )
        return LedgerAttributionSummary(
            total_tasks=total,
            verified_tasks=verified,
            local_share_pct=round((local_count / total) * 100.0, 2),
            failover_rate_pct=round((failover_count / total) * 100.0, 2),
            mean_cost_per_verified_task_usd=round(sum_cost / total, 6),
            frontier_pin_savings_pct=round(savings_pct, 2),
        )
