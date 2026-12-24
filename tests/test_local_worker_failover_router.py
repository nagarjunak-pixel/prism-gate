"""Tests for LocalWorkerFailoverRouter & OTel cost_per_verified_task Ledger (v1.6.0)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prism_gate import (
    CompactWorkerEndpoint,
    LocalFailoverRequest,
    LocalWorkerFailoverRouter,
)
from prism_gate.gateway.app import create_app


def test_local_compact_routing_and_cross_provider_failover_chain() -> None:
    router = LocalWorkerFailoverRouter()

    req = LocalFailoverRequest(
        task_id="task-compact-001",
        estimated_context_tokens=8192,
        complexity_score=0.35,
        available_local_memory_gb=16.0,
        requires_zero_retention=True,
        min_pass_rate_floor=0.68,
        max_latency_ms=3000.0,
        estimated_total_tokens=2000,
    )
    decision, span = router.route_and_record(req)
    assert decision.status == "routed"
    assert decision.primary_endpoint is not None
    assert decision.primary_endpoint.endpoint_id == "local-looped-4b"
    assert decision.failover_used is False
    # 24 GB unified local exceeded 16 GB budget; cloud-frontier-b lacks zero-retention
    assert decision.blocked_reasons["local-unified-32b"] == "INSUFFICIENT_LOCAL_MEMORY"
    assert decision.blocked_reasons["cloud-frontier-b"] == "RETENTION_POLICY_VIOLATION"
    assert decision.failover_chain == ("local-looped-4b", "cloud-frontier-a")
    assert decision.distinct_providers_in_chain == 2

    assert span is not None
    otel = span.to_otel_dict()
    assert otel["gen_ai.system"] == "local"
    assert otel["prism.routing.tier"] == "local_compact_looped"
    assert otel["prism.memory.fit_gb"] == 4.5
    assert otel["prism.finops.raw_token_cost_usd"] == 0.0
    assert otel["prism.finops.amortized_local_cost_usd"] == pytest.approx(0.0008, abs=1e-6)
    assert otel["prism.finops.savings_vs_frontier_pin_pct"] > 95.0
    assert len(str(otel["prism.trace_id"])) == 32
    assert len(str(otel["prism.span_id"])) == 16


def test_complexity_escalation_failover_and_distinct_provider_ordering() -> None:
    fleet = (
        CompactWorkerEndpoint(
            endpoint_id="alpha-primary",
            tier="frontier_api",
            model_name="alpha-max",
            provider_family="alpha",
            max_context_tokens=128000,
            vram_gb=0.0,
            usd_per_million_tokens=12.0,
            effective_pass_rate=0.92,
            median_latency_ms=1800.0,
            healthy=False,
        ),
        CompactWorkerEndpoint(
            endpoint_id="alpha-backup",
            tier="frontier_api",
            model_name="alpha-std",
            provider_family="alpha",
            max_context_tokens=128000,
            vram_gb=0.0,
            usd_per_million_tokens=8.0,
            effective_pass_rate=0.89,
            median_latency_ms=1400.0,
            healthy=True,
        ),
        CompactWorkerEndpoint(
            endpoint_id="beta-frontier",
            tier="frontier_api",
            model_name="beta-pro",
            provider_family="beta",
            max_context_tokens=128000,
            vram_gb=0.0,
            usd_per_million_tokens=9.0,
            effective_pass_rate=0.90,
            median_latency_ms=1600.0,
            healthy=True,
        ),
    )
    router = LocalWorkerFailoverRouter(fleet)

    # Preferred unhealthy alpha-primary fails over cleanly to lowest-cost healthy alpha-backup,
    # ordering distinct provider beta-frontier ahead of any extra same-vendor replica
    req = LocalFailoverRequest(
        task_id="task-fo-002",
        estimated_context_tokens=16000,
        complexity_score=0.86,
        preferred_endpoint_id="alpha-primary",
        estimated_total_tokens=4000,
        retry_count=1,
        verification_passed=False,
        manual_escalation_cost_usd=0.20,
    )
    decision, span = router.route_and_record(req)
    assert decision.status == "routed_via_failover"
    assert decision.failover_used is True
    assert decision.blocked_reasons["alpha-primary"] == "ENDPOINT_UNHEALTHY"
    assert decision.failover_chain == ("alpha-backup", "beta-frontier")
    assert decision.distinct_providers_in_chain == 2

    # Honest verified task cost = (1 base + 1 retry + 1 failover) * token_cost + human_review
    assert span is not None
    assert span.attempts == 3
    assert span.raw_token_cost_usd == pytest.approx(0.032, abs=1e-6)
    assert span.total_attempt_cost_usd == pytest.approx(0.096, abs=1e-6)
    assert span.human_review_cost_usd == pytest.approx(0.20, abs=1e-6)
    assert span.cost_per_verified_task_usd == pytest.approx(0.296, abs=1e-6)
    assert span.savings_vs_frontier_pin_pct < 0.0


def test_no_eligible_endpoint_and_blocked_reasons_and_preferred_tier_mismatch() -> None:
    router = LocalWorkerFailoverRouter()

    # Context window + retention + quality floor exclude every endpoint
    impossible = LocalFailoverRequest(
        task_id="task-none",
        estimated_context_tokens=500000,
        complexity_score=0.90,
    )
    dec, span = router.route_and_record(impossible)
    assert dec.status == "no_eligible_endpoint"
    assert dec.primary_endpoint is None
    assert dec.failover_chain == ()
    assert span is None
    assert all(v == "CONTEXT_WINDOW_EXCEEDED" for v in dec.blocked_reasons.values())

    with pytest.raises(ValueError, match="eligible primary"):
        router.build_attribution_span(impossible, dec)

    # Preferred local-looped-4b too small for high-complexity task -> failover + audit reason
    mismatch = LocalFailoverRequest(
        task_id="task-tier-up",
        estimated_context_tokens=4096,
        complexity_score=0.92,
        preferred_endpoint_id="local-looped-4b",
    )
    dec2, span2 = router.route_and_record(mismatch)
    assert dec2.status == "routed_via_failover"
    assert dec2.blocked_reasons["local-looped-4b"] == "COMPLEXITY_EXCEEDS_PREFERRED_TIER"
    assert dec2.primary_endpoint is not None
    assert dec2.primary_endpoint.tier == "frontier_api"
    assert span2 is not None

    # Quality floor + latency SLO reasons
    tight = LocalFailoverRequest(
        task_id="task-tight",
        estimated_context_tokens=2048,
        complexity_score=0.30,
        min_pass_rate_floor=0.80,
        max_latency_ms=500.0,
    )
    dec3 = router.route(tight)
    assert dec3.status == "no_eligible_endpoint"
    assert dec3.blocked_reasons["local-looped-4b"] == "BELOW_PASS_RATE_FLOOR"
    assert dec3.blocked_reasons["local-unified-32b"] == "LATENCY_SLO_EXCEEDED"


def test_ledger_summary_and_empty_ledger_and_same_provider_deferral() -> None:
    empty = LocalWorkerFailoverRouter()
    s0 = empty.summarize_ledger()
    assert s0.total_tasks == 0
    assert s0.local_share_pct == 0.0
    assert s0.frontier_pin_savings_pct == 0.0

    # Two endpoints on same provider plus one on another -> distinct provider comes first
    fleet = (
        CompactWorkerEndpoint(
            endpoint_id="a1",
            tier="local_compact_looped",
            model_name="m1",
            provider_family="fam_a",
            max_context_tokens=8192,
            vram_gb=2.0,
            usd_per_million_tokens=0.0,
            effective_pass_rate=0.75,
            median_latency_ms=200.0,
        ),
        CompactWorkerEndpoint(
            endpoint_id="a2",
            tier="self_hosted_mid",
            model_name="m2",
            provider_family="fam_a",
            max_context_tokens=16384,
            vram_gb=8.0,
            usd_per_million_tokens=0.2,
            effective_pass_rate=0.85,
            median_latency_ms=400.0,
        ),
        CompactWorkerEndpoint(
            endpoint_id="b1",
            tier="frontier_api",
            model_name="m3",
            provider_family="fam_b",
            max_context_tokens=64000,
            vram_gb=0.0,
            usd_per_million_tokens=10.0,
            effective_pass_rate=0.92,
            median_latency_ms=1000.0,
        ),
    )
    router = LocalWorkerFailoverRouter(fleet)
    d1, _ = router.route_and_record(
        LocalFailoverRequest(task_id="l1", estimated_context_tokens=2048, complexity_score=0.3)
    )
    assert d1.failover_chain == ("a1", "b1", "a2")
    assert d1.distinct_providers_in_chain == 2

    # High-complexity preferred falls back cleanly even when preferred endpoint missing from fleet
    router.route_and_record(
        LocalFailoverRequest(
            task_id="l2",
            estimated_context_tokens=2048,
            complexity_score=0.9,
            preferred_endpoint_id="missing-ep",
        )
    )
    # Fallback when complexity exceeds all healthy tiers still picks best eligible
    low_only = LocalWorkerFailoverRouter(fleet[:1])
    d_fb, _ = low_only.route_and_record(
        LocalFailoverRequest(task_id="l3", estimated_context_tokens=1024, complexity_score=0.95)
    )
    assert d_fb.status == "routed_via_failover"
    assert d_fb.primary_endpoint is not None and d_fb.primary_endpoint.endpoint_id == "a1"

    summary = router.summarize_ledger()
    assert summary.total_tasks == 2
    assert summary.verified_tasks == 2
    assert summary.local_share_pct == pytest.approx(50.0, abs=1e-2)
    assert summary.failover_rate_pct == pytest.approx(50.0, abs=1e-2)


def test_validation_errors_and_fastapi_endpoint() -> None:
    base_ep = CompactWorkerEndpoint(
        endpoint_id="ep-1",
        tier="local_compact_looped",
        model_name="m",
        provider_family="p",
        max_context_tokens=4096,
        vram_gb=2.0,
        usd_per_million_tokens=0.0,
        effective_pass_rate=0.7,
        median_latency_ms=100.0,
    )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter([])
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter([base_ep, base_ep])
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id=" ",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=4096,
                    vram_gb=1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=0.7,
                    median_latency_ms=100.0,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id="x",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=0,
                    vram_gb=1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=0.7,
                    median_latency_ms=100.0,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id="x",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=1024,
                    vram_gb=-1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=0.7,
                    median_latency_ms=100.0,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id="x",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=1024,
                    vram_gb=1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=0.7,
                    median_latency_ms=100.0,
                    amortized_local_usd_per_task=-0.1,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id="x",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=1024,
                    vram_gb=1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=1.2,
                    median_latency_ms=100.0,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(
            [
                CompactWorkerEndpoint(
                    endpoint_id="x",
                    tier="local_compact_looped",
                    model_name="m",
                    provider_family="p",
                    max_context_tokens=1024,
                    vram_gb=1.0,
                    usd_per_million_tokens=0.0,
                    effective_pass_rate=0.7,
                    median_latency_ms=0.0,
                )
            ]
        )
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(local_complexity_ceiling=0.8, mid_complexity_ceiling=0.5)
    with pytest.raises(ValueError):
        LocalWorkerFailoverRouter(frontier_pin_cpm_usd=0.0)

    r = LocalWorkerFailoverRouter()
    for bad_req in [
        LocalFailoverRequest(task_id=" ", estimated_context_tokens=100, complexity_score=0.2),
        LocalFailoverRequest(task_id="t", estimated_context_tokens=0, complexity_score=0.2),
        LocalFailoverRequest(task_id="t", estimated_context_tokens=100, complexity_score=1.5),
        LocalFailoverRequest(
            task_id="t",
            estimated_context_tokens=100,
            complexity_score=0.2,
            available_local_memory_gb=-1.0,
        ),
        LocalFailoverRequest(
            task_id="t",
            estimated_context_tokens=100,
            complexity_score=0.2,
            min_pass_rate_floor=1.2,
        ),
        LocalFailoverRequest(
            task_id="t",
            estimated_context_tokens=100,
            complexity_score=0.2,
            max_latency_ms=0.0,
        ),
        LocalFailoverRequest(
            task_id="t",
            estimated_context_tokens=100,
            complexity_score=0.2,
            retry_count=-1,
        ),
        LocalFailoverRequest(
            task_id="t",
            estimated_context_tokens=100,
            complexity_score=0.2,
            manual_escalation_cost_usd=-0.1,
        ),
    ]:
        with pytest.raises(ValueError):
            r.route(bad_req)

    client = TestClient(create_app())
    resp = client.post(
        "/api/v1/routing/local-failover-route",
        json={
            "task_id": "api-task-1",
            "estimated_context_tokens": 4096,
            "complexity_score": 0.30,
            "available_local_memory_gb": 12.0,
            "requires_zero_retention": True,
            "min_pass_rate_floor": 0.65,
            "max_latency_ms": 4000.0,
            "estimated_total_tokens": 2000,
            "retry_count": 0,
            "verification_passed": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"]["status"] == "routed"
    assert data["decision"]["primary_endpoint_id"] == "local-looped-4b"
    assert data["otel_span_attributes"]["prism.routing.tier"] == "local_compact_looped"

    bad = client.post(
        "/api/v1/routing/local-failover-route",
        json={"task_id": "   ", "complexity_score": 0.3},
    )
    assert bad.status_code == 422
