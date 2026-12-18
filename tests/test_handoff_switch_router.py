"""Tests for ModelHandoffSwitchRouter & Parallel Fan-Out Controller (v1.5.0)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prism_gate import AgentTurnSignals, ModelHandoffSwitchRouter
from prism_gate.gateway.app import create_app


def test_handoff_switch_decisions_and_cooldown_and_budget_cap() -> None:
    router = ModelHandoffSwitchRouter(
        confidence_floor=0.72,
        high_risk_confidence_floor=0.88,
        max_tool_errors_before_handoff=2,
        anti_oscillation_cooldown_turns=2,
        workflow_budget_cap_usd=0.20,
        small_cpm_usd=0.30,
        frontier_cpm_usd=15.00,
    )

    # 1. Confident low-risk turn stays on small tier
    ok = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-1",
            small_model_confidence=0.86,
            estimated_turn_tokens=2000,
        )
    )
    assert ok.selected_tier == "small_local"
    assert ok.trigger_reason == "CONFIDENT_SMALL_EXECUTION"
    assert ok.escalation_allowed is False
    assert ok.anti_oscillation_active is False

    # 2. Low-confidence turn outside cooldown escalates to frontier
    esc = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-2",
            small_model_confidence=0.58,
            estimated_turn_tokens=2000,
            turns_since_last_handoff=5,
        )
    )
    assert esc.selected_tier == "frontier_escalation"
    assert esc.trigger_reason == "LOW_CONFIDENCE_HANDOFF"
    assert esc.escalation_allowed is True
    assert esc.projected_turn_cost_usd == pytest.approx(0.03, abs=1e-6)

    # 3. High-risk domain with 0.80 confidence (<0.88) escalates when cooldown clear
    high_risk = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-3",
            small_model_confidence=0.80,
            domain_risk_tier="high",
            turns_since_last_handoff=3,
        )
    )
    assert high_risk.selected_tier == "frontier_escalation"
    assert high_risk.trigger_reason == "HIGH_RISK_LOW_CONFIDENCE"

    # 4. Soft dip inside anti-oscillation cooldown stays on small tier
    cooled = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-4",
            small_model_confidence=0.60,
            turns_since_last_handoff=1,
        )
    )
    assert cooled.selected_tier == "small_local"
    assert cooled.trigger_reason == "COOLDOWN_DEFERRED_TO_SMALL"
    assert cooled.anti_oscillation_active is True

    # 5. Hard schema validation failure bypasses cooldown
    schema_fail = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-5",
            small_model_confidence=0.92,
            schema_validation_failed=True,
            turns_since_last_handoff=0,
        )
    )
    assert schema_fail.selected_tier == "frontier_escalation"
    assert schema_fail.trigger_reason == "SCHEMA_VALIDATION_FAILURE"

    # 6. Tool error cascade bypasses cooldown
    tool_fail = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-6",
            small_model_confidence=0.90,
            tool_error_count=2,
            turns_since_last_handoff=0,
        )
    )
    assert tool_fail.selected_tier == "frontier_escalation"
    assert tool_fail.trigger_reason == "TOOL_ERROR_CASCADE"

    # 7. Hard workflow budget cap clamps escalation to small tier
    clamped = router.decide_turn_handoff(
        AgentTurnSignals(
            turn_id="t-7",
            small_model_confidence=0.40,
            estimated_turn_tokens=4000,
            workflow_spend_so_far_usd=0.18,
            turns_since_last_handoff=10,
        )
    )
    assert clamped.selected_tier == "budget_clamped_small"
    assert clamped.trigger_reason == "BUDGET_CAP_CLAMPED_FROM_LOW_CONFIDENCE_HANDOFF"
    assert clamped.escalation_allowed is False


def test_fanout_vs_frontier_comparison_and_domain_accuracy_floor() -> None:
    router = ModelHandoffSwitchRouter(small_cpm_usd=0.30, frontier_cpm_usd=15.00)

    # Research/legal domain where 4 cheap agents beat accuracy floor at massive cost & latency win
    win = router.compare_fanout_vs_frontier(
        parallel_workers=4,
        small_worker_tokens=4000,
        synthesis_tokens=1500,
        frontier_single_tokens=12000,
        small_worker_latency_ms=900.0,
        synthesis_latency_ms=300.0,
        frontier_latency_ms=3600.0,
        expected_parallel_pass_rate=0.74,
        min_domain_accuracy_floor=0.65,
    )
    assert win.meets_accuracy_floor is True
    assert win.recommended_topology == "parallel_small_fanout"
    assert win.cost_reduction_pct > 95.0
    assert win.wall_clock_speedup == pytest.approx(3.0, abs=1e-4)

    # Strict domain (e.g. finance) where parallel small pass rate drops below domain floor
    fallback = router.compare_fanout_vs_frontier(
        parallel_workers=4,
        expected_parallel_pass_rate=0.48,
        min_domain_accuracy_floor=0.75,
    )
    assert fallback.meets_accuracy_floor is False
    assert fallback.recommended_topology == "single_frontier"


def test_handoff_router_validation_errors() -> None:
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(confidence_floor=1.0)
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(confidence_floor=0.80, high_risk_confidence_floor=0.70)
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(max_tool_errors_before_handoff=0)
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(anti_oscillation_cooldown_turns=-1)
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(workflow_budget_cap_usd=0.0)
    with pytest.raises(ValueError):
        ModelHandoffSwitchRouter(small_cpm_usd=10.0, frontier_cpm_usd=5.0)

    router = ModelHandoffSwitchRouter()
    with pytest.raises(ValueError):
        router.decide_turn_handoff(AgentTurnSignals(turn_id="  ", small_model_confidence=0.8))
    with pytest.raises(ValueError):
        router.decide_turn_handoff(AgentTurnSignals(turn_id="t1", small_model_confidence=1.2))
    with pytest.raises(ValueError):
        router.decide_turn_handoff(
            AgentTurnSignals(turn_id="t1", small_model_confidence=0.8, tool_error_count=-1)
        )
    with pytest.raises(ValueError):
        router.decide_turn_handoff(
            AgentTurnSignals(turn_id="t1", small_model_confidence=0.8, estimated_turn_tokens=0)
        )
    with pytest.raises(ValueError):
        router.decide_turn_handoff(
            AgentTurnSignals(turn_id="t1", small_model_confidence=0.8, turns_since_last_handoff=-1)
        )
    with pytest.raises(ValueError):
        router.decide_turn_handoff(
            AgentTurnSignals(
                turn_id="t1", small_model_confidence=0.8, workflow_spend_so_far_usd=-0.1
            )
        )
    with pytest.raises(ValueError):
        router.compare_fanout_vs_frontier(parallel_workers=1)
    with pytest.raises(ValueError):
        router.compare_fanout_vs_frontier(small_worker_tokens=0)
    with pytest.raises(ValueError):
        router.compare_fanout_vs_frontier(small_worker_latency_ms=0.0)
    with pytest.raises(ValueError):
        router.compare_fanout_vs_frontier(expected_parallel_pass_rate=1.5)
    with pytest.raises(ValueError):
        router.compare_fanout_vs_frontier(min_domain_accuracy_floor=-0.1)


def test_handoff_switch_fastapi_endpoint() -> None:
    client = TestClient(create_app())
    ok = client.post(
        "/api/v1/routing/handoff-switch",
        json={
            "turn_id": "turn-42",
            "small_model_confidence": 0.62,
            "tool_error_count": 0,
            "schema_validation_failed": False,
            "consecutive_retries": 0,
            "domain_risk_tier": "medium",
            "estimated_turn_tokens": 3000,
            "turns_since_last_handoff": 4,
            "workflow_spend_so_far_usd": 0.05,
            "parallel_workers": 4,
            "expected_parallel_pass_rate": 0.74,
            "min_domain_accuracy_floor": 0.65,
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["handoff_decision"]["selected_tier"] == "frontier_escalation"
    assert body["handoff_decision"]["trigger_reason"] == "LOW_CONFIDENCE_HANDOFF"
    assert body["fanout_comparison"]["recommended_topology"] == "parallel_small_fanout"
    assert body["fanout_comparison"]["cost_reduction_pct"] > 90.0
