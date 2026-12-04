"""Tests for CADENCE SLA-slack speculation controller & verified workflow unit economics."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prism_gate import (
    CadenceSpeculationController,
    CoBatchedTenantSlot,
    compute_workflow_unit_economics,
)
from prism_gate.gateway.app import create_app


def test_cadence_prevents_cobatch_sla_externality() -> None:
    ctrl = CadenceSpeculationController(
        base_step_ms=12.0,
        verify_cost_per_token_ms=1.0,
        batch_interference_slope=0.25,
        max_draft_k=6,
        safety_headroom_ratio=0.90,
        min_marginal_acceptance=0.20,
    )
    slots = [
        CoBatchedTenantSlot(
            request_id="req-spec",
            target_itl_ms=32.0,
            speculative_eligible=True,
            draft_acceptance_alpha=0.80,
        ),
        CoBatchedTenantSlot(
            request_id="req-tight-interactive",
            target_itl_ms=17.5,
            elapsed_step_budget_ms=1.0,
            speculative_eligible=False,
        ),
    ]
    decision = ctrl.plan_step(slots)
    assert decision.tightest_request_id == "req-tight-interactive"
    assert decision.would_static_k_violate_sla is True
    assert decision.draft_k == 2
    assert decision.mode == "BOUNDED_SPECULATION"
    assert decision.estimated_step_ms <= 17.5 - 1.0
    assert decision.expected_tokens_per_step > 1.0


def test_cadence_bypass_when_no_slack_or_no_eligible_slots() -> None:
    ctrl = CadenceSpeculationController(base_step_ms=14.0, verify_cost_per_token_ms=1.0)
    tight = [
        CoBatchedTenantSlot(
            request_id="tight-1",
            target_itl_ms=15.0,
            speculative_eligible=True,
        )
    ]
    res_tight = ctrl.plan_step(tight)
    assert res_tight.draft_k == 0
    assert res_tight.mode == "BYPASS_SPECULATION"
    assert res_tight.expected_tokens_per_step == 1.0

    non_eligible = [
        CoBatchedTenantSlot(
            request_id="plain-1",
            target_itl_ms=40.0,
            speculative_eligible=False,
        )
    ]
    res_plain = ctrl.plan_step(non_eligible)
    assert res_plain.draft_k == 0
    assert res_plain.mode == "BYPASS_SPECULATION"
    assert res_plain.would_static_k_violate_sla is False


def test_cadence_alpha_edge_cases_zero_and_one() -> None:
    ctrl = CadenceSpeculationController(
        base_step_ms=10.0,
        verify_cost_per_token_ms=0.8,
        max_draft_k=5,
    )
    zero_alpha = ctrl.plan_step(
        [
            CoBatchedTenantSlot(
                request_id="r0",
                target_itl_ms=40.0,
                speculative_eligible=True,
                draft_acceptance_alpha=0.0,
            )
        ]
    )
    assert zero_alpha.draft_k == 0
    assert zero_alpha.mode == "BYPASS_SPECULATION"

    one_alpha = ctrl.plan_step(
        [
            CoBatchedTenantSlot(
                request_id="r1",
                target_itl_ms=40.0,
                speculative_eligible=True,
                draft_acceptance_alpha=1.0,
            )
        ]
    )
    assert one_alpha.draft_k == 5
    assert one_alpha.mode == "MAX_SPECULATION"
    assert one_alpha.expected_tokens_per_step == 6.0


def test_cadence_validation_errors() -> None:
    with pytest.raises(ValueError):
        CadenceSpeculationController(base_step_ms=0.0)
    with pytest.raises(ValueError):
        CadenceSpeculationController(verify_cost_per_token_ms=-1.0)
    with pytest.raises(ValueError):
        CadenceSpeculationController(batch_interference_slope=-0.1)
    with pytest.raises(ValueError):
        CadenceSpeculationController(max_draft_k=0)
    with pytest.raises(ValueError):
        CadenceSpeculationController(safety_headroom_ratio=0.4)
    with pytest.raises(ValueError):
        CadenceSpeculationController(min_marginal_acceptance=0.01)

    ctrl = CadenceSpeculationController()
    with pytest.raises(ValueError):
        ctrl.plan_step([])
    with pytest.raises(ValueError):
        ctrl.plan_step([CoBatchedTenantSlot(request_id=" ", target_itl_ms=20.0)])
    with pytest.raises(ValueError):
        ctrl.plan_step([CoBatchedTenantSlot(request_id="a", target_itl_ms=0.0)])
    with pytest.raises(ValueError):
        ctrl.plan_step(
            [CoBatchedTenantSlot(request_id="a", target_itl_ms=20.0, elapsed_step_budget_ms=-1.0)]
        )
    with pytest.raises(ValueError):
        ctrl.plan_step(
            [CoBatchedTenantSlot(request_id="a", target_itl_ms=20.0, draft_acceptance_alpha=1.2)]
        )


def test_workflow_unit_economics_and_validation() -> None:
    econ = compute_workflow_unit_economics(
        total_workflows=100,
        verified_completed_workflows=80,
        token_spend_usd=4.0,
        retry_token_spend_usd=1.2,
        gateway_cache_savings_usd=0.8,
        human_escalations=5,
        cost_per_human_escalation_usd=15.0,
        manual_baseline_cost_per_workflow_usd=10.0,
    )
    # Net compute = 4.0 + 1.2 - 0.8 = 4.4; escalations = 75.0 -> gross = 79.4 -> 0.9925/verified
    assert econ.gross_ai_run_cost_usd == pytest.approx(79.4)
    assert econ.cost_per_verified_workflow_usd == pytest.approx(0.9925)
    assert econ.naive_token_cost_per_attempt_usd == pytest.approx(0.04)
    assert econ.unit_cost_understatement_multiple == pytest.approx(24.8125)
    assert econ.net_margin_vs_manual_pct == pytest.approx(90.075)

    zero_tok = compute_workflow_unit_economics(
        total_workflows=10,
        verified_completed_workflows=10,
        token_spend_usd=0.0,
    )
    assert zero_tok.unit_cost_understatement_multiple == 1.0

    with pytest.raises(ValueError):
        compute_workflow_unit_economics(
            total_workflows=0,
            verified_completed_workflows=1,
            token_spend_usd=1.0,
        )
    with pytest.raises(ValueError):
        compute_workflow_unit_economics(
            total_workflows=10,
            verified_completed_workflows=12,
            token_spend_usd=1.0,
        )
    with pytest.raises(ValueError):
        compute_workflow_unit_economics(
            total_workflows=10,
            verified_completed_workflows=8,
            token_spend_usd=-1.0,
        )
    with pytest.raises(ValueError):
        compute_workflow_unit_economics(
            total_workflows=10,
            verified_completed_workflows=8,
            token_spend_usd=1.0,
            human_escalations=-1,
        )
    with pytest.raises(ValueError):
        compute_workflow_unit_economics(
            total_workflows=10,
            verified_completed_workflows=8,
            token_spend_usd=1.0,
            manual_baseline_cost_per_workflow_usd=0.0,
        )


def test_cadence_step_fastapi_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/api/v1/routing/cadence-step",
        json={
            "co_batch": [
                {
                    "request_id": "spec-1",
                    "target_itl_ms": 30.0,
                    "speculative_eligible": True,
                    "draft_acceptance_alpha": 0.78,
                },
                {
                    "request_id": "interactive-2",
                    "target_itl_ms": 18.0,
                    "elapsed_step_budget_ms": 1.0,
                    "speculative_eligible": False,
                },
            ],
            "total_workflows": 100,
            "verified_completed_workflows": 90,
            "token_spend_usd": 5.0,
            "retry_token_spend_usd": 0.8,
            "gateway_cache_savings_usd": 1.0,
            "human_escalations": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tightest_request_id"] == "interactive-2"
    assert body["draft_k"] >= 1
    assert body["unit_economics"]["cost_per_verified_workflow_usd"] > 0

    bad = client.post(
        "/api/v1/routing/cadence-step",
        json={
            "co_batch": [{"request_id": "x", "target_itl_ms": 25.0}],
            "total_workflows": 5,
            "verified_completed_workflows": 9,
        },
    )
    assert bad.status_code == 422
