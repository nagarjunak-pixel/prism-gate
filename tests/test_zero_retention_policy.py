"""Tests for ZeroRetentionPolicyRouter and /api/v1/routing/zero-retention endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prism_gate.gateway.app import create_app
from prism_gate.routing.zero_retention_policy import (
    EndpointRetentionProfile,
    ZeroRetentionPolicyRouter,
)


def test_zero_retention_router_classifies_and_blocks_telemetry() -> None:
    router = ZeroRetentionPolicyRouter()

    pub = router.route("Explain HTTP/2 stream multiplexing in plain terms.")
    assert pub.payload_classification == "PUBLIC_GENERAL"
    assert pub.enforced_zero_retention is False
    assert pub.selected_endpoint_id == "cloud-fast-telemetry"
    assert pub.blocked_telemetry_endpoints == ()

    pii = router.route("Verify wire transfer for customer@acme.org to DE89370400440532013000.")
    assert pii.payload_classification == "REGULATED_PII"
    assert pii.enforced_zero_retention is True
    assert "cloud-fast-telemetry" in pii.blocked_telemetry_endpoints
    assert "cloud-frontier-ephemeral30d" in pii.blocked_telemetry_endpoints
    assert pii.selected_endpoint_id == "cloud-enterprise-zdr"
    assert pii.used_local_ternary_failover is False

    src = router.route("diff --git a/auth.py b/auth.py\n@@ -10,4 +10,6 @@\nCheck SSN 123-45-6789")
    assert src.payload_classification == "PROPRIETARY_SOURCE"
    assert src.enforced_zero_retention is True
    assert src.selected_endpoint_id == "cloud-enterprise-zdr"

    sov = router.route(
        "Summarize quarterly procurement ledger.",
        sovereign_tenant=True,
    )
    assert sov.payload_classification == "SOVEREIGN_TENANCY"
    assert sov.used_local_ternary_failover is True
    assert sov.selected_model_id == "bonsai-27b-ternary-5.9gb"
    assert sov.memory_footprint_gb == pytest.approx(5.9)

    airgap = router.route(
        "Run offline diagnostics.",
        offline_airgapped=True,
    )
    assert airgap.used_local_ternary_failover is True
    assert airgap.selected_endpoint_id == "edge-ternary-local"


def test_zero_retention_router_validation_and_vram_guards() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ZeroRetentionPolicyRouter(endpoints=())

    router = ZeroRetentionPolicyRouter(
        endpoints=(
            EndpointRetentionProfile(
                endpoint_id="local-no-tools",
                model_id="tiny-ternary",
                data_retention="zero",
                is_local_ternary=True,
                memory_footprint_gb=4.0,
                supports_tool_calling=False,
            ),
            EndpointRetentionProfile(
                endpoint_id="local-8gb",
                model_id="mid-ternary",
                data_retention="zero",
                is_local_ternary=True,
                memory_footprint_gb=7.5,
                supports_tool_calling=True,
            ),
        )
    )
    with pytest.raises(ValueError, match="No compliant endpoint"):
        router.route("Offline tool task", offline_airgapped=True, max_local_vram_gb=6.0)

    ok_no_tools = router.route(
        "Offline summarize",
        offline_airgapped=True,
        require_tool_calling=False,
        max_local_vram_gb=6.0,
    )
    assert ok_no_tools.selected_endpoint_id == "local-no-tools"

    with pytest.raises(ValueError, match="non-empty"):
        router.route("   ")
    with pytest.raises(ValueError, match="positive"):
        router.route("Valid prompt", max_local_vram_gb=0.0)


def test_zero_retention_gateway_endpoint() -> None:
    client = TestClient(create_app())
    r = client.post(
        "/api/v1/routing/zero-retention",
        json={
            "prompt": "Audit payroll export for jane.doe@corp.io",
            "sovereign_tenant": True,
            "max_local_vram_gb": 6.0,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["enforced_zero_retention"] is True
    assert body["used_local_ternary_failover"] is True
    assert body["selected_model_id"] == "bonsai-27b-ternary-5.9gb"

    r_err = client.post(
        "/api/v1/routing/zero-retention",
        json={"prompt": "   "},
    )
    assert r_err.status_code == 422
