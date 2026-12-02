"""Zero-retention policy router with sub-6 GB ternary local failover.

Prevents regulated PII, proprietary source code, and sovereign-tenant tool payloads from
traversing telemetry-retaining model endpoints. Supports air-gapped or sovereign failover
to compact 1.58-bit / ternary local tool-calling endpoints (``<6 GB`` VRAM footprint).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

RetentionMode = Literal["zero", "ephemeral_30d", "telemetry_retained"]
PayloadClassification = Literal[
    "PUBLIC_GENERAL",
    "REGULATED_PII",
    "PROPRIETARY_SOURCE",
    "SOVEREIGN_TENANCY",
]

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_OR_CARD_RE = re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|(?:\d[ -]*?){13,16})\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_SECRET_OR_SOURCE_RE = re.compile(
    r"(?:BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|"
    r"AKIA[0-9A-Z]{16}|diff --git |@@ -\d+,\d+ \+\d+,\d+ @@)"
)


@dataclass(frozen=True, slots=True)
class EndpointRetentionProfile:
    """Retention posture and hardware envelope of an upstream or local endpoint."""

    endpoint_id: str
    model_id: str
    data_retention: RetentionMode
    is_local_ternary: bool = False
    memory_footprint_gb: float = 0.0
    supports_tool_calling: bool = True
    cost_per_1k_tokens_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class ZeroRetentionRouteVerdict:
    """Auditable routing decision enforcing zero data retention when required."""

    selected_endpoint_id: str
    selected_model_id: str
    payload_classification: PayloadClassification
    blocked_telemetry_endpoints: tuple[str, ...]
    enforced_zero_retention: bool
    used_local_ternary_failover: bool
    memory_footprint_gb: float
    matched_signals: tuple[str, ...]


DEFAULT_RETENTION_ENDPOINTS: tuple[EndpointRetentionProfile, ...] = (
    EndpointRetentionProfile(
        endpoint_id="cloud-fast-telemetry",
        model_id="gpt-4o-mini-telemetry",
        data_retention="telemetry_retained",
        is_local_ternary=False,
        memory_footprint_gb=0.0,
        supports_tool_calling=True,
        cost_per_1k_tokens_usd=0.00015,
    ),
    EndpointRetentionProfile(
        endpoint_id="cloud-frontier-ephemeral30d",
        model_id="claude-sonnet-4-ephemeral",
        data_retention="ephemeral_30d",
        is_local_ternary=False,
        memory_footprint_gb=0.0,
        supports_tool_calling=True,
        cost_per_1k_tokens_usd=0.0030,
    ),
    EndpointRetentionProfile(
        endpoint_id="cloud-enterprise-zdr",
        model_id="vertex-gemini-2.5-pro-zdr",
        data_retention="zero",
        is_local_ternary=False,
        memory_footprint_gb=0.0,
        supports_tool_calling=True,
        cost_per_1k_tokens_usd=0.0025,
    ),
    EndpointRetentionProfile(
        endpoint_id="edge-ternary-local",
        model_id="bonsai-27b-ternary-5.9gb",
        data_retention="zero",
        is_local_ternary=True,
        memory_footprint_gb=5.9,
        supports_tool_calling=True,
        cost_per_1k_tokens_usd=0.0,
    ),
)


class ZeroRetentionPolicyRouter:
    """Selects compliant endpoints under zero-retention and air-gapped VRAM budgets."""

    def __init__(
        self,
        endpoints: Sequence[EndpointRetentionProfile] = DEFAULT_RETENTION_ENDPOINTS,
    ) -> None:
        if not endpoints:
            raise ValueError("endpoints must be non-empty")
        self._endpoints = tuple(endpoints)

    @staticmethod
    def classify_payload(
        prompt: str,
        *,
        sovereign_tenant: bool = False,
    ) -> tuple[PayloadClassification, tuple[str, ...]]:
        """Classify sensitivity signals in prompt or serialized tool arguments."""
        if not prompt.strip():
            raise ValueError("prompt must be non-empty")

        signals: list[str] = []
        if sovereign_tenant:
            signals.append("sovereign_tenant_policy")
        if _SECRET_OR_SOURCE_RE.search(prompt):
            signals.append("proprietary_source_or_key")
        if _EMAIL_RE.search(prompt):
            signals.append("email_identifier")
        if _SSN_OR_CARD_RE.search(prompt):
            signals.append("card_or_national_id")
        if _IBAN_RE.search(prompt):
            signals.append("iban_account")

        if sovereign_tenant:
            return "SOVEREIGN_TENANCY", tuple(signals)
        if "proprietary_source_or_key" in signals:
            return "PROPRIETARY_SOURCE", tuple(signals)
        if signals:
            return "REGULATED_PII", tuple(signals)
        return "PUBLIC_GENERAL", ()

    def route(
        self,
        prompt: str,
        *,
        sovereign_tenant: bool = False,
        require_zero_retention: bool = False,
        offline_airgapped: bool = False,
        require_tool_calling: bool = True,
        max_local_vram_gb: float = 6.0,
    ) -> ZeroRetentionRouteVerdict:
        """Select a retention-compliant endpoint or compact local ternary failover."""
        if max_local_vram_gb <= 0.0:
            raise ValueError("max_local_vram_gb must be positive")

        classification, signals = self.classify_payload(prompt, sovereign_tenant=sovereign_tenant)
        must_enforce_zdr = (
            classification != "PUBLIC_GENERAL" or require_zero_retention or offline_airgapped
        )

        blocked: list[str] = []
        candidates: list[EndpointRetentionProfile] = []
        for ep in self._endpoints:
            if require_tool_calling and not ep.supports_tool_calling:
                continue
            if must_enforce_zdr and ep.data_retention != "zero":
                blocked.append(ep.endpoint_id)
                continue
            if offline_airgapped and not ep.is_local_ternary:
                blocked.append(ep.endpoint_id)
                continue
            if ep.is_local_ternary and ep.memory_footprint_gb > max_local_vram_gb:
                continue
            candidates.append(ep)

        if not candidates:
            raise ValueError("No compliant endpoint satisfies zero-retention and VRAM constraints")

        # Prefer local ternary on air-gapped or sovereign tenancy; else lowest compliant cost.
        if offline_airgapped or classification == "SOVEREIGN_TENANCY":
            candidates.sort(
                key=lambda e: (not e.is_local_ternary, e.cost_per_1k_tokens_usd, e.endpoint_id)
            )
        else:
            candidates.sort(
                key=lambda e: (e.is_local_ternary, e.cost_per_1k_tokens_usd, e.endpoint_id)
            )

        chosen = candidates[0]
        return ZeroRetentionRouteVerdict(
            selected_endpoint_id=chosen.endpoint_id,
            selected_model_id=chosen.model_id,
            payload_classification=classification,
            blocked_telemetry_endpoints=tuple(blocked),
            enforced_zero_retention=must_enforce_zdr,
            used_local_ternary_failover=chosen.is_local_ternary,
            memory_footprint_gb=chosen.memory_footprint_gb,
            matched_signals=signals,
        )
