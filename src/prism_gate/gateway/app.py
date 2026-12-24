"""OpenAI-Compatible Async REST + Server-Sent Events (SSE) Streaming Gateway.

Exposes:
- `POST /v1/chat/completions` (JSON completion & `text/event-stream` SSE streaming)
- `GET  /v1/models` (OpenAI model discovery)
- `GET  /api/v1/overview` (Control-plane telemetry, Vegas metrics, FinOps & Drift)
- `POST /api/v1/evals/faithfulness` (Online atomic claim-faithfulness judge)
- `POST /api/v1/drift/analyze` (PSI + Jensen-Shannon distribution shift lab)
- `POST /api/v1/benchmarks/load` (In-process mixed-priority load test harness)
- `GET  /metrics` (Prometheus text exposition v0.0.4)
- `GET  /` (Serves built `ui/dist/index.html` when present, clean JSON fallback otherwise)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from prism_gate import __version__
from prism_gate.benchmarks.load_harness import LoadBenchmarkHarness
from prism_gate.gateway.engine import GatewayRejectedError, PrismGateEngine
from prism_gate.providers.upstreams import HTTPUpstreamProvider, UpstreamProvider
from prism_gate.routing.bounded_decision_router import (
    BoundedDecisionRouter,
    SignedBillingReceipt,
    compute_pipeaxes_slice_plan,
)
from prism_gate.routing.cadence_speculation_controller import (
    CadenceSpeculationController,
    CoBatchedTenantSlot,
    compute_workflow_unit_economics,
)
from prism_gate.routing.cascade_router import MODEL_CATALOG
from prism_gate.routing.coe_profiler import CoECapacityAndToolLatencyProfiler
from prism_gate.routing.handoff_switch_router import (
    AgentTurnSignals,
    ModelHandoffSwitchRouter,
)
from prism_gate.routing.local_worker_failover_router import (
    LocalFailoverRequest,
    LocalWorkerFailoverRouter,
)
from prism_gate.routing.zero_retention_policy import ZeroRetentionPolicyRouter
from prism_gate.types import (
    BenchmarkRequest,
    BenchmarkSummary,
    ChatCompletionRequest,
    DriftAnalyzeRequest,
    DriftReport,
    FaithfulnessReport,
    FaithfulnessRequest,
    GatewayOverview,
)


class BoundedDecisionRequest(BaseModel):
    options: list[str] = Field(min_length=2)
    logits: list[float] = Field(min_length=2)
    prompt_tokens: int = Field(default=4096, ge=1)
    ttft_slo_ms: float = Field(default=600.0, gt=20.0)


class ZeroRetentionRouteRequest(BaseModel):
    prompt: str = Field(min_length=1)
    sovereign_tenant: bool = False
    require_zero_retention: bool = False
    offline_airgapped: bool = False
    require_tool_calling: bool = True
    max_local_vram_gb: float = Field(default=6.0, gt=0.0)


class CoBatchedSlotPayload(BaseModel):
    request_id: str = Field(min_length=1)
    target_itl_ms: float = Field(gt=0.0)
    elapsed_step_budget_ms: float = Field(default=0.0, ge=0.0)
    speculative_eligible: bool = False
    draft_acceptance_alpha: float = Field(default=0.72, ge=0.0, le=1.0)


class CadenceStepRequest(BaseModel):
    co_batch: list[CoBatchedSlotPayload] = Field(min_length=1)
    base_step_ms: float = Field(default=12.0, gt=0.0)
    verify_cost_per_token_ms: float = Field(default=0.85, gt=0.0)
    max_draft_k: int = Field(default=6, ge=1, le=16)
    total_workflows: int = Field(default=100, ge=1)
    verified_completed_workflows: int = Field(default=92, ge=1)
    token_spend_usd: float = Field(default=4.20, ge=0.0)
    retry_token_spend_usd: float = Field(default=0.65, ge=0.0)
    gateway_cache_savings_usd: float = Field(default=0.95, ge=0.0)
    human_escalations: int = Field(default=4, ge=0)


class CoEProfileRequest(BaseModel):
    baseline_inference_ms: float = Field(default=1800.0, gt=0.0)
    mcp_tool_ms: float = Field(default=400.0, ge=0.0)
    inference_speedup_factor: float = Field(default=10.0, ge=1.0)
    concurrent_users: int = Field(default=64, ge=1, le=128)
    num_gpus: int = Field(default=4, ge=1, le=64)
    single_user_median_ms: float = Field(default=420.0, gt=0.0)


class HandoffSwitchRequest(BaseModel):
    turn_id: str = Field(min_length=1)
    small_model_confidence: float = Field(ge=0.0, le=1.0)
    tool_error_count: int = Field(default=0, ge=0)
    schema_validation_failed: bool = False
    consecutive_retries: int = Field(default=0, ge=0)
    domain_risk_tier: Literal["low", "medium", "high"] = "low"
    estimated_turn_tokens: int = Field(default=2000, ge=1)
    turns_since_last_handoff: int = Field(default=99, ge=0)
    workflow_spend_so_far_usd: float = Field(default=0.0, ge=0.0)
    parallel_workers: int = Field(default=4, ge=2, le=16)
    expected_parallel_pass_rate: float = Field(default=0.74, ge=0.0, le=1.0)
    min_domain_accuracy_floor: float = Field(default=0.65, ge=0.0, le=1.0)


class LocalFailoverRoutePayload(BaseModel):
    task_id: str = Field(min_length=1)
    estimated_context_tokens: int = Field(default=4096, ge=1)
    complexity_score: float = Field(ge=0.0, le=1.0)
    available_local_memory_gb: float = Field(default=64.0, ge=0.0)
    requires_zero_retention: bool = False
    min_pass_rate_floor: float = Field(default=0.65, ge=0.0, le=1.0)
    max_latency_ms: float = Field(default=5000.0, gt=0.0)
    preferred_endpoint_id: str | None = None
    estimated_total_tokens: int = Field(default=2400, ge=1)
    retry_count: int = Field(default=0, ge=0)
    verification_passed: bool = True
    manual_escalation_cost_usd: float = Field(default=0.25, ge=0.0)


def _default_ui_dist() -> Path:
    env_override = os.environ.get("PRISM_UI_DIST_DIR")
    if env_override:
        return Path(env_override)
    # src/prism_gate/gateway/app.py -> repo_root/ui/dist
    return Path(__file__).resolve().parents[3] / "ui" / "dist"


def _build_default_engine() -> PrismGateEngine:
    upstream_url = os.environ.get("PRISM_UPSTREAM_BASE_URL", "").strip()
    upstream: UpstreamProvider | None = None
    if upstream_url:
        upstream = HTTPUpstreamProvider(
            upstream_url,
            api_key=os.environ.get("PRISM_UPSTREAM_API_KEY", ""),
        )
    return PrismGateEngine(upstream=upstream)


def create_app(
    *,
    engine: PrismGateEngine | None = None,
    ui_dist_dir: Path | None = None,
) -> FastAPI:
    """Construct configured FastAPI gateway instance."""
    gate_engine = engine or _build_default_engine()
    resolved_ui = ui_dist_dir if ui_dist_dir is not None else _default_ui_dist()

    application = FastAPI(
        title="PrismGate — Multi-Tenant LLM Inference Gateway",
        version=__version__,
        description=(
            "High-throughput OpenAI-compatible LLM inference gateway with TCP-Vegas "
            "adaptive concurrency, complexity cascade routing, online claim-faithfulness "
            "verification, and PSI/Jensen-Shannon drift detection."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.engine = gate_engine

    @application.exception_handler(GatewayRejectedError)
    async def _handle_gateway_rejected(
        _req: Any,
        exc: GatewayRejectedError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            headers={"Retry-After": f"{exc.retry_after_seconds:.2f}"},
            content={
                "error": {
                    "message": exc.message,
                    "type": "prism_gate_admission_error",
                    "code": exc.reason,
                }
            },
        )

    @application.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "prism-gate", "version": __version__}

    @application.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        data = [
            {
                "id": "prism-auto",
                "object": "model",
                "owned_by": "prism-gate",
                "tier": "AUTO_CASCADE",
            },
            *(
                {
                    "id": spec.model_id,
                    "object": "model",
                    "owned_by": "prism-gate",
                    "tier": spec.tier.value,
                    "cost_per_1k_input_usd": spec.cost_per_1k_input_usd,
                    "cost_per_1k_output_usd": spec.cost_per_1k_output_usd,
                }
                for spec in MODEL_CATALOG.values()
            ),
        ]
        return {"object": "list", "data": data}

    @application.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: ChatCompletionRequest) -> Response:
        if request.stream:
            initial_resp, sse_iterator = await gate_engine.prepare_sse_stream(request)
            return StreamingResponse(
                sse_iterator,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Prism-Selected-Model": initial_resp.prism_meta.selected_model,
                    "X-Prism-Selected-Tier": initial_resp.prism_meta.selected_tier.value,
                    "X-Prism-Cache-Hit": str(initial_resp.prism_meta.cache_hit).lower(),
                },
            )

        sync_resp = await gate_engine.complete(request)
        return JSONResponse(
            status_code=200,
            headers={
                "X-Prism-Selected-Model": sync_resp.prism_meta.selected_model,
                "X-Prism-Selected-Tier": sync_resp.prism_meta.selected_tier.value,
                "X-Prism-Cache-Hit": str(sync_resp.prism_meta.cache_hit).lower(),
            },
            content=sync_resp.model_dump(mode="json"),
        )

    @application.get("/api/v1/overview", response_model=GatewayOverview)
    async def api_overview() -> GatewayOverview:
        return gate_engine.overview()

    @application.post("/api/v1/evals/faithfulness", response_model=FaithfulnessReport)
    async def api_eval_faithfulness(payload: FaithfulnessRequest) -> FaithfulnessReport:
        return gate_engine.faithfulness_judge.evaluate(
            completion=payload.completion,
            context_chunks=payload.context_chunks,
        )

    @application.post("/api/v1/drift/analyze", response_model=DriftReport)
    async def api_drift_analyze(payload: DriftAnalyzeRequest) -> DriftReport:
        return gate_engine.drift_analyzer.analyze_request(payload)

    @application.post("/api/v1/benchmarks/load", response_model=BenchmarkSummary)
    async def api_run_benchmark(payload: BenchmarkRequest) -> BenchmarkSummary:
        harness = LoadBenchmarkHarness(engine=gate_engine)
        return await harness.run(
            requests=payload.requests,
            concurrency=payload.concurrency,
            inject_congestion_spike=payload.inject_congestion_spike,
        )

    @application.post("/api/v1/routing/bounded-decision")
    async def api_bounded_decision(payload: BoundedDecisionRequest) -> dict[str, Any]:
        router = BoundedDecisionRouter()
        try:
            verdict = router.evaluate(payload.options, payload.logits)
            slice_plan = compute_pipeaxes_slice_plan(
                prompt_tokens=payload.prompt_tokens,
                ttft_slo_ms=payload.ttft_slo_ms,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        receipt = SignedBillingReceipt.issue(
            signing_key=b"prism-gate-billing-receipt-hmac-v1",
            request_id="bounded-dec",
            model_id=verdict.route,
            prompt_tokens=payload.prompt_tokens,
            completion_chunks=(verdict.selected_option,),
        )
        return {
            "route": verdict.route,
            "selected_option": verdict.selected_option,
            "top1_top2_margin": verdict.top1_top2_margin,
            "normalized_entropy": verdict.normalized_entropy,
            "near_tie_bf16_risk": verdict.near_tie_bf16_risk,
            "slice_tokens": slice_plan.slice_tokens,
            "num_slices": slice_plan.num_slices,
            "estimated_short_req_p95_ttft_ms": slice_plan.estimated_short_req_p95_ttft_ms,
            "receipt_signature_hex": receipt.signature_hex,
        }

    @application.post("/api/v1/routing/zero-retention")
    async def api_zero_retention_route(payload: ZeroRetentionRouteRequest) -> dict[str, Any]:
        zdr_router = ZeroRetentionPolicyRouter()
        try:
            verdict = zdr_router.route(
                payload.prompt,
                sovereign_tenant=payload.sovereign_tenant,
                require_zero_retention=payload.require_zero_retention,
                offline_airgapped=payload.offline_airgapped,
                require_tool_calling=payload.require_tool_calling,
                max_local_vram_gb=payload.max_local_vram_gb,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "selected_endpoint_id": verdict.selected_endpoint_id,
            "selected_model_id": verdict.selected_model_id,
            "payload_classification": verdict.payload_classification,
            "blocked_telemetry_endpoints": list(verdict.blocked_telemetry_endpoints),
            "enforced_zero_retention": verdict.enforced_zero_retention,
            "used_local_ternary_failover": verdict.used_local_ternary_failover,
            "memory_footprint_gb": verdict.memory_footprint_gb,
            "matched_signals": list(verdict.matched_signals),
        }

    @application.post("/api/v1/routing/cadence-step")
    async def api_cadence_step(payload: CadenceStepRequest) -> dict[str, Any]:
        try:
            controller = CadenceSpeculationController(
                base_step_ms=payload.base_step_ms,
                verify_cost_per_token_ms=payload.verify_cost_per_token_ms,
                max_draft_k=payload.max_draft_k,
            )
            slots = [
                CoBatchedTenantSlot(
                    request_id=s.request_id,
                    target_itl_ms=s.target_itl_ms,
                    elapsed_step_budget_ms=s.elapsed_step_budget_ms,
                    speculative_eligible=s.speculative_eligible,
                    draft_acceptance_alpha=s.draft_acceptance_alpha,
                )
                for s in payload.co_batch
            ]
            step = controller.plan_step(slots)
            econ = compute_workflow_unit_economics(
                total_workflows=payload.total_workflows,
                verified_completed_workflows=payload.verified_completed_workflows,
                token_spend_usd=payload.token_spend_usd,
                retry_token_spend_usd=payload.retry_token_spend_usd,
                gateway_cache_savings_usd=payload.gateway_cache_savings_usd,
                human_escalations=payload.human_escalations,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "draft_k": step.draft_k,
            "mode": step.mode,
            "tightest_request_id": step.tightest_request_id,
            "tightest_remaining_budget_ms": step.tightest_remaining_budget_ms,
            "effective_verify_cost_ms": step.effective_verify_cost_ms,
            "estimated_step_ms": step.estimated_step_ms,
            "expected_tokens_per_step": step.expected_tokens_per_step,
            "would_static_k_violate_sla": step.would_static_k_violate_sla,
            "static_k_step_ms": step.static_k_step_ms,
            "unit_economics": {
                "cost_per_verified_workflow_usd": econ.cost_per_verified_workflow_usd,
                "naive_token_cost_per_attempt_usd": econ.naive_token_cost_per_attempt_usd,
                "unit_cost_understatement_multiple": econ.unit_cost_understatement_multiple,
                "verified_completion_rate": econ.verified_completion_rate,
                "net_margin_vs_manual_pct": econ.net_margin_vs_manual_pct,
            },
        }

    @application.post("/api/v1/routing/coe-profile")
    async def api_coe_profile(payload: CoEProfileRequest) -> dict[str, Any]:
        profiler = CoECapacityAndToolLatencyProfiler()
        try:
            turn = profiler.analyze_turn_bottleneck(
                baseline_inference_ms=payload.baseline_inference_ms,
                mcp_tool_ms=payload.mcp_tool_ms,
                inference_speedup_factor=payload.inference_speedup_factor,
            )
            cap = profiler.profile_coe_concurrency(
                concurrent_users=payload.concurrent_users,
                num_gpus=payload.num_gpus,
                single_user_median_ms=payload.single_user_median_ms,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "turn_bottleneck": {
                "baseline_tool_share_pct": turn.baseline_tool_share_pct,
                "accelerated_tool_share_pct": turn.accelerated_tool_share_pct,
                "end_to_end_speedup": turn.end_to_end_speedup,
                "tool_bottleneck_dominant": turn.tool_bottleneck_dominant,
                "recommended_action": turn.recommended_action,
            },
            "coe_capacity": {
                "concurrent_users": cap.concurrent_users,
                "num_gpus": cap.num_gpus,
                "effective_throughput_rps": cap.effective_throughput_rps,
                "throughput_scaling_multiple": cap.throughput_scaling_multiple,
                "estimated_median_latency_ms": cap.estimated_median_latency_ms,
                "within_interactive_slo": cap.within_interactive_slo,
            },
        }

    @application.post("/api/v1/routing/handoff-switch")
    async def api_handoff_switch(payload: HandoffSwitchRequest) -> dict[str, Any]:
        router = ModelHandoffSwitchRouter()
        try:
            decision = router.decide_turn_handoff(
                AgentTurnSignals(
                    turn_id=payload.turn_id,
                    small_model_confidence=payload.small_model_confidence,
                    tool_error_count=payload.tool_error_count,
                    schema_validation_failed=payload.schema_validation_failed,
                    consecutive_retries=payload.consecutive_retries,
                    domain_risk_tier=payload.domain_risk_tier,
                    estimated_turn_tokens=payload.estimated_turn_tokens,
                    turns_since_last_handoff=payload.turns_since_last_handoff,
                    workflow_spend_so_far_usd=payload.workflow_spend_so_far_usd,
                )
            )
            fanout = router.compare_fanout_vs_frontier(
                parallel_workers=payload.parallel_workers,
                expected_parallel_pass_rate=payload.expected_parallel_pass_rate,
                min_domain_accuracy_floor=payload.min_domain_accuracy_floor,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "handoff_decision": {
                "turn_id": decision.turn_id,
                "selected_tier": decision.selected_tier,
                "trigger_reason": decision.trigger_reason,
                "projected_turn_cost_usd": decision.projected_turn_cost_usd,
                "remaining_workflow_budget_usd": decision.remaining_workflow_budget_usd,
                "escalation_allowed": decision.escalation_allowed,
                "anti_oscillation_active": decision.anti_oscillation_active,
            },
            "fanout_comparison": {
                "parallel_workers": fanout.parallel_workers,
                "parallel_total_tokens": fanout.parallel_total_tokens,
                "frontier_single_tokens": fanout.frontier_single_tokens,
                "parallel_total_cost_usd": fanout.parallel_total_cost_usd,
                "frontier_single_cost_usd": fanout.frontier_single_cost_usd,
                "cost_reduction_pct": fanout.cost_reduction_pct,
                "parallel_wall_clock_ms": fanout.parallel_wall_clock_ms,
                "frontier_wall_clock_ms": fanout.frontier_wall_clock_ms,
                "wall_clock_speedup": fanout.wall_clock_speedup,
                "meets_accuracy_floor": fanout.meets_accuracy_floor,
                "recommended_topology": fanout.recommended_topology,
            },
        }

    @application.post("/api/v1/routing/local-failover-route")
    async def api_local_failover_route(payload: LocalFailoverRoutePayload) -> dict[str, Any]:
        router = LocalWorkerFailoverRouter()
        try:
            decision, span = router.route_and_record(
                LocalFailoverRequest(
                    task_id=payload.task_id,
                    estimated_context_tokens=payload.estimated_context_tokens,
                    complexity_score=payload.complexity_score,
                    available_local_memory_gb=payload.available_local_memory_gb,
                    requires_zero_retention=payload.requires_zero_retention,
                    min_pass_rate_floor=payload.min_pass_rate_floor,
                    max_latency_ms=payload.max_latency_ms,
                    preferred_endpoint_id=payload.preferred_endpoint_id,
                    estimated_total_tokens=payload.estimated_total_tokens,
                    retry_count=payload.retry_count,
                    verification_passed=payload.verification_passed,
                    manual_escalation_cost_usd=payload.manual_escalation_cost_usd,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "decision": {
                "task_id": decision.task_id,
                "status": decision.status,
                "primary_endpoint_id": (
                    decision.primary_endpoint.endpoint_id if decision.primary_endpoint else None
                ),
                "primary_tier": (
                    decision.primary_endpoint.tier if decision.primary_endpoint else None
                ),
                "failover_chain": list(decision.failover_chain),
                "failover_used": decision.failover_used,
                "distinct_providers_in_chain": decision.distinct_providers_in_chain,
                "blocked_reasons": decision.blocked_reasons,
            },
            "otel_span_attributes": span.to_otel_dict() if span else None,
        }

    @application.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=gate_engine.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    index_file = resolved_ui / "index.html"
    assets_dir = resolved_ui / "assets"
    if index_file.is_file() and assets_dir.is_dir():
        application.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="ui-assets",
        )

    @application.get("/", response_model=None)
    async def root() -> Response:
        if index_file.is_file():
            return FileResponse(str(index_file))
        return JSONResponse(
            status_code=200,
            content={
                "service": "prism-gate",
                "version": __version__,
                "status": "healthy",
                "ui_bundle": "not_built",
                "docs_url": "/docs",
                "openapi_url": "/openapi.json",
            },
        )

    return application


app = create_app()
