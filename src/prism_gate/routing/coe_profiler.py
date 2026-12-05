"""AI Center of Excellence (CoE) Capacity & Tool-Latency Bottleneck Profiler.

Grounded in multi-tenant 4xH100 CoE capacity telemetry (arXiv:2612.06141) and
heterogeneous inference turn-latency decomposition:
1. Decomposes agentic turn latency into ``inference_ms`` vs ``mcp_tool_ms`` and
   projects how hardware/serving speedups (e.g. 10x faster inference) shift the
   primary latency bottleneck onto unbatched MCP/API tool calls (>65% share).
2. Models 1..64 concurrent multi-tenant continuous-batching throughput scaling
   and interactive SLO headroom across shared GPU pools.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TurnBottleneckProfile:
    """Turn-latency decomposition before and after inference acceleration."""

    baseline_inference_ms: float
    accelerated_inference_ms: float
    mcp_tool_ms: float
    baseline_tool_share_pct: float
    accelerated_tool_share_pct: float
    end_to_end_speedup: float
    tool_bottleneck_dominant: bool
    recommended_action: str


@dataclass(frozen=True, slots=True)
class CoEConcurrencyEnvelope:
    """Multi-tenant continuous-batching throughput & latency scaling profile."""

    concurrent_users: int
    num_gpus: int
    single_user_rps: float
    effective_throughput_rps: float
    throughput_scaling_multiple: float
    estimated_median_latency_ms: float
    within_interactive_slo: bool


class CoECapacityAndToolLatencyProfiler:
    """Profiles inference-to-tool bottleneck shifts and 1..64 user CoE capacity."""

    def __init__(
        self,
        *,
        tool_dominance_threshold_pct: float = 65.0,
        interactive_median_slo_ms: float = 1000.0,
    ) -> None:
        if not (20.0 <= tool_dominance_threshold_pct <= 95.0):
            raise ValueError("tool_dominance_threshold_pct must lie in [20.0, 95.0]")
        if interactive_median_slo_ms <= 0.0:
            raise ValueError("interactive_median_slo_ms must be > 0")
        self.tool_dominance_threshold_pct = tool_dominance_threshold_pct
        self.interactive_median_slo_ms = interactive_median_slo_ms

    def analyze_turn_bottleneck(
        self,
        *,
        baseline_inference_ms: float,
        mcp_tool_ms: float,
        inference_speedup_factor: float = 10.0,
    ) -> TurnBottleneckProfile:
        """Compute how faster inference shifts turn-time share onto MCP tool calls."""
        if baseline_inference_ms <= 0.0 or mcp_tool_ms < 0.0:
            raise ValueError("baseline_inference_ms must be > 0 and mcp_tool_ms >= 0")
        if inference_speedup_factor < 1.0:
            raise ValueError("inference_speedup_factor must be >= 1.0")

        accel_inf_ms = baseline_inference_ms / inference_speedup_factor
        base_total = baseline_inference_ms + mcp_tool_ms
        accel_total = accel_inf_ms + mcp_tool_ms

        base_tool_pct = (mcp_tool_ms / base_total) * 100.0
        accel_tool_pct = (mcp_tool_ms / accel_total) * 100.0 if accel_total > 0.0 else 0.0
        e2e_speedup = base_total / accel_total

        dominant = accel_tool_pct >= self.tool_dominance_threshold_pct
        action = (
            "BATCH_PARALLEL_MCP_CALLS_AND_CACHE_READS"
            if dominant
            else "OPTIMIZE_MODEL_DECODE_AND_KV_PREFIX_CACHE"
        )
        return TurnBottleneckProfile(
            baseline_inference_ms=round(baseline_inference_ms, 3),
            accelerated_inference_ms=round(accel_inf_ms, 3),
            mcp_tool_ms=round(mcp_tool_ms, 3),
            baseline_tool_share_pct=round(base_tool_pct, 2),
            accelerated_tool_share_pct=round(accel_tool_pct, 2),
            end_to_end_speedup=round(e2e_speedup, 4),
            tool_bottleneck_dominant=dominant,
            recommended_action=action,
        )

    def profile_coe_concurrency(
        self,
        *,
        concurrent_users: int,
        num_gpus: int = 4,
        single_user_median_ms: float = 420.0,
        serial_contention_fraction: float = 0.045,
    ) -> CoEConcurrencyEnvelope:
        """Model continuous-batching CoE scaling across ``1..128`` concurrent users."""
        if not (1 <= concurrent_users <= 128):
            raise ValueError("concurrent_users must lie in [1, 128]")
        if num_gpus < 1:
            raise ValueError("num_gpus must be >= 1")
        if single_user_median_ms <= 0.0:
            raise ValueError("single_user_median_ms must be > 0")
        if not (0.005 <= serial_contention_fraction <= 0.5):
            raise ValueError("serial_contention_fraction must lie in [0.005, 0.5]")

        single_rps = 1000.0 / single_user_median_ms
        # Universal scalability / continuous-batching saturation curve scaled by GPU count
        eff_serial = serial_contention_fraction * (4.0 / num_gpus)
        scaling = concurrent_users / (1.0 + eff_serial * (concurrent_users - 1))
        eff_rps = single_rps * scaling
        est_median_ms = (concurrent_users / eff_rps) * 1000.0

        return CoEConcurrencyEnvelope(
            concurrent_users=concurrent_users,
            num_gpus=num_gpus,
            single_user_rps=round(single_rps, 4),
            effective_throughput_rps=round(eff_rps, 4),
            throughput_scaling_multiple=round(scaling, 4),
            estimated_median_latency_ms=round(est_median_ms, 2),
            within_interactive_slo=est_median_ms <= self.interactive_median_slo_ms,
        )
