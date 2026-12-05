"""Tests for CoECapacityAndToolLatencyProfiler (v1.4.0, arXiv:2612.06141)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from prism_gate import CoECapacityAndToolLatencyProfiler
from prism_gate.gateway.app import create_app


def test_turn_bottleneck_shift_and_4xh100_coe_scaling() -> None:
    profiler = CoECapacityAndToolLatencyProfiler()
    # 1800ms inf + 400ms tool -> 18.18% share; at 10x inf -> 68.97% tool share!
    turn = profiler.analyze_turn_bottleneck(
        baseline_inference_ms=1800.0,
        mcp_tool_ms=400.0,
        inference_speedup_factor=10.0,
    )
    assert turn.baseline_tool_share_pct == pytest.approx(18.18, abs=0.05)
    assert turn.accelerated_tool_share_pct == pytest.approx(68.97, abs=0.05)
    assert turn.tool_bottleneck_dominant is True
    assert turn.recommended_action == "BATCH_PARALLEL_MCP_CALLS_AND_CACHE_READS"

    decode_dom = profiler.analyze_turn_bottleneck(
        baseline_inference_ms=2000.0,
        mcp_tool_ms=100.0,
        inference_speedup_factor=2.0,
    )
    assert decode_dom.tool_bottleneck_dominant is False
    assert decode_dom.recommended_action == "OPTIMIZE_MODEL_DECODE_AND_KV_PREFIX_CACHE"

    cap = profiler.profile_coe_concurrency(
        concurrent_users=64,
        num_gpus=4,
        single_user_median_ms=160.0,
        serial_contention_fraction=0.0446,
    )
    assert cap.throughput_scaling_multiple > 16.0
    assert cap.within_interactive_slo is True


def test_coe_profiler_validation_errors() -> None:
    with pytest.raises(ValueError):
        CoECapacityAndToolLatencyProfiler(tool_dominance_threshold_pct=10.0)
    with pytest.raises(ValueError):
        CoECapacityAndToolLatencyProfiler(interactive_median_slo_ms=0.0)

    prof = CoECapacityAndToolLatencyProfiler()
    with pytest.raises(ValueError):
        prof.analyze_turn_bottleneck(baseline_inference_ms=0.0, mcp_tool_ms=10.0)
    with pytest.raises(ValueError):
        prof.analyze_turn_bottleneck(
            baseline_inference_ms=100.0,
            mcp_tool_ms=10.0,
            inference_speedup_factor=0.5,
        )
    with pytest.raises(ValueError):
        prof.profile_coe_concurrency(concurrent_users=0)
    with pytest.raises(ValueError):
        prof.profile_coe_concurrency(concurrent_users=10, num_gpus=0)
    with pytest.raises(ValueError):
        prof.profile_coe_concurrency(concurrent_users=10, single_user_median_ms=-5.0)
    with pytest.raises(ValueError):
        prof.profile_coe_concurrency(concurrent_users=10, serial_contention_fraction=0.9)


def test_coe_profile_fastapi_endpoint() -> None:
    client = TestClient(create_app())
    ok = client.post(
        "/api/v1/routing/coe-profile",
        json={
            "baseline_inference_ms": 1800.0,
            "mcp_tool_ms": 400.0,
            "inference_speedup_factor": 10.0,
            "concurrent_users": 64,
            "num_gpus": 4,
            "single_user_median_ms": 200.0,
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["turn_bottleneck"]["tool_bottleneck_dominant"] is True
    assert data["coe_capacity"]["throughput_scaling_multiple"] > 15.0
