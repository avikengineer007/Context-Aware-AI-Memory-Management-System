from __future__ import annotations

from pathlib import Path

from edgemem.context import (
    ContextState,
    MemoryPressure,
    PowerMode,
    ThermalState,
    TrendDirection,
)
from edgemem.modelzoo import default_edge_zoo
from edgemem.policy import (
    ActionType,
    DecisionLogger,
    Policy,
    RuleBasedPolicy,
    StaticPolicy,
)
from edgemem.telemetry import TelemetrySample
from edgemem.workload import PriorityClass, SLAConfig, WorkloadProfile


def _ctx(
    ts: float,
    pressure: MemoryPressure,
    trend: TrendDirection = TrendDirection.STABLE,
    thermal: ThermalState = ThermalState.NORMAL,
    power: PowerMode = PowerMode.AC,
    avail_mb: int = 512,
) -> ContextState:
    total = 1024 * 1024 * 1024
    avail = avail_mb * 1024 * 1024
    sample = TelemetrySample(
        timestamp_s=ts,
        ram_total_bytes=total,
        ram_used_bytes=total - avail,
        ram_available_bytes=avail,
        swap_total_bytes=0,
        swap_used_bytes=0,
        cpu_percent=40.0,
        process_rss_bytes=128 * 1024 * 1024,
    )
    return ContextState(
        timestamp_s=ts,
        memory_pressure=pressure,
        thermal_state=thermal,
        power_mode=power,
        ram_trend=trend,
        ram_slope_bytes_per_sec=0.0,
        ewma_free_ram_bytes=float(avail),
        predicted_free_ram_bytes=avail,
        prediction_horizon_s=5.0,
        cpu_percent=40.0,
        process_rss_bytes=128 * 1024 * 1024,
        raw_sample=sample,
    )


def test_static_and_rule_based_policy_actions(tmp_path: Path) -> None:
    from edgemem.allocator import EdgeMemAllocator
    from edgemem.config import AllocatorConfig

    zoo = default_edge_zoo()
    alloc = EdgeMemAllocator(
        zoo, AllocatorConfig(global_budget_bytes=512 * 1024 * 1024)
    )
    alloc.register_model("vision", "vision-fp32", batch_size=4)
    alloc.register_model("tinyllm", "tinyllm-fp16", batch_size=2)

    workloads = [
        WorkloadProfile(
            model_id="vision",
            input_size_bucket="default",
            priority=PriorityClass.REALTIME,
            peak_activation_bytes=24 * 1024 * 1024,
            weight_bytes_per_layer=(),
            kv_bytes_per_token=0,
            avg_latency_ms=40.0,
            p95_latency_ms=45.0,
            p99_latency_ms=50.0,
            request_rate_rps=5.0,
            sample_count=10,
        ),
        WorkloadProfile(
            model_id="tinyllm",
            input_size_bucket="default",
            priority=PriorityClass.BACKGROUND,
            peak_activation_bytes=32 * 1024 * 1024,
            weight_bytes_per_layer=(),
            kv_bytes_per_token=32768,
            avg_latency_ms=80.0,
            p95_latency_ms=95.0,
            p99_latency_ms=110.0,
            request_rate_rps=1.0,
            sample_count=10,
        ),
    ]
    sla = SLAConfig()

    static = StaticPolicy()
    assert isinstance(static, Policy)
    d_static = static.decide(
        _ctx(0.0, MemoryPressure.CRITICAL), workloads, alloc.allocations(), sla
    )
    assert d_static.actions[0].action_type == ActionType.NOOP

    rule = RuleBasedPolicy(zoo, switch_cooldown_s=4.0)
    assert isinstance(rule, Policy)

    # Medium pressure -> trims background model
    d_med = rule.decide(_ctx(1.0, MemoryPressure.MEDIUM), workloads, alloc.allocations(), sla)
    assert any(
        a.action_type == ActionType.SWITCH_VARIANT and a.target_model_id == "tinyllm"
        for a in d_med.actions
    )

    # Critical pressure -> drops to smallest + shrinks batch + compacts + defers background
    d_crit = rule.decide(
        _ctx(6.0, MemoryPressure.CRITICAL, TrendDirection.FALLING, avail_mb=64),
        workloads,
        alloc.allocations(),
        sla,
    )
    types = {a.action_type for a in d_crit.actions}
    assert ActionType.COMPACT_ARENA in types
    assert ActionType.SWITCH_VARIANT in types
    assert ActionType.SET_BATCH_SIZE in types
    assert ActionType.DEFER_REQUEST in types

    # Apply actions to allocator
    for act in d_crit.actions:
        alloc.apply_action(act)
    assert alloc.allocations()["vision"].active_variant_id == "vision-int4-pruned"
    assert alloc.allocations()["vision"].batch_size == 1

    # Low pressure -> upgrades one step after cooldown
    d_low = rule.decide(
        _ctx(12.0, MemoryPressure.LOW, avail_mb=800), workloads, alloc.allocations(), sla
    )
    assert any(a.action_type == ActionType.SWITCH_VARIANT for a in d_low.actions)

    # Decision logger + explain formatting
    log_path = tmp_path / "decisions.jsonl"
    dlog = DecisionLogger(jsonl_path=log_path)
    dlog.record(d_crit)
    dlog.record(d_low)
    text = DecisionLogger.format_explain(dlog.recent(10))
    assert "critical" in text
    assert log_path.exists()
