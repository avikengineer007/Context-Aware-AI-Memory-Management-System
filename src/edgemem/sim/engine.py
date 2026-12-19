"""Deterministic discrete-time simulator for EdgeMem policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from edgemem.allocator.manager import EdgeMemAllocator
from edgemem.config import AllocatorConfig, ContextConfig, GuardConfig
from edgemem.context.analyzer import HysteresisContextAnalyzer
from edgemem.guard.watchdog import OOMGuard
from edgemem.modelzoo.registry import ModelRegistry, default_edge_zoo
from edgemem.policy.decision_log import DecisionLogger
from edgemem.policy.types import ActionType, Policy, PolicyDecision
from edgemem.sim.profiles import DeviceProfile
from edgemem.sim.scenarios import ScenarioName, generate_scenario
from edgemem.telemetry.types import TelemetrySample
from edgemem.workload.profiler import WorkloadProfiler
from edgemem.workload.types import PriorityClass, SLAConfig


@dataclass(slots=True)
class SimulationResult:
    policy_name: str
    scenario_name: str
    device_profile: str
    seed: int
    duration_s: float
    oom_events: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    sla_violation_pct: float
    peak_rss_bytes: int
    avg_mem_util: float
    variant_switches: int
    thrash_rate: float
    page_faults: int
    throughput_rps: float
    avg_accuracy_proxy: float
    accuracy_loss: float
    energy_joules: float
    decisions: list[PolicyDecision] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)


class Simulator:
    """Runs deterministic multi-model inference workloads under a Policy."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        sla: SLAConfig | None = None,
        enable_guard: bool = True,
    ) -> None:
        self._registry = registry or default_edge_zoo()
        self._sla = sla or SLAConfig(max_p99_latency_ms=120.0, min_accuracy_proxy=0.88)
        self._enable_guard = enable_guard

    def run(
        self,
        profile: DeviceProfile,
        scenario: ScenarioName | str,
        policy: Policy,
        seed: int = 42,
        duration_s: float = 120.0,
        dt_s: float = 0.5,
    ) -> SimulationResult:
        rng = np.random.default_rng(seed)
        trace = generate_scenario(scenario, profile, seed=seed, duration_s=duration_s, dt_s=dt_s)

        alloc_cfg = AllocatorConfig(
            global_budget_bytes=profile.ai_budget_bytes,
            os_headroom_fraction=0.15,
            arena_fraction=0.22,
            kv_cache_fraction=0.15,
        )
        allocator = EdgeMemAllocator(self._registry, alloc_cfg)
        # Start models at largest variant so static baseline uses full footprint
        allocator.register_model("vision", "vision-fp32", batch_size=2)
        allocator.register_model("tinyllm", "tinyllm-fp16", batch_size=1)
        # Load all layers initially to reflect realistic resident footprint
        for mid in ("vision", "tinyllm"):
            v = allocator.switcher.active_variant(mid)
            allocator.weights.ensure_resident(mid, list(range(len(v.layer_sizes_bytes))))

        analyzer = HysteresisContextAnalyzer(ContextConfig())
        profiler = WorkloadProfiler(window_size=32)
        guard = (
            OOMGuard(GuardConfig())
            if (self._enable_guard and policy.name != "static")
            else None
        )
        dlog = DecisionLogger()

        latencies_ms: list[float] = []
        accuracies: list[float] = []
        mem_utils: list[float] = []
        timeline: list[dict[str, Any]] = []
        oom_events = 0
        sla_violations = 0
        total_requests = 0
        peak_rss = 0
        energy_j = 0.0

        oom_limit_bytes = int(profile.total_ram_bytes * profile.oom_threshold_fraction)

        for step in trace:
            allocs = allocator.allocations()
            # AI memory = resident weights + active activations (scaled by batch) + KV cache
            ai_rss = 0
            for mid, al in allocs.items():
                var = allocator.switcher.active_variant(mid)
                ai_rss += (
                    al.weights_resident_bytes
                    + var.peak_activation_bytes * al.batch_size
                    + al.kv_cache_bytes
                )

            total_used = min(
                profile.total_ram_bytes,
                profile.os_base_ram_bytes + step.external_ram_bytes + ai_rss,
            )
            avail = max(0, profile.total_ram_bytes - total_used)

            sample = TelemetrySample(
                timestamp_s=step.timestamp_s,
                ram_total_bytes=profile.total_ram_bytes,
                ram_used_bytes=total_used,
                ram_available_bytes=avail,
                swap_total_bytes=0,
                swap_used_bytes=0,
                cpu_percent=min(100.0, 20.0 + 25.0 * step.arrival_rate_mult),
                process_rss_bytes=ai_rss,
                page_fault_rate=float(allocator.weights.fault_count),
                temperature_c=step.temperature_c,
                battery_percent=step.battery_percent,
                on_ac_power=step.on_ac_power,
            )
            ctx = analyzer.update(sample)

            # Policy decision
            decision = policy.decide(ctx, profiler.all_profiles(), allocs, self._sla)
            if any(a.action_type != ActionType.NOOP for a in decision.actions):
                dlog.record(decision)
            for act in decision.actions:
                allocator.apply_action(act)

            if guard is not None:
                guard.check(ctx, allocator)

            # Recompute post-adaptation memory before executing tick's requests
            allocs = allocator.allocations()
            ai_rss = 0
            for mid, al in allocs.items():
                var = allocator.switcher.active_variant(mid)
                ai_rss += (
                    al.weights_resident_bytes
                    + var.peak_activation_bytes * al.batch_size
                    + al.kv_cache_bytes
                )
            total_used = min(
                profile.total_ram_bytes,
                profile.os_base_ram_bytes + step.external_ram_bytes + ai_rss,
            )
            avail = max(0, profile.total_ram_bytes - total_used)
            peak_rss = max(peak_rss, ai_rss)
            mem_utils.append(
                max(0.0, min(1.0, total_used / max(1, profile.total_ram_bytes)))
            )

            if total_used >= oom_limit_bytes:
                oom_events += 1

            # Simulate inference requests during this tick
            n_vision = max(1, int(rng.poisson(2.0 * step.arrival_rate_mult)))
            n_llm = max(0, int(rng.poisson(0.8 * step.arrival_rate_mult)))

            thermal_factor = (
                1.35
                if step.temperature_c >= 82.0
                else (1.12 if step.temperature_c >= 70.0 else 1.0)
            )
            pressure_factor = (
                1.45
                if total_used >= oom_limit_bytes
                else (1.15 if avail < 0.15 * profile.total_ram_bytes else 1.0)
            )

            for mid, count, prio in (
                ("vision", n_vision, PriorityClass.REALTIME),
                ("tinyllm", n_llm, PriorityClass.INTERACTIVE),
            ):
                if count <= 0:
                    continue
                var = allocator.switcher.begin_request(mid)
                bs = allocator.allocations()[mid].batch_size
                if var.is_llm:
                    allocator.kv_cache.append_tokens(mid, 16)
                # Ensure all layers touched for request
                before_faults = allocator.weights.fault_count
                allocator.weights.ensure_resident(mid, list(range(len(var.layer_sizes_bytes))))
                new_faults = allocator.weights.fault_count - before_faults
                fault_penalty_ms = new_faults * 1.5

                for _ in range(count):
                    lat = (
                        var.avg_latency_ms
                        * (1.0 + 0.18 * (bs - 1))
                        * thermal_factor
                        * pressure_factor
                        + fault_penalty_ms
                        + float(rng.normal(0.0, 2.0))
                    )
                    lat = max(2.0, lat)
                    latencies_ms.append(lat)
                    accuracies.append(var.accuracy_proxy)
                    total_requests += 1
                    if lat > self._sla.max_p99_latency_ms:
                        sla_violations += 1
                    energy_j += profile.base_power_watts * (lat / 1000.0)
                    profiler.record(
                        model_id=mid,
                        latency_ms=lat,
                        peak_activation_bytes=var.peak_activation_bytes * bs,
                        timestamp_s=step.timestamp_s,
                        priority=prio,
                        weight_bytes_per_layer=var.layer_sizes_bytes,
                        kv_bytes_per_token=var.kv_bytes_per_token,
                    )
                allocator.switcher.end_request(mid)

            timeline.append(
                {
                    "t": step.timestamp_s,
                    "ram_util": round(sample.ram_utilization, 4),
                    "ai_rss_mb": round(ai_rss / (1024 * 1024), 2),
                    "avail_mb": round(avail / (1024 * 1024), 2),
                    "pressure": ctx.memory_pressure.value,
                    "vision_variant": allocator.allocations()["vision"].active_variant_id,
                    "llm_variant": allocator.allocations()["tinyllm"].active_variant_id,
                    "oom": total_used >= oom_limit_bytes,
                }
            )

        lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
        avg_acc = float(np.mean(accuracies)) if accuracies else 1.0
        thrash = getattr(policy, "thrash_rate", 0.0)

        return SimulationResult(
            policy_name=policy.name,
            scenario_name=str(scenario),
            device_profile=profile.name,
            seed=seed,
            duration_s=duration_s,
            oom_events=oom_events,
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_latency_ms=float(np.percentile(lat_arr, 99)),
            sla_violation_pct=(sla_violations / max(1, total_requests)) * 100.0,
            peak_rss_bytes=peak_rss,
            avg_mem_util=float(np.mean(mem_utils)) if mem_utils else 0.0,
            variant_switches=allocator.switcher.swap_count,
            thrash_rate=float(thrash),
            page_faults=allocator.weights.fault_count,
            throughput_rps=total_requests / max(1e-6, duration_s),
            avg_accuracy_proxy=avg_acc,
            accuracy_loss=max(0.0, 1.0 - avg_acc),
            energy_joules=energy_j,
            decisions=dlog.recent(500),
            timeline=timeline,
        )
