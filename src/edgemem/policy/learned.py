"""LearnedPolicy: tabular Q-learning policy with safe fallback to RuleBasedPolicy."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from edgemem.context.types import ContextState, MemoryPressure, ThermalState
from edgemem.modelzoo.registry import ModelRegistry, ModelVariant
from edgemem.policy.rule_based import RuleBasedPolicy
from edgemem.policy.types import ActionType, PolicyAction, PolicyDecision
from edgemem.workload.types import SLAConfig, WorkloadProfile

if TYPE_CHECKING:
    from edgemem.allocator.types import ModelAllocation

# Macro-actions: 0=CONSERVATIVE, 1=STEP_DOWN, 2=HOLD, 3=STEP_UP
NUM_ACTIONS = 4


def _state_key(ctx: ContextState) -> str:
    return (
        f"{ctx.memory_pressure.value}|{ctx.ram_trend.value}|"
        f"{ctx.thermal_state.value}|{ctx.power_mode.value}"
    )


class LearnedPolicy:
    """Contextual Q-learning policy with confidence-gated RuleBased fallback."""

    def __init__(
        self,
        registry: ModelRegistry,
        switch_cooldown_s: float = 4.0,
        min_confidence: float = 0.55,
    ) -> None:
        self._registry = registry
        self._cooldown_s = max(0.0, switch_cooldown_s)
        self._min_confidence = min_confidence
        self._fallback = RuleBasedPolicy(registry, switch_cooldown_s=switch_cooldown_s)
        self._q_table: dict[str, list[float]] = {}
        self._visits: dict[str, list[int]] = {}
        self._last_switch_time: dict[str, float] = {}
        self._last_direction: dict[str, int] = {}
        self._oscillations = 0
        self._total_switches = 0
        self._fallback_count = 0

    @property
    def name(self) -> str:
        return "learned"

    @property
    def thrash_rate(self) -> float:
        if self._total_switches == 0:
            return 0.0
        return self._oscillations / self._total_switches

    @property
    def fallback_count(self) -> int:
        return self._fallback_count

    def _can_switch(self, model_id: str, now_s: float) -> bool:
        last = self._last_switch_time.get(model_id)
        return True if last is None else (now_s - last) >= self._cooldown_s

    def _record_switch(self, model_id: str, now_s: float, direction: int) -> None:
        prev_dir = self._last_direction.get(model_id)
        prev_t = self._last_switch_time.get(model_id)
        if (
            prev_dir is not None
            and prev_t is not None
            and prev_dir != direction
            and (now_s - prev_t) < (2.5 * self._cooldown_s)
        ):
            self._oscillations += 1
        self._last_direction[model_id] = direction
        self._last_switch_time[model_id] = now_s
        self._total_switches += 1

    def _step_variant(
        self, model_id: str, current_vid: str, step: int
    ) -> ModelVariant | None:
        variants = self._registry.variants_for(model_id)
        if not variants:
            return None
        idx = next((i for i, v in enumerate(variants) if v.variant_id == current_vid), 0)
        new_idx = max(0, min(len(variants) - 1, idx + step))
        return None if new_idx == idx else variants[new_idx]

    def _confidence_for(self, key: str, action_idx: int) -> float:
        visits = self._visits.get(key)
        if visits is None:
            return 0.0
        v = visits[action_idx]
        return 1.0 - math.exp(-v / 3.0)

    def select_macro_action(
        self, ctx: ContextState, epsilon: float = 0.0, rng: np.random.Generator | None = None
    ) -> tuple[int, float]:
        key = _state_key(ctx)
        if key not in self._q_table:
            self._q_table[key] = [0.0] * NUM_ACTIONS
            self._visits[key] = [0] * NUM_ACTIONS
        if epsilon > 0.0 and rng is not None and float(rng.random()) < epsilon:
            act = int(rng.integers(0, NUM_ACTIONS))
            return act, self._confidence_for(key, act)
        q_vals = self._q_table[key]
        best_act = int(np.argmax(q_vals))
        return best_act, self._confidence_for(key, best_act)

    def update_q(
        self,
        ctx: ContextState,
        action_idx: int,
        reward: float,
        next_ctx: ContextState,
        lr: float = 0.2,
        gamma: float = 0.9,
    ) -> None:
        key = _state_key(ctx)
        nkey = _state_key(next_ctx)
        if key not in self._q_table:
            self._q_table[key] = [0.0] * NUM_ACTIONS
            self._visits[key] = [0] * NUM_ACTIONS
        if nkey not in self._q_table:
            self._q_table[nkey] = [0.0] * NUM_ACTIONS
            self._visits[nkey] = [0] * NUM_ACTIONS
        td_target = reward + gamma * max(self._q_table[nkey])
        self._q_table[key][action_idx] += lr * (td_target - self._q_table[key][action_idx])
        self._visits[key][action_idx] += 1

    def macro_to_actions(
        self,
        macro: int,
        confidence: float,
        context: ContextState,
        allocations: Mapping[str, ModelAllocation],
        sla: SLAConfig,
    ) -> list[PolicyAction]:
        now = context.timestamp_s
        actions: list[PolicyAction] = []

        if macro == 0:  # CONSERVATIVE
            actions.append(
                PolicyAction(
                    action_type=ActionType.COMPACT_ARENA,
                    reason="learned: compact arena",
                    confidence=confidence,
                )
            )
            for mid, alloc in allocations.items():
                smallest = self._registry.smallest_variant(mid)
                if alloc.active_variant_id != smallest.variant_id and self._can_switch(mid, now):
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.SWITCH_VARIANT,
                            target_model_id=mid,
                            params={"variant_id": smallest.variant_id},
                            reason=f"learned conservative -> {smallest.variant_id}",
                            confidence=confidence,
                        )
                    )
                    self._record_switch(mid, now, -1)
                if alloc.batch_size > 1:
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.SET_BATCH_SIZE,
                            target_model_id=mid,
                            params={"batch_size": 1},
                            reason="learned conservative: batch_size=1",
                            confidence=confidence,
                        )
                    )
        elif macro == 1:  # STEP_DOWN
            for mid, alloc in allocations.items():
                if self._can_switch(mid, now):
                    nxt = self._step_variant(mid, alloc.active_variant_id, -1)
                    if nxt is not None:
                        actions.append(
                            PolicyAction(
                                action_type=ActionType.SWITCH_VARIANT,
                                target_model_id=mid,
                                params={"variant_id": nxt.variant_id},
                                reason=f"learned step-down -> {nxt.variant_id}",
                                confidence=confidence,
                            )
                        )
                        self._record_switch(mid, now, -1)
        elif macro == 3:  # STEP_UP
            if (
                context.memory_pressure in (MemoryPressure.LOW, MemoryPressure.MEDIUM)
                and context.thermal_state == ThermalState.NORMAL
            ):
                for mid, alloc in allocations.items():
                    if self._can_switch(mid, now):
                        nxt = self._step_variant(mid, alloc.active_variant_id, +1)
                        if (
                            nxt is not None
                            and nxt.avg_latency_ms <= sla.max_p99_latency_ms
                            and context.predicted_free_ram_bytes
                            > (nxt.total_weight_bytes + nxt.peak_activation_bytes) * 1.4
                        ):
                            actions.append(
                                PolicyAction(
                                    action_type=ActionType.SWITCH_VARIANT,
                                    target_model_id=mid,
                                    params={"variant_id": nxt.variant_id},
                                    reason=f"learned step-up -> {nxt.variant_id}",
                                    confidence=confidence,
                                )
                            )
                            self._record_switch(mid, now, +1)

        if not actions:
            actions.append(
                PolicyAction(
                    action_type=ActionType.NOOP,
                    reason="learned: hold allocation",
                    confidence=confidence,
                )
            )
        return actions

    def decide(
        self,
        context: ContextState,
        workloads: Sequence[WorkloadProfile],
        allocations: Mapping[str, ModelAllocation],
        sla: SLAConfig,
    ) -> PolicyDecision:
        macro, conf = self.select_macro_action(context)
        if conf < self._min_confidence:
            self._fallback_count += 1
            fb = self._fallback.decide(context, workloads, allocations, sla)
            return PolicyDecision(
                timestamp_s=context.timestamp_s,
                policy_name=self.name,
                actions=fb.actions,
                context_snapshot=context,
                reason=f"low confidence ({conf:.2f}<{self._min_confidence:.2f}) -> {fb.reason}",
            )

        actions = self.macro_to_actions(macro, conf, context, allocations, sla)
        return PolicyDecision(
            timestamp_s=context.timestamp_s,
            policy_name=self.name,
            actions=tuple(actions),
            context_snapshot=context,
            reason=f"learned Q-policy macro={macro} conf={conf:.2f}",
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "q_table": self._q_table,
            "visits": self._visits,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        p = Path(path)
        payload: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        self._q_table = {k: [float(x) for x in v] for k, v in payload["q_table"].items()}
        self._visits = {k: [int(x) for x in v] for k, v in payload["visits"].items()}


def train_learned_policy(
    registry: ModelRegistry,
    episodes_per_scenario: int = 6,
    seed: int = 7,
) -> LearnedPolicy:
    """Train LearnedPolicy in the simulator across training scenarios and seeds."""
    from edgemem.allocator.manager import EdgeMemAllocator
    from edgemem.config import AllocatorConfig, ContextConfig
    from edgemem.context.analyzer import HysteresisContextAnalyzer
    from edgemem.sim.profiles import get_device_profile
    from edgemem.sim.scenarios import ScenarioName, generate_scenario
    from edgemem.telemetry.types import TelemetrySample

    policy = LearnedPolicy(registry, switch_cooldown_s=4.0, min_confidence=0.55)
    rng = np.random.default_rng(seed)
    profile = get_device_profile("512MB-IoT")
    train_scenarios = [
        ScenarioName.STEADY,
        ScenarioName.BURSTY,
        ScenarioName.LEAKING_NEIGHBOUR,
    ]
    sla = SLAConfig(max_p99_latency_ms=120.0, min_accuracy_proxy=0.88)
    oom_limit = int(profile.total_ram_bytes * profile.oom_threshold_fraction)

    for ep in range(episodes_per_scenario):
        for sname in train_scenarios:
            trace = generate_scenario(sname, profile, seed=seed + ep, duration_s=60.0, dt_s=0.5)
            alloc = EdgeMemAllocator(
                registry, AllocatorConfig(global_budget_bytes=profile.ai_budget_bytes)
            )
            alloc.register_model("vision", "vision-fp32", batch_size=2)
            alloc.register_model("tinyllm", "tinyllm-fp16", batch_size=1)
            for mid in ("vision", "tinyllm"):
                v = alloc.switcher.active_variant(mid)
                alloc.weights.ensure_resident(mid, list(range(len(v.layer_sizes_bytes))))

            analyzer = HysteresisContextAnalyzer(ContextConfig())
            prev_ctx: ContextState | None = None
            prev_macro: int | None = None
            eps = max(0.05, 0.45 - 0.1 * ep)

            for step in trace:
                allocs = allocator_allocs = alloc.allocations()
                ai_rss = sum(
                    al.weights_resident_bytes
                    + alloc.switcher.active_variant(mid).peak_activation_bytes * al.batch_size
                    + al.kv_cache_bytes
                    for mid, al in allocator_allocs.items()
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
                    cpu_percent=40.0,
                    process_rss_bytes=ai_rss,
                    temperature_c=step.temperature_c,
                    battery_percent=step.battery_percent,
                    on_ac_power=step.on_ac_power,
                )
                ctx = analyzer.update(sample)

                if prev_ctx is not None and prev_macro is not None:
                    avg_acc = float(
                        np.mean(
                            [alloc.switcher.active_variant(m).accuracy_proxy for m in allocs]
                        )
                    )
                    avg_lat = float(
                        np.mean(
                            [alloc.switcher.active_variant(m).avg_latency_ms for m in allocs]
                        )
                    )
                    oom_pen = (
                        10.0
                        if total_used >= oom_limit
                        else (4.0 if sample.ram_utilization >= 0.75 else 0.0)
                    )
                    lat_term = (
                        0.5
                        if avg_lat <= sla.max_p99_latency_ms
                        else -1.5 * (avg_lat / sla.max_p99_latency_ms - 1.0)
                    )
                    reward = avg_acc + lat_term - oom_pen
                    policy.update_q(prev_ctx, prev_macro, reward, ctx)

                macro, conf = policy.select_macro_action(ctx, epsilon=eps, rng=rng)
                acts = policy.macro_to_actions(macro, conf, ctx, allocs, sla)
                for a in acts:
                    alloc.apply_action(a)
                prev_ctx = ctx
                prev_macro = macro

    return policy
