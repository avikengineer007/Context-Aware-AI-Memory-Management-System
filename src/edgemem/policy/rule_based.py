"""RuleBasedPolicy: explainable threshold + hysteresis + cooldown policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from edgemem.context.types import (
    ContextState,
    MemoryPressure,
    PowerMode,
    ThermalState,
    TrendDirection,
)
from edgemem.modelzoo.registry import ModelRegistry, ModelVariant
from edgemem.policy.types import ActionType, PolicyAction, PolicyDecision
from edgemem.workload.types import PriorityClass, SLAConfig, WorkloadProfile

if TYPE_CHECKING:
    from edgemem.allocator.types import ModelAllocation


class RuleBasedPolicy:
    """Adaptive threshold policy with per-model switch cooldowns and thrash tracking."""

    def __init__(
        self,
        registry: ModelRegistry,
        switch_cooldown_s: float = 4.0,
    ) -> None:
        self._registry = registry
        self._cooldown_s = max(0.0, switch_cooldown_s)
        self._last_switch_time: dict[str, float] = {}
        self._last_direction: dict[str, int] = {}  # -1 downgrade, +1 upgrade
        self._oscillations: int = 0
        self._total_switches: int = 0

    @property
    def name(self) -> str:
        return "rule_based"

    @property
    def thrash_rate(self) -> float:
        if self._total_switches == 0:
            return 0.0
        return self._oscillations / self._total_switches

    def _can_switch(self, model_id: str, now_s: float) -> bool:
        last = self._last_switch_time.get(model_id)
        if last is None:
            return True
        return (now_s - last) >= self._cooldown_s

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
        if new_idx == idx:
            return None
        return variants[new_idx]

    def decide(
        self,
        context: ContextState,
        workloads: Sequence[WorkloadProfile],
        allocations: Mapping[str, ModelAllocation],
        sla: SLAConfig,
    ) -> PolicyDecision:
        now = context.timestamp_s
        prio_map = {w.model_id: w.priority for w in workloads}
        actions: list[PolicyAction] = []
        pressure = context.memory_pressure
        falling = context.ram_trend == TrendDirection.FALLING
        throttled = context.thermal_state == ThermalState.THROTTLING
        low_batt = context.power_mode == PowerMode.BATTERY_LOW

        if pressure == MemoryPressure.CRITICAL or (pressure == MemoryPressure.HIGH and falling):
            reason = (
                f"pressure={pressure.value}, trend={context.ram_trend.value}: "
                "aggressive memory reduction"
            )
            actions.append(
                PolicyAction(
                    action_type=ActionType.COMPACT_ARENA,
                    reason="reclaim fragmented activation arena",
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
                            reason=f"drop to smallest variant {smallest.variant_id}",
                        )
                    )
                    self._record_switch(mid, now, -1)
                if alloc.batch_size > 1:
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.SET_BATCH_SIZE,
                            target_model_id=mid,
                            params={"batch_size": 1},
                            reason="shrink batch size under critical/falling RAM",
                        )
                    )
                if alloc.kv_cache_bytes > 0:
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.RESIZE_KV_CACHE,
                            target_model_id=mid,
                            params={"max_bytes": max(0, alloc.kv_cache_bytes // 2)},
                            reason="halve KV-cache under memory pressure",
                        )
                    )
                if prio_map.get(mid) == PriorityClass.BACKGROUND:
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.DEFER_REQUEST,
                            target_model_id=mid,
                            reason="defer background workload during critical pressure",
                        )
                    )
        elif pressure == MemoryPressure.HIGH or throttled or low_batt:
            reason = (
                f"pressure={pressure.value}, thermal={context.thermal_state.value}, "
                f"power={context.power_mode.value}: step down resource footprint"
            )
            for mid, alloc in allocations.items():
                if self._can_switch(mid, now):
                    nxt = self._step_variant(mid, alloc.active_variant_id, -1)
                    if nxt is not None:
                        actions.append(
                            PolicyAction(
                                action_type=ActionType.SWITCH_VARIANT,
                                target_model_id=mid,
                                params={"variant_id": nxt.variant_id},
                                reason=f"step down to {nxt.variant_id}",
                            )
                        )
                        self._record_switch(mid, now, -1)
                if alloc.batch_size > 1:
                    actions.append(
                        PolicyAction(
                            action_type=ActionType.SET_BATCH_SIZE,
                            target_model_id=mid,
                            params={"batch_size": 1},
                            reason="reduce batch size to 1",
                        )
                    )
        elif pressure == MemoryPressure.MEDIUM:
            reason = "medium memory pressure: trim background models"
            for mid, alloc in allocations.items():
                prio = prio_map.get(mid, PriorityClass.INTERACTIVE)
                if (prio == PriorityClass.BACKGROUND or falling) and self._can_switch(mid, now):
                    nxt = self._step_variant(mid, alloc.active_variant_id, -1)
                    if nxt is not None:
                        actions.append(
                            PolicyAction(
                                action_type=ActionType.SWITCH_VARIANT,
                                target_model_id=mid,
                                params={"variant_id": nxt.variant_id},
                                reason=f"trim {prio.value} model to {nxt.variant_id}",
                            )
                        )
                        self._record_switch(mid, now, -1)
        else:
            # LOW pressure, NORMAL thermal, not falling -> consider upgrading for accuracy
            reason = "low pressure & stable: recover higher-accuracy variant if headroom allows"
            if not falling and context.thermal_state == ThermalState.NORMAL:
                for mid, alloc in allocations.items():
                    if self._can_switch(mid, now):
                        nxt = self._step_variant(mid, alloc.active_variant_id, +1)
                        if nxt is not None and (
                            nxt.avg_latency_ms <= sla.max_p99_latency_ms
                            and context.predicted_free_ram_bytes
                            > (nxt.total_weight_bytes + nxt.peak_activation_bytes) * 1.5
                        ):
                            actions.append(
                                PolicyAction(
                                    action_type=ActionType.SWITCH_VARIANT,
                                    target_model_id=mid,
                                    params={"variant_id": nxt.variant_id},
                                    reason=(
                                        f"upgrade to {nxt.variant_id} "
                                        f"(acc={nxt.accuracy_proxy})"
                                    ),
                                )
                            )
                            self._record_switch(mid, now, +1)

        if not actions:
            actions.append(PolicyAction(action_type=ActionType.NOOP, reason="no change needed"))

        return PolicyDecision(
            timestamp_s=now,
            policy_name=self.name,
            actions=tuple(actions),
            context_snapshot=context,
            reason=reason,
        )
