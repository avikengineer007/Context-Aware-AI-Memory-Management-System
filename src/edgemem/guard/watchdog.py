"""OOMGuard: hard-ceiling watchdog, emergency shed mode, and auto-recovery."""

from __future__ import annotations

from dataclasses import dataclass

from edgemem.allocator.types import Allocator
from edgemem.config import GuardConfig
from edgemem.context.types import ContextState, MemoryPressure
from edgemem.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GuardStatus:
    emergency_mode: bool
    triggered_shed: bool
    recovered: bool
    bytes_freed: int


class OOMGuard:
    """Monitors memory ceiling and triggers emergency shedding before OOM."""

    def __init__(self, config: GuardConfig | None = None) -> None:
        self._config = config or GuardConfig()
        self._emergency_mode = False
        self._low_pressure_since_s: float | None = None
        self._shed_count = 0

    @property
    def emergency_mode(self) -> bool:
        return self._emergency_mode

    @property
    def shed_count(self) -> int:
        return self._shed_count

    def check(self, context: ContextState, allocator: Allocator) -> GuardStatus:
        sample = context.raw_sample
        ceiling = int(sample.ram_total_bytes * self._config.hard_ceiling_fraction)
        system_used = sample.ram_total_bytes - sample.ram_available_bytes
        accounted = allocator.total_accounted_bytes()
        usable_budget = allocator.global_budget_bytes - allocator.os_headroom_bytes

        over_ceiling = system_used >= ceiling or accounted > usable_budget
        if over_ceiling:
            self._low_pressure_since_s = None
            target_free = int(sample.ram_total_bytes * self._config.emergency_target_free_fraction)
            res = allocator.emergency_shed(target_free)
            self._emergency_mode = True
            self._shed_count += 1
            _log.warning(
                "guard_emergency_shed",
                timestamp_s=context.timestamp_s,
                system_used=system_used,
                ceiling=ceiling,
                accounted=accounted,
                usable_budget=usable_budget,
                bytes_freed=res.bytes_freed,
            )
            return GuardStatus(
                emergency_mode=True,
                triggered_shed=True,
                recovered=False,
                bytes_freed=res.bytes_freed,
            )

        if self._emergency_mode:
            if context.memory_pressure in (MemoryPressure.LOW, MemoryPressure.MEDIUM):
                if self._low_pressure_since_s is None:
                    self._low_pressure_since_s = context.timestamp_s
                elif (
                    context.timestamp_s - self._low_pressure_since_s
                    >= self._config.recovery_cooldown_s
                ):
                    self._emergency_mode = False
                    self._low_pressure_since_s = None
                    _log.info("guard_recovered", timestamp_s=context.timestamp_s)
                    return GuardStatus(
                        emergency_mode=False,
                        triggered_shed=False,
                        recovered=True,
                        bytes_freed=0,
                    )
            else:
                self._low_pressure_since_s = None

        return GuardStatus(
            emergency_mode=self._emergency_mode,
            triggered_shed=False,
            recovered=False,
            bytes_freed=0,
        )
