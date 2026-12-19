"""Context state data structures and analyzer protocol."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from edgemem.telemetry.types import TelemetrySample


class MemoryPressure(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ThermalState(StrEnum):
    NORMAL = "normal"
    WARM = "warm"
    THROTTLING = "throttling"


class PowerMode(StrEnum):
    AC = "ac"
    BATTERY_HIGH = "battery_high"
    BATTERY_LOW = "battery_low"


class TrendDirection(StrEnum):
    FALLING = "falling"
    STABLE = "stable"
    RISING = "rising"


@dataclass(frozen=True, slots=True)
class ContextState:
    """Derived device context with hysteresis and short-horizon RAM prediction."""

    timestamp_s: float
    memory_pressure: MemoryPressure
    thermal_state: ThermalState
    power_mode: PowerMode
    ram_trend: TrendDirection
    ram_slope_bytes_per_sec: float
    ewma_free_ram_bytes: float
    predicted_free_ram_bytes: int
    prediction_horizon_s: float
    cpu_percent: float
    process_rss_bytes: int
    raw_sample: TelemetrySample


@runtime_checkable
class ContextAnalyzer(Protocol):
    """Transforms raw TelemetrySamples into stabilized ContextStates."""

    def update(self, sample: TelemetrySample) -> ContextState: ...

    def reset(self) -> None: ...
