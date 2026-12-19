"""Telemetry data structures and source protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    """Single point-in-time snapshot of system and process telemetry."""

    timestamp_s: float
    ram_total_bytes: int
    ram_used_bytes: int
    ram_available_bytes: int
    swap_total_bytes: int
    swap_used_bytes: int
    cpu_percent: float
    process_rss_bytes: int
    page_fault_rate: float = 0.0
    temperature_c: float | None = None
    battery_percent: float | None = None
    on_ac_power: bool | None = None

    @property
    def ram_utilization(self) -> float:
        """Fraction of total RAM currently unavailable (used)."""
        if self.ram_total_bytes <= 0:
            return 1.0
        used = self.ram_total_bytes - self.ram_available_bytes
        return max(0.0, min(1.0, used / self.ram_total_bytes))


@runtime_checkable
class TelemetrySource(Protocol):
    """Pluggable source of device telemetry samples."""

    @property
    def source_name(self) -> str: ...

    def sample(self) -> TelemetrySample: ...
