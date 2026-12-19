"""Context analyzer with hysteresis state transitions and EWMA+slope prediction."""

from __future__ import annotations

from collections import deque

from edgemem.config import ContextConfig
from edgemem.context.types import (
    ContextState,
    MemoryPressure,
    PowerMode,
    ThermalState,
    TrendDirection,
)
from edgemem.telemetry.types import TelemetrySample

_PRESSURE_ORDER: dict[MemoryPressure, int] = {
    MemoryPressure.LOW: 0,
    MemoryPressure.MEDIUM: 1,
    MemoryPressure.HIGH: 2,
    MemoryPressure.CRITICAL: 3,
}


class HysteresisContextAnalyzer:
    """Converts TelemetrySample stream into ContextState with anti-flap hysteresis."""

    def __init__(self, config: ContextConfig | None = None) -> None:
        self._config = config or ContextConfig()
        self._pressure: MemoryPressure = MemoryPressure.LOW
        self._ewma_free_ram: float | None = None
        self._history: deque[tuple[float, float]] = deque(
            maxlen=max(2, self._config.slope_window_samples)
        )

    def reset(self) -> None:
        self._pressure = MemoryPressure.LOW
        self._ewma_free_ram = None
        self._history.clear()

    def _next_pressure(self, util: float) -> MemoryPressure:
        cfg = self._config
        cur = self._pressure

        # Escalate immediately if utilization crosses an enter threshold
        if util >= cfg.pressure_enter_critical:
            return MemoryPressure.CRITICAL
        if util >= cfg.pressure_enter_high:
            return (
                MemoryPressure.CRITICAL
                if cur == MemoryPressure.CRITICAL and util >= cfg.pressure_exit_critical
                else MemoryPressure.HIGH
            )
        if util >= cfg.pressure_enter_medium:
            if cur == MemoryPressure.CRITICAL and util >= cfg.pressure_exit_critical:
                return MemoryPressure.CRITICAL
            if (
                _PRESSURE_ORDER[cur] >= _PRESSURE_ORDER[MemoryPressure.HIGH]
                and util >= cfg.pressure_exit_high
            ):
                return MemoryPressure.HIGH
            return MemoryPressure.MEDIUM

        # Below enter_medium: step down respecting exit thresholds
        if cur == MemoryPressure.CRITICAL and util >= cfg.pressure_exit_critical:
            return MemoryPressure.CRITICAL
        if (
            _PRESSURE_ORDER[cur] >= _PRESSURE_ORDER[MemoryPressure.HIGH]
            and util >= cfg.pressure_exit_high
        ):
            return MemoryPressure.HIGH
        if (
            _PRESSURE_ORDER[cur] >= _PRESSURE_ORDER[MemoryPressure.MEDIUM]
            and util >= cfg.pressure_exit_medium
        ):
            return MemoryPressure.MEDIUM
        return MemoryPressure.LOW

    def _classify_thermal(self, temp_c: float | None) -> ThermalState:
        if temp_c is None:
            return ThermalState.NORMAL
        if temp_c >= self._config.thermal_throttling_c:
            return ThermalState.THROTTLING
        if temp_c >= self._config.thermal_warm_c:
            return ThermalState.WARM
        return ThermalState.NORMAL

    def _classify_power(
        self, battery_percent: float | None, on_ac: bool | None
    ) -> PowerMode:
        if on_ac is True or battery_percent is None:
            return PowerMode.AC
        if battery_percent <= self._config.battery_low_percent:
            return PowerMode.BATTERY_LOW
        return PowerMode.BATTERY_HIGH

    def _compute_slope(self) -> float:
        n = len(self._history)
        if n < 2:
            return 0.0
        t0 = self._history[0][0]
        xs = [t - t0 for t, _ in self._history]
        ys = [y for _, y in self._history]
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
        den = sum((x - x_mean) ** 2 for x in xs)
        if den <= 1e-12:
            return 0.0
        return num / den

    def update(self, sample: TelemetrySample) -> ContextState:
        cfg = self._config
        self._pressure = self._next_pressure(sample.ram_utilization)

        avail = float(sample.ram_available_bytes)
        if self._ewma_free_ram is None:
            self._ewma_free_ram = avail
        else:
            alpha = cfg.ewma_alpha
            self._ewma_free_ram = alpha * avail + (1.0 - alpha) * self._ewma_free_ram

        self._history.append((sample.timestamp_s, self._ewma_free_ram))
        slope = self._compute_slope()

        if slope > cfg.trend_deadband_bytes_per_sec:
            trend = TrendDirection.RISING
        elif slope < -cfg.trend_deadband_bytes_per_sec:
            trend = TrendDirection.FALLING
        else:
            trend = TrendDirection.STABLE

        predicted = int(self._ewma_free_ram + slope * cfg.prediction_horizon_s)
        predicted = max(0, min(sample.ram_total_bytes, predicted))

        return ContextState(
            timestamp_s=sample.timestamp_s,
            memory_pressure=self._pressure,
            thermal_state=self._classify_thermal(sample.temperature_c),
            power_mode=self._classify_power(sample.battery_percent, sample.on_ac_power),
            ram_trend=trend,
            ram_slope_bytes_per_sec=slope,
            ewma_free_ram_bytes=self._ewma_free_ram,
            predicted_free_ram_bytes=predicted,
            prediction_horizon_s=cfg.prediction_horizon_s,
            cpu_percent=sample.cpu_percent,
            process_rss_bytes=sample.process_rss_bytes,
            raw_sample=sample,
        )
