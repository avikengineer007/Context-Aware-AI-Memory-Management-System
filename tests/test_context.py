from __future__ import annotations

from edgemem.config import ContextConfig
from edgemem.context import (
    ContextAnalyzer,
    HysteresisContextAnalyzer,
    MemoryPressure,
    PowerMode,
    ThermalState,
    TrendDirection,
)
from edgemem.telemetry import TelemetrySample


def _sample(
    ts: float, avail_mb: int, total_mb: int = 1000, temp: float | None = None
) -> TelemetrySample:
    avail = avail_mb * 1024 * 1024
    total = total_mb * 1024 * 1024
    return TelemetrySample(
        timestamp_s=ts,
        ram_total_bytes=total,
        ram_used_bytes=total - avail,
        ram_available_bytes=avail,
        swap_total_bytes=0,
        swap_used_bytes=0,
        cpu_percent=25.0,
        process_rss_bytes=50 * 1024 * 1024,
        temperature_c=temp,
        battery_percent=15.0,
        on_ac_power=False,
    )


def test_hysteresis_prevents_flapping() -> None:
    cfg = ContextConfig(
        pressure_enter_medium=0.60,
        pressure_exit_medium=0.50,
        pressure_enter_high=0.80,
        pressure_exit_high=0.70,
    )
    analyzer = HysteresisContextAnalyzer(cfg)
    assert isinstance(analyzer, ContextAnalyzer)

    # 55% used -> still LOW
    s1 = analyzer.update(_sample(0.0, 450))
    assert s1.memory_pressure == MemoryPressure.LOW

    # 62% used -> enters MEDIUM
    s2 = analyzer.update(_sample(1.0, 380))
    assert s2.memory_pressure == MemoryPressure.MEDIUM

    # Drops to 55% used -> stays MEDIUM (above exit_medium=0.50)
    s3 = analyzer.update(_sample(2.0, 450))
    assert s3.memory_pressure == MemoryPressure.MEDIUM

    # Drops to 45% used -> exits to LOW
    s4 = analyzer.update(_sample(3.0, 550))
    assert s4.memory_pressure == MemoryPressure.LOW


def test_trend_prediction_falling_ram() -> None:
    cfg = ContextConfig(
        ewma_alpha=1.0,
        slope_window_samples=4,
        prediction_horizon_s=5.0,
        trend_deadband_bytes_per_sec=1024 * 1024,
    )
    analyzer = HysteresisContextAnalyzer(cfg)
    # Free RAM drops by 20 MB/s
    for i in range(4):
        state = analyzer.update(_sample(float(i), 800 - 20 * i))

    assert state.ram_trend == TrendDirection.FALLING
    assert state.ram_slope_bytes_per_sec < -10 * 1024 * 1024
    # At t=3, avail=740MB, slope=-20MB/s, horizon=5s -> ~640MB
    assert state.predicted_free_ram_bytes < 700 * 1024 * 1024


def test_thermal_and_power_classification() -> None:
    analyzer = HysteresisContextAnalyzer()
    state = analyzer.update(_sample(0.0, 800, temp=85.0))
    assert state.thermal_state == ThermalState.THROTTLING
    assert state.power_mode == PowerMode.BATTERY_LOW
