from __future__ import annotations

from typing import Any

import psutil
import pytest

from edgemem.telemetry import (
    PsutilTelemetry,
    SimulatedTelemetry,
    TelemetrySample,
    TelemetrySource,
)


def test_simulated_telemetry_protocol_and_sequence() -> None:
    trace = [
        TelemetrySample(
            timestamp_s=0.0,
            ram_total_bytes=1000,
            ram_used_bytes=400,
            ram_available_bytes=600,
            swap_total_bytes=0,
            swap_used_bytes=0,
            cpu_percent=10.0,
            process_rss_bytes=100,
        ),
        TelemetrySample(
            timestamp_s=1.0,
            ram_total_bytes=1000,
            ram_used_bytes=700,
            ram_available_bytes=300,
            swap_total_bytes=0,
            swap_used_bytes=0,
            cpu_percent=50.0,
            process_rss_bytes=200,
        ),
    ]
    src = SimulatedTelemetry(trace)
    assert isinstance(src, TelemetrySource)
    assert src.source_name == "simulated"
    s0 = src.sample()
    s1 = src.sample()
    s2 = src.sample()  # clamps to last when loop=False
    assert s0.timestamp_s == 0.0
    assert s1.ram_available_bytes == 300
    assert s2 == s1
    assert s1.ram_utilization == pytest.approx(0.7)


def test_psutil_telemetry_samples_and_degrades_gracefully(monkeypatch: Any) -> None:
    t = [100.0]

    def fake_clock() -> float:
        t[0] += 0.5
        return t[0]

    src = PsutilTelemetry(clock=fake_clock)
    assert isinstance(src, TelemetrySource)
    s = src.sample()
    assert s.ram_total_bytes > 0
    assert s.ram_available_bytes >= 0
    assert s.process_rss_bytes > 0

    # Simulate sensor failure
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sensor offline")

    monkeypatch.setattr(psutil, "virtual_memory", boom)
    monkeypatch.setattr(psutil, "cpu_percent", boom)
    fallback = src.sample()
    assert fallback.ram_total_bytes > 0
    assert fallback.cpu_percent == 0.0
