"""Real-device telemetry source backed by psutil with graceful fallbacks."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable

import psutil

from edgemem.config import TelemetryConfig
from edgemem.logging import get_logger
from edgemem.telemetry.types import TelemetrySample

_log = get_logger(__name__)


class PsutilTelemetry:
    """Samples live host and process telemetry via psutil."""

    def __init__(
        self,
        config: TelemetryConfig | None = None,
        clock: Callable[[], float] | None = None,
        pid: int | None = None,
    ) -> None:
        self._config = config or TelemetryConfig()
        self._clock = clock or time.monotonic
        self._process = psutil.Process(pid or os.getpid())
        self._prev_faults: int | None = None
        self._prev_time_s: float | None = None
        self._warned_missing: set[str] = set()
        # Prime cpu_percent so subsequent calls return non-zero deltas
        with contextlib.suppress(Exception):
            psutil.cpu_percent(interval=None)

    @property
    def source_name(self) -> str:
        return "psutil"

    def _warn_once(self, sensor: str, exc: Exception | str) -> None:
        if sensor not in self._warned_missing:
            self._warned_missing.add(sensor)
            _log.warning("telemetry_sensor_unavailable", sensor=sensor, detail=str(exc))

    def _read_temperature_c(self) -> float | None:
        fn = getattr(psutil, "sensors_temperatures", None)
        if fn is None:
            return None
        try:
            temps = fn()
            if not temps:
                return None
            readings = [entry.current for entries in temps.values() for entry in entries]
            return float(max(readings)) if readings else None
        except Exception as exc:
            self._warn_once("temperature", exc)
            return None

    def _read_battery(self) -> tuple[float | None, bool | None]:
        fn = getattr(psutil, "sensors_battery", None)
        if fn is None:
            return None, None
        try:
            batt = fn()
            if batt is None:
                return None, None
            return float(batt.percent), bool(batt.power_plugged)
        except Exception as exc:
            self._warn_once("battery", exc)
            return None, None

    def _read_page_fault_rate(self, now_s: float) -> float:
        try:
            mem_info = self._process.memory_info()
            # Windows has num_page_faults; Linux has pfaults / majflt via getrusage or /proc
            faults = getattr(mem_info, "num_page_faults", None)
            if faults is None:
                faults = getattr(mem_info, "pfaults", None)
            if faults is None:
                return 0.0
            faults_int = int(faults)
            rate = 0.0
            if self._prev_faults is not None and self._prev_time_s is not None:
                dt = now_s - self._prev_time_s
                if dt > 0:
                    rate = max(0.0, (faults_int - self._prev_faults) / dt)
            self._prev_faults = faults_int
            self._prev_time_s = now_s
            return rate
        except Exception as exc:
            self._warn_once("page_faults", exc)
            return 0.0

    def sample(self) -> TelemetrySample:
        now_s = self._clock()
        try:
            vm = psutil.virtual_memory()
            ram_total = int(vm.total)
            ram_used = int(vm.used)
            ram_available = int(vm.available)
        except Exception as exc:
            self._warn_once("virtual_memory", exc)
            ram_total = self._config.fallback_ram_total_bytes
            ram_available = self._config.fallback_ram_available_bytes
            ram_used = max(0, ram_total - ram_available)

        try:
            sw = psutil.swap_memory()
            swap_total = int(sw.total)
            swap_used = int(sw.used)
        except Exception as exc:
            self._warn_once("swap_memory", exc)
            swap_total = 0
            swap_used = 0

        try:
            cpu_pct = float(psutil.cpu_percent(interval=None))
        except Exception as exc:
            self._warn_once("cpu_percent", exc)
            cpu_pct = 0.0

        try:
            rss = int(self._process.memory_info().rss)
        except Exception as exc:
            self._warn_once("process_rss", exc)
            rss = 0

        temp_c = self._read_temperature_c()
        batt_pct, on_ac = self._read_battery()
        pf_rate = self._read_page_fault_rate(now_s)

        return TelemetrySample(
            timestamp_s=now_s,
            ram_total_bytes=ram_total,
            ram_used_bytes=ram_used,
            ram_available_bytes=ram_available,
            swap_total_bytes=swap_total,
            swap_used_bytes=swap_used,
            cpu_percent=cpu_pct,
            process_rss_bytes=rss,
            page_fault_rate=pf_rate,
            temperature_c=temp_c,
            battery_percent=batt_pct,
            on_ac_power=on_ac,
        )
