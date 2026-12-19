"""Deterministic scenario trace generators for EdgeMem simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from edgemem.sim.profiles import DeviceProfile


class ScenarioName(StrEnum):
    STEADY = "steady"
    BURSTY = "bursty"
    LEAKING_NEIGHBOUR = "leaking_neighbour"
    THERMAL_THROTTLING = "thermal_throttling"
    LOW_BATTERY = "low_battery"
    MULTI_MODEL_CONTENTION = "multi_model_contention"


@dataclass(frozen=True, slots=True)
class ScenarioStep:
    """Per-tick external environment conditions."""

    timestamp_s: float
    external_ram_bytes: int
    arrival_rate_mult: float
    temperature_c: float
    battery_percent: float
    on_ac_power: bool


def generate_scenario(
    name: ScenarioName | str,
    profile: DeviceProfile,
    seed: int = 42,
    duration_s: float = 120.0,
    dt_s: float = 0.5,
) -> list[ScenarioStep]:
    """Generate a deterministic trace of external device conditions."""
    sname = ScenarioName(name)
    rng = np.random.default_rng(seed)
    steps = max(1, int(duration_s / dt_s))
    headroom = max(1, profile.total_ram_bytes - profile.os_base_ram_bytes)
    trace: list[ScenarioStep] = []

    for i in range(steps):
        t = i * dt_s
        frac = i / max(1, steps - 1)
        noise = float(rng.normal(0.0, 0.01))

        ext_ram = int(0.05 * headroom)
        arr_mult = 1.0
        temp_c = 48.0 + 4.0 * math.sin(frac * math.pi)
        batt = 90.0
        on_ac = True

        if sname == ScenarioName.STEADY:
            ext_ram = int((0.10 + noise) * headroom)
            arr_mult = 1.0

        elif sname == ScenarioName.BURSTY:
            # Periodic high-rate bursts that spike activation & neighbour memory
            in_burst = (int(t) % 24) in range(6, 14)
            arr_mult = 3.2 if in_burst else 0.8
            ext_ram = int(((0.48 if in_burst else 0.12) + noise) * headroom)
            temp_c = 66.0 if in_burst else 50.0

        elif sname == ScenarioName.LEAKING_NEIGHBOUR:
            # Neighbour process leaks RAM steadily from 5% up to ~58% of non-OS RAM
            leak_frac = min(0.58, 0.05 + 0.65 * frac)
            ext_ram = int(max(0.0, leak_frac + noise) * headroom)
            arr_mult = 1.2

        elif sname == ScenarioName.THERMAL_THROTTLING:
            ext_ram = int((0.20 + noise) * headroom)
            temp_c = 55.0 + 33.0 * math.sin(frac * math.pi)  # peaks at 88C (>82C throttling)
            arr_mult = 1.5

        elif sname == ScenarioName.LOW_BATTERY:
            ext_ram = int((0.22 + noise) * headroom)
            on_ac = False
            batt = max(5.0, 45.0 - 40.0 * frac)
            arr_mult = 1.0

        elif sname == ScenarioName.MULTI_MODEL_CONTENTION:
            # Oscillating contention + moderate neighbour pressure
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * frac * 2.5)
            ext_ram = int((0.18 + 0.35 * wave + noise) * headroom)
            arr_mult = 1.2 + 1.8 * wave
            temp_c = 55.0 + 22.0 * wave

        trace.append(
            ScenarioStep(
                timestamp_s=round(t, 4),
                external_ram_bytes=max(0, min(headroom, ext_ram)),
                arrival_rate_mult=max(0.2, arr_mult),
                temperature_c=round(temp_c, 2),
                battery_percent=round(batt, 2),
                on_ac_power=on_ac,
            )
        )
    return trace
