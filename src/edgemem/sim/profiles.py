"""Device profiles for deterministic edge simulation."""

from __future__ import annotations

from dataclasses import dataclass

_MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Hardware and OS baseline constraints for an edge device class."""

    name: str
    total_ram_bytes: int
    os_base_ram_bytes: int
    ai_budget_bytes: int
    cpu_cores: int
    oom_threshold_fraction: float = 0.96
    base_power_watts: float = 3.5


DEVICE_PROFILES: dict[str, DeviceProfile] = {
    "512MB-IoT": DeviceProfile(
        name="512MB-IoT",
        total_ram_bytes=512 * _MIB,
        os_base_ram_bytes=160 * _MIB,
        ai_budget_bytes=280 * _MIB,
        cpu_cores=2,
        base_power_watts=2.0,
    ),
    "2GB-Pi": DeviceProfile(
        name="2GB-Pi",
        total_ram_bytes=2048 * _MIB,
        os_base_ram_bytes=480 * _MIB,
        ai_budget_bytes=1200 * _MIB,
        cpu_cores=4,
        base_power_watts=4.5,
    ),
    "4GB-Jetson": DeviceProfile(
        name="4GB-Jetson",
        total_ram_bytes=4096 * _MIB,
        os_base_ram_bytes=800 * _MIB,
        ai_budget_bytes=2600 * _MIB,
        cpu_cores=4,
        base_power_watts=7.5,
    ),
}


def get_device_profile(name: str) -> DeviceProfile:
    if name not in DEVICE_PROFILES:
        raise KeyError(f"Unknown device profile '{name}'. Available: {list(DEVICE_PROFILES)}")
    return DEVICE_PROFILES[name]
