"""YAML configuration loading and typed settings for EdgeMem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    interval_s: float = 0.5
    fallback_ram_total_bytes: int = 2 * 1024**3
    fallback_ram_available_bytes: int = 1024**3


@dataclass(frozen=True, slots=True)
class ContextConfig:
    prediction_horizon_s: float = 5.0
    ewma_alpha: float = 0.35
    slope_window_samples: int = 6
    trend_deadband_bytes_per_sec: float = 1024.0 * 1024.0
    pressure_enter_medium: float = 0.60
    pressure_exit_medium: float = 0.52
    pressure_enter_high: float = 0.78
    pressure_exit_high: float = 0.70
    pressure_enter_critical: float = 0.90
    pressure_exit_critical: float = 0.83
    thermal_warm_c: float = 70.0
    thermal_throttling_c: float = 82.0
    battery_low_percent: float = 20.0


@dataclass(frozen=True, slots=True)
class AllocatorConfig:
    global_budget_bytes: int = 1024**3
    os_headroom_fraction: float = 0.15
    arena_fraction: float = 0.25
    kv_cache_fraction: float = 0.15
    prefetch_layers: int = 2
    page_size_bytes: int = 4096


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    kind: str = "rule_based"
    switch_cooldown_s: float = 4.0
    min_confidence_for_learned: float = 0.55


@dataclass(frozen=True, slots=True)
class GuardConfig:
    hard_ceiling_fraction: float = 0.95
    emergency_target_free_fraction: float = 0.20
    recovery_cooldown_s: float = 5.0


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    level: str = "INFO"
    json_lines: bool = True


@dataclass(frozen=True, slots=True)
class EdgeMemConfig:
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    allocator: AllocatorConfig = field(default_factory=AllocatorConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(path: str | Path | None = None) -> EdgeMemConfig:
    """Load EdgeMem configuration from a YAML file, falling back to defaults."""
    if path is None:
        return EdgeMemConfig()
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    return EdgeMemConfig(
        telemetry=_merge_dataclass(TelemetryConfig, data.get("telemetry")),
        context=_merge_dataclass(ContextConfig, data.get("context")),
        allocator=_merge_dataclass(AllocatorConfig, data.get("allocator")),
        policy=_merge_dataclass(PolicyConfig, data.get("policy")),
        guard=_merge_dataclass(GuardConfig, data.get("guard")),
        logging=_merge_dataclass(LoggingConfig, data.get("logging")),
    )
