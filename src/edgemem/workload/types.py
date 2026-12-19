"""Workload profile, priority, and SLA contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class PriorityClass(StrEnum):
    REALTIME = "realtime"
    INTERACTIVE = "interactive"
    BACKGROUND = "background"


@dataclass(frozen=True, slots=True)
class SLAConfig:
    """Service-level agreement constraints for inference workloads."""

    max_p99_latency_ms: float = 150.0
    min_accuracy_proxy: float = 0.85
    max_oom_events: int = 0


@dataclass(frozen=True, slots=True)
class WorkloadProfile:
    """Rolling resource & latency profile for a (model_id, input_size_bucket)."""

    model_id: str
    input_size_bucket: str
    priority: PriorityClass
    peak_activation_bytes: int
    weight_bytes_per_layer: tuple[int, ...]
    kv_bytes_per_token: int
    avg_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    request_rate_rps: float
    sample_count: int
