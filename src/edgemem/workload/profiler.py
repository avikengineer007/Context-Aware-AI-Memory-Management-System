"""Rolling workload profiler per (model_id, input_size_bucket)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from edgemem.workload.types import PriorityClass, WorkloadProfile


@dataclass
class _BucketState:
    priority: PriorityClass
    weight_bytes_per_layer: tuple[int, ...]
    kv_bytes_per_token: int
    latencies_ms: deque[float]
    timestamps_s: deque[float]
    peak_activation_bytes: int = 0
    sample_count: int = 0


class WorkloadProfiler:
    """Tracks rolling latency, activation memory, and request rate per model & bucket."""

    def __init__(self, window_size: int = 64) -> None:
        self._window_size = max(4, window_size)
        self._buckets: dict[tuple[str, str], _BucketState] = {}

    def register(
        self,
        model_id: str,
        input_size_bucket: str = "default",
        priority: PriorityClass = PriorityClass.INTERACTIVE,
        weight_bytes_per_layer: tuple[int, ...] = (),
        kv_bytes_per_token: int = 0,
    ) -> None:
        key = (model_id, input_size_bucket)
        if key not in self._buckets:
            self._buckets[key] = _BucketState(
                priority=priority,
                weight_bytes_per_layer=weight_bytes_per_layer,
                kv_bytes_per_token=kv_bytes_per_token,
                latencies_ms=deque(maxlen=self._window_size),
                timestamps_s=deque(maxlen=self._window_size),
            )

    def record(
        self,
        model_id: str,
        latency_ms: float,
        peak_activation_bytes: int,
        timestamp_s: float,
        input_size_bucket: str = "default",
        priority: PriorityClass = PriorityClass.INTERACTIVE,
        weight_bytes_per_layer: tuple[int, ...] = (),
        kv_bytes_per_token: int = 0,
    ) -> None:
        key = (model_id, input_size_bucket)
        if key not in self._buckets:
            self.register(
                model_id=model_id,
                input_size_bucket=input_size_bucket,
                priority=priority,
                weight_bytes_per_layer=weight_bytes_per_layer,
                kv_bytes_per_token=kv_bytes_per_token,
            )
        st = self._buckets[key]
        st.latencies_ms.append(float(latency_ms))
        st.timestamps_s.append(float(timestamp_s))
        st.peak_activation_bytes = max(st.peak_activation_bytes, int(peak_activation_bytes))
        st.sample_count += 1
        if weight_bytes_per_layer:
            st.weight_bytes_per_layer = weight_bytes_per_layer

    def get_profile(
        self, model_id: str, input_size_bucket: str = "default"
    ) -> WorkloadProfile | None:
        st = self._buckets.get((model_id, input_size_bucket))
        if st is None:
            return None
        lats = list(st.latencies_ms)
        if lats:
            arr = np.asarray(lats, dtype=np.float64)
            avg_lat = float(np.mean(arr))
            p95_lat = float(np.percentile(arr, 95))
            p99_lat = float(np.percentile(arr, 99))
        else:
            avg_lat = p95_lat = p99_lat = 0.0

        rps = 0.0
        if len(st.timestamps_s) >= 2:
            dt = st.timestamps_s[-1] - st.timestamps_s[0]
            if dt > 1e-6:
                rps = (len(st.timestamps_s) - 1) / dt

        return WorkloadProfile(
            model_id=model_id,
            input_size_bucket=input_size_bucket,
            priority=st.priority,
            peak_activation_bytes=st.peak_activation_bytes,
            weight_bytes_per_layer=st.weight_bytes_per_layer,
            kv_bytes_per_token=st.kv_bytes_per_token,
            avg_latency_ms=avg_lat,
            p95_latency_ms=p95_lat,
            p99_latency_ms=p99_lat,
            request_rate_rps=rps,
            sample_count=st.sample_count,
        )

    def all_profiles(self) -> list[WorkloadProfile]:
        profiles: list[WorkloadProfile] = []
        for model_id, bucket in self._buckets:
            prof = self.get_profile(model_id, bucket)
            if prof is not None:
                profiles.append(prof)
        return profiles
