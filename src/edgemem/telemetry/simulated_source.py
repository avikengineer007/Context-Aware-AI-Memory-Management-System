"""Deterministic simulated telemetry source driven by scenario traces."""

from __future__ import annotations

from collections.abc import Sequence

from edgemem.telemetry.types import TelemetrySample


class SimulatedTelemetry:
    """Replays a deterministic sequence of TelemetrySample records."""

    def __init__(self, trace: Sequence[TelemetrySample], loop: bool = False) -> None:
        if not trace:
            raise ValueError("SimulatedTelemetry requires a non-empty trace.")
        self._trace = list(trace)
        self._loop = loop
        self._index = 0

    @property
    def source_name(self) -> str:
        return "simulated"

    @property
    def index(self) -> int:
        return self._index

    def reset(self) -> None:
        self._index = 0

    def sample(self) -> TelemetrySample:
        if self._index >= len(self._trace):
            if self._loop:
                self._index = 0
            else:
                return self._trace[-1]
        item = self._trace[self._index]
        self._index += 1
        return item
