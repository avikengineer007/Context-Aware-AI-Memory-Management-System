"""KVCacheManager: dynamic KV-cache sizing and sliding-window eviction under pressure."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _KVEntry:
    model_id: str
    max_bytes: int
    bytes_per_token: int
    num_tokens: int = 0
    sink_tokens: int = 4

    @property
    def used_bytes(self) -> int:
        return self.num_tokens * self.bytes_per_token


class KVCacheManager:
    """Manages per-LLM KV-cache budgets with sliding-window eviction."""

    def __init__(self, global_pool_bytes: int) -> None:
        if global_pool_bytes < 0:
            raise ValueError("global_pool_bytes must be non-negative")
        self._pool_bytes = int(global_pool_bytes)
        self._entries: dict[str, _KVEntry] = {}

    @property
    def global_pool_bytes(self) -> int:
        return self._pool_bytes

    def total_used_bytes(self) -> int:
        return sum(e.used_bytes for e in self._entries.values())

    def total_reserved_bytes(self) -> int:
        return sum(e.max_bytes for e in self._entries.values())

    def register(
        self, model_id: str, max_bytes: int, bytes_per_token: int, sink_tokens: int = 4
    ) -> None:
        if bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be positive")
        clamped = min(max(0, max_bytes), self._pool_bytes)
        self._entries[model_id] = _KVEntry(
            model_id=model_id,
            max_bytes=clamped,
            bytes_per_token=bytes_per_token,
            sink_tokens=sink_tokens,
        )

    def get_used_bytes(self, model_id: str) -> int:
        e = self._entries.get(model_id)
        return e.used_bytes if e is not None else 0

    def get_max_bytes(self, model_id: str) -> int:
        e = self._entries.get(model_id)
        return e.max_bytes if e is not None else 0

    def get_tokens(self, model_id: str) -> int:
        e = self._entries.get(model_id)
        return e.num_tokens if e is not None else 0

    def append_tokens(self, model_id: str, n_tokens: int) -> int:
        """Append tokens, evicting oldest non-sink tokens if exceeding max_bytes."""
        e = self._entries.get(model_id)
        if e is None or n_tokens <= 0:
            return 0
        e.num_tokens += n_tokens
        max_tokens = e.max_bytes // e.bytes_per_token
        evicted = 0
        if e.num_tokens > max_tokens:
            evicted = e.num_tokens - max_tokens
            # Keep sink tokens + most recent window up to max_tokens
            e.num_tokens = max_tokens
        return evicted

    def resize(self, model_id: str, new_max_bytes: int) -> int:
        """Resize a model's KV-cache budget; returns bytes freed via sliding-window eviction."""
        e = self._entries.get(model_id)
        if e is None:
            return 0
        old_used = e.used_bytes
        other_reserved = sum(v.max_bytes for k, v in self._entries.items() if k != model_id)
        allowed = max(0, min(new_max_bytes, self._pool_bytes - other_reserved))
        e.max_bytes = allowed
        max_tokens = allowed // e.bytes_per_token
        if e.num_tokens > max_tokens:
            e.num_tokens = max_tokens
        return max(0, old_used - e.used_bytes)

    def set_pool_bytes(self, new_pool_bytes: int) -> int:
        self._pool_bytes = max(0, int(new_pool_bytes))
        freed = 0
        if self.total_reserved_bytes() > self._pool_bytes and self._entries:
            scale = self._pool_bytes / max(1, self.total_reserved_bytes())
            for mid, e in list(self._entries.items()):
                freed += self.resize(mid, int(e.max_bytes * scale))
        return freed

    def flush(self, model_id: str) -> int:
        e = self._entries.get(model_id)
        if e is None:
            return 0
        freed = e.used_bytes
        e.num_tokens = 0
        return freed
