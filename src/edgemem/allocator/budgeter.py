"""MemoryBudgeter: splits a global memory budget across models, arena, KV-cache, and OS headroom."""

from __future__ import annotations


class MemoryBudgeter:
    """Enforces a strict global memory ceiling with reserved OS headroom."""

    def __init__(
        self,
        global_budget_bytes: int,
        os_headroom_fraction: float = 0.15,
    ) -> None:
        if global_budget_bytes <= 0:
            raise ValueError("global_budget_bytes must be positive")
        if not (0.0 <= os_headroom_fraction < 1.0):
            raise ValueError("os_headroom_fraction must be in [0, 1)")
        self._global_budget_bytes = int(global_budget_bytes)
        self._os_headroom_fraction = float(os_headroom_fraction)
        self._os_headroom_bytes = int(self._global_budget_bytes * self._os_headroom_fraction)
        self._usable_budget_bytes = self._global_budget_bytes - self._os_headroom_bytes
        self._model_budgets: dict[str, int] = {}
        self._shared_arena_bytes: int = 0
        self._kv_pool_bytes: int = 0

    @property
    def global_budget_bytes(self) -> int:
        return self._global_budget_bytes

    @property
    def os_headroom_bytes(self) -> int:
        return self._os_headroom_bytes

    @property
    def usable_budget_bytes(self) -> int:
        return self._usable_budget_bytes

    @property
    def shared_arena_bytes(self) -> int:
        return self._shared_arena_bytes

    @property
    def kv_pool_bytes(self) -> int:
        return self._kv_pool_bytes

    def total_allocated_bytes(self) -> int:
        return (
            sum(self._model_budgets.values())
            + self._shared_arena_bytes
            + self._kv_pool_bytes
        )

    def remaining_bytes(self) -> int:
        return max(0, self._usable_budget_bytes - self.total_allocated_bytes())

    def get_model_budget(self, model_id: str) -> int:
        return self._model_budgets.get(model_id, 0)

    def all_model_budgets(self) -> dict[str, int]:
        return dict(self._model_budgets)

    def set_shared_arena(self, size_bytes: int) -> bool:
        if size_bytes < 0:
            return False
        delta = size_bytes - self._shared_arena_bytes
        if delta > self.remaining_bytes():
            return False
        self._shared_arena_bytes = size_bytes
        return True

    def set_kv_pool(self, size_bytes: int) -> bool:
        if size_bytes < 0:
            return False
        delta = size_bytes - self._kv_pool_bytes
        if delta > self.remaining_bytes():
            return False
        self._kv_pool_bytes = size_bytes
        return True

    def allocate_model(self, model_id: str, requested_bytes: int) -> bool:
        """Assign or resize a model's budget without exceeding usable_budget_bytes."""
        if requested_bytes < 0:
            return False
        current = self._model_budgets.get(model_id, 0)
        delta = requested_bytes - current
        if delta > self.remaining_bytes():
            return False
        self._model_budgets[model_id] = requested_bytes
        return True

    def release_model(self, model_id: str) -> int:
        return self._model_budgets.pop(model_id, 0)

    def update_global_budget(self, new_global_budget_bytes: int) -> None:
        if new_global_budget_bytes <= 0:
            raise ValueError("new_global_budget_bytes must be positive")
        self._global_budget_bytes = int(new_global_budget_bytes)
        self._os_headroom_bytes = int(self._global_budget_bytes * self._os_headroom_fraction)
        self._usable_budget_bytes = self._global_budget_bytes - self._os_headroom_bytes
