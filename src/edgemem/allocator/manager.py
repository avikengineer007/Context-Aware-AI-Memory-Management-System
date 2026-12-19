"""EdgeMemAllocator: unified Allocator facade coordinating all memory pools."""

from __future__ import annotations

from collections.abc import Mapping

from edgemem.allocator.arena import TensorArena
from edgemem.allocator.budgeter import MemoryBudgeter
from edgemem.allocator.kv_cache import KVCacheManager
from edgemem.allocator.switcher import VariantSwitcher
from edgemem.allocator.types import ActionResult, ModelAllocation
from edgemem.allocator.weights import WeightManager
from edgemem.config import AllocatorConfig
from edgemem.modelzoo.registry import ModelRegistry
from edgemem.policy.types import ActionType, PolicyAction


class EdgeMemAllocator:
    """Concrete Allocator enforcing global budget across all memory pools."""

    def __init__(
        self,
        registry: ModelRegistry,
        config: AllocatorConfig | None = None,
    ) -> None:
        self._config = config or AllocatorConfig()
        self._registry = registry
        self._budgeter = MemoryBudgeter(
            global_budget_bytes=self._config.global_budget_bytes,
            os_headroom_fraction=self._config.os_headroom_fraction,
        )
        usable = self._budgeter.usable_budget_bytes
        arena_cap = max(4096, int(usable * self._config.arena_fraction))
        kv_cap = max(0, int(usable * self._config.kv_cache_fraction))
        weights_cap = max(0, usable - arena_cap - kv_cap)

        self._budgeter.set_shared_arena(arena_cap)
        self._budgeter.set_kv_pool(kv_cap)

        self._arena = TensorArena(capacity_bytes=arena_cap)
        self._weights = WeightManager(max_resident_bytes=weights_cap)
        self._kv_cache = KVCacheManager(global_pool_bytes=kv_cap)
        self._switcher = VariantSwitcher(
            registry=registry,
            weight_manager=self._weights,
            warmup_layers=self._config.prefetch_layers,
        )
        self._batch_sizes: dict[str, int] = {}
        self._deferred_models: set[str] = set()

    @property
    def global_budget_bytes(self) -> int:
        return self._budgeter.global_budget_bytes

    @property
    def os_headroom_bytes(self) -> int:
        return self._budgeter.os_headroom_bytes

    @property
    def budgeter(self) -> MemoryBudgeter:
        return self._budgeter

    @property
    def arena(self) -> TensorArena:
        return self._arena

    @property
    def weights(self) -> WeightManager:
        return self._weights

    @property
    def kv_cache(self) -> KVCacheManager:
        return self._kv_cache

    @property
    def switcher(self) -> VariantSwitcher:
        return self._switcher

    def register_model(
        self,
        model_id: str,
        initial_variant_id: str | None = None,
        batch_size: int = 1,
    ) -> None:
        variant = (
            self._registry.get(initial_variant_id)
            if initial_variant_id is not None
            else self._registry.largest_variant(model_id)
        )
        self._batch_sizes[model_id] = max(1, batch_size)
        self._switcher.register_model(model_id, variant.variant_id)
        desired_budget = min(
            variant.total_weight_bytes + variant.peak_activation_bytes,
            self._budgeter.remaining_bytes(),
        )
        self._budgeter.allocate_model(model_id, desired_budget)
        if variant.is_llm and variant.kv_bytes_per_token > 0:
            kv_share = min(self._kv_cache.global_pool_bytes, 256 * variant.kv_bytes_per_token)
            self._kv_cache.register(model_id, kv_share, variant.kv_bytes_per_token)

    def total_accounted_bytes(self) -> int:
        return (
            self._weights.total_resident_bytes()
            + self._arena.used_bytes
            + self._kv_cache.total_used_bytes()
        )

    def allocations(self) -> Mapping[str, ModelAllocation]:
        out: dict[str, ModelAllocation] = {}
        for mid in self._batch_sizes:
            var = self._switcher.active_variant(mid)
            pend = self._switcher.pending_variant(mid)
            out[mid] = ModelAllocation(
                model_id=mid,
                active_variant_id=var.variant_id,
                budget_bytes=self._budgeter.get_model_budget(mid),
                weights_resident_bytes=self._weights.model_resident_bytes(mid),
                arena_reserved_bytes=var.peak_activation_bytes,
                kv_cache_bytes=self._kv_cache.get_used_bytes(mid),
                batch_size=self._batch_sizes[mid],
                in_flight_requests=self._switcher.in_flight_count(mid),
                pending_variant_id=pend.variant_id if pend is not None else None,
            )
        return out

    def apply_action(self, action: PolicyAction) -> ActionResult:
        atype = action.action_type
        mid = action.target_model_id

        if atype == ActionType.NOOP:
            return ActionResult(applied=True, message="No-op")

        if atype == ActionType.COMPACT_ARENA:
            tail = self._arena.compact()
            return ActionResult(applied=True, message=f"Compacted arena; free tail={tail}B")

        if mid is None:
            return ActionResult(applied=False, message=f"Missing target_model_id for {atype}")

        if atype == ActionType.SWITCH_VARIANT:
            target_vid = str(action.params.get("variant_id", ""))
            before = self._weights.model_resident_bytes(mid)
            status = self._switcher.request_swap(mid, target_vid)
            after = self._weights.model_resident_bytes(mid)
            return ActionResult(
                applied=status.swapped_immediately or status.queued,
                bytes_freed=max(0, before - after),
                bytes_allocated=max(0, after - before),
                message=status.message,
            )

        if atype == ActionType.RESIZE_BUDGET:
            new_b = int(action.params.get("budget_bytes", 0))
            ok = self._budgeter.allocate_model(mid, new_b)
            return ActionResult(applied=ok, message=f"Budget for {mid} -> {new_b}B (ok={ok})")

        if atype == ActionType.EVICT_LAYERS:
            target_b = int(action.params.get("target_bytes", 0))
            freed = self._weights.evict_cold(target_b, model_id=mid)
            return ActionResult(applied=freed > 0, bytes_freed=freed, message=f"Evicted {freed}B")

        if atype == ActionType.PREFETCH_LAYERS:
            start = int(action.params.get("start_layer", 0))
            count = int(action.params.get("count", self._config.prefetch_layers))
            loaded = self._weights.prefetch(mid, start, count)
            return ActionResult(
                applied=loaded > 0, bytes_allocated=loaded, message=f"Prefetched {loaded}B"
            )

        if atype == ActionType.SET_BATCH_SIZE:
            bs = max(1, int(action.params.get("batch_size", 1)))
            self._batch_sizes[mid] = bs
            return ActionResult(applied=True, message=f"Batch size for {mid} -> {bs}")

        if atype == ActionType.RESIZE_KV_CACHE:
            new_kv = int(action.params.get("max_bytes", 0))
            freed = self._kv_cache.resize(mid, new_kv)
            return ActionResult(
                applied=True, bytes_freed=freed, message=f"KV resized; freed {freed}B"
            )

        if atype in (ActionType.DEFER_REQUEST, ActionType.REJECT_REQUEST):
            self._deferred_models.add(mid)
            return ActionResult(applied=True, message=f"{atype} for {mid}")

        return ActionResult(applied=False, message=f"Unsupported action: {atype}")

    def emergency_shed(self, target_free_bytes: int) -> ActionResult:
        """Drop all models to smallest variant, flush KV caches, and evict cold weights."""
        freed = 0
        for mid in list(self._batch_sizes):
            self._batch_sizes[mid] = 1
            freed += self._kv_cache.flush(mid)
            smallest = self._registry.smallest_variant(mid)
            before = self._weights.model_resident_bytes(mid)
            self._switcher.request_swap(mid, smallest.variant_id)
            after = self._weights.model_resident_bytes(mid)
            freed += max(0, before - after)
        if freed < target_free_bytes:
            freed += self._weights.evict_cold(target_free_bytes - freed)
        self._arena.compact()
        return ActionResult(
            applied=True,
            bytes_freed=freed,
            message=f"Emergency shed freed {freed}B",
        )
