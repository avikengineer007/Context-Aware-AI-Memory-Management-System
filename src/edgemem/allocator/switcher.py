"""VariantSwitcher: drain -> swap -> warm up without dropping in-flight requests."""

from __future__ import annotations

from dataclasses import dataclass

from edgemem.allocator.weights import WeightManager
from edgemem.modelzoo.registry import ModelRegistry, ModelVariant


@dataclass(frozen=True, slots=True)
class SwapStatus:
    swapped_immediately: bool
    queued: bool
    active_variant_id: str
    pending_variant_id: str | None
    message: str


class VariantSwitcher:
    """Coordinates zero-drop model variant hot-swapping."""

    def __init__(
        self,
        registry: ModelRegistry,
        weight_manager: WeightManager,
        warmup_layers: int = 2,
    ) -> None:
        self._registry = registry
        self._weights = weight_manager
        self._warmup_layers = max(1, warmup_layers)
        self._active: dict[str, ModelVariant] = {}
        self._pending: dict[str, ModelVariant] = {}
        self._in_flight: dict[str, int] = {}
        self._swap_count = 0

    @property
    def swap_count(self) -> int:
        return self._swap_count

    def register_model(self, model_id: str, initial_variant_id: str) -> None:
        variant = self._registry.get(initial_variant_id)
        self._active[model_id] = variant
        self._in_flight.setdefault(model_id, 0)
        self._weights.register_model(
            model_id=model_id,
            variant_id=variant.variant_id,
            layer_sizes_bytes=variant.layer_sizes_bytes,
            weights_path=variant.weights_path,
        )
        # Warm up first layers
        self._weights.ensure_resident(
            model_id, list(range(min(self._warmup_layers, len(variant.layer_sizes_bytes))))
        )

    def active_variant(self, model_id: str) -> ModelVariant:
        if model_id not in self._active:
            raise KeyError(f"Model not registered in switcher: {model_id}")
        return self._active[model_id]

    def pending_variant(self, model_id: str) -> ModelVariant | None:
        return self._pending.get(model_id)

    def in_flight_count(self, model_id: str) -> int:
        return self._in_flight.get(model_id, 0)

    def begin_request(self, model_id: str) -> ModelVariant:
        """Acquire active variant for an inference request (never drops in-flight)."""
        variant = self.active_variant(model_id)
        self._in_flight[model_id] = self._in_flight.get(model_id, 0) + 1
        return variant

    def end_request(self, model_id: str) -> bool:
        """Release in-flight request; executes queued swap once drained to 0."""
        cur = self._in_flight.get(model_id, 0)
        if cur > 0:
            self._in_flight[model_id] = cur - 1
        if self._in_flight.get(model_id, 0) == 0 and model_id in self._pending:
            target = self._pending.pop(model_id)
            self._execute_swap(model_id, target)
            return True
        return False

    def request_swap(self, model_id: str, target_variant_id: str) -> SwapStatus:
        """Drain if in-flight > 0, else atomically swap and warm up."""
        current = self.active_variant(model_id)
        target = self._registry.get(target_variant_id)
        if current.variant_id == target.variant_id:
            self._pending.pop(model_id, None)
            return SwapStatus(
                swapped_immediately=False,
                queued=False,
                active_variant_id=current.variant_id,
                pending_variant_id=None,
                message="Already on target variant",
            )

        if self._in_flight.get(model_id, 0) > 0:
            self._pending[model_id] = target
            return SwapStatus(
                swapped_immediately=False,
                queued=True,
                active_variant_id=current.variant_id,
                pending_variant_id=target.variant_id,
                message=(
                    f"Queued swap to {target.variant_id} "
                    f"(draining {self._in_flight[model_id]} requests)"
                ),
            )

        self._execute_swap(model_id, target)
        return SwapStatus(
            swapped_immediately=True,
            queued=False,
            active_variant_id=target.variant_id,
            pending_variant_id=None,
            message=f"Swapped to {target.variant_id}",
        )

    def _execute_swap(self, model_id: str, target: ModelVariant) -> None:
        self._active[model_id] = target
        self._weights.register_model(
            model_id=model_id,
            variant_id=target.variant_id,
            layer_sizes_bytes=target.layer_sizes_bytes,
            weights_path=target.weights_path,
        )
        self._weights.ensure_resident(
            model_id, list(range(min(self._warmup_layers, len(target.layer_sizes_bytes))))
        )
        self._swap_count += 1
