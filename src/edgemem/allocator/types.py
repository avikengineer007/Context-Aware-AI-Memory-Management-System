"""Allocator types and Protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from edgemem.policy.types import PolicyAction


@dataclass(frozen=True, slots=True)
class ModelAllocation:
    """Accounted memory limits and active variant state for one model."""

    model_id: str
    active_variant_id: str
    budget_bytes: int
    weights_resident_bytes: int
    arena_reserved_bytes: int
    kv_cache_bytes: int
    batch_size: int
    in_flight_requests: int = 0
    pending_variant_id: str | None = None


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Outcome of applying a PolicyAction to the allocator."""

    applied: bool
    bytes_freed: int = 0
    bytes_allocated: int = 0
    message: str = ""


@runtime_checkable
class Allocator(Protocol):
    """Core memory manager coordinating budgeter, arena, weights, KV-cache, and switcher."""

    @property
    def global_budget_bytes(self) -> int: ...

    @property
    def os_headroom_bytes(self) -> int: ...

    def total_accounted_bytes(self) -> int: ...

    def allocations(self) -> Mapping[str, ModelAllocation]: ...

    def apply_action(self, action: PolicyAction) -> ActionResult: ...

    def emergency_shed(self, target_free_bytes: int) -> ActionResult: ...
