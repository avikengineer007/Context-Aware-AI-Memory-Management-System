"""Policy types forward-referenced by Allocator (completed in Stage 4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from edgemem.context.types import ContextState


class ActionType(StrEnum):
    NOOP = "noop"
    RESIZE_BUDGET = "resize_budget"
    SWITCH_VARIANT = "switch_variant"
    EVICT_LAYERS = "evict_layers"
    PREFETCH_LAYERS = "prefetch_layers"
    SET_BATCH_SIZE = "set_batch_size"
    RESIZE_KV_CACHE = "resize_kv_cache"
    DEFER_REQUEST = "defer_request"
    REJECT_REQUEST = "reject_request"
    COMPACT_ARENA = "compact_arena"


@dataclass(frozen=True, slots=True)
class PolicyAction:
    """Single adaptation action targeting a model or runtime buffer."""

    action_type: ActionType
    target_model_id: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Explainable record of policy output paired with the triggering ContextState."""

    timestamp_s: float
    policy_name: str
    actions: tuple[PolicyAction, ...]
    context_snapshot: ContextState
    reason: str


@runtime_checkable
class Policy(Protocol):
    """Decides memory/model adaptation actions from context, workloads, and SLA."""

    @property
    def name(self) -> str: ...

    def decide(
        self,
        context: ContextState,
        workloads: Sequence[Any],
        allocations: Mapping[str, Any],
        sla: Any,
    ) -> PolicyDecision: ...
