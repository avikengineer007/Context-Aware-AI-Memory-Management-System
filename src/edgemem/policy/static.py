"""StaticPolicy: fixed-allocation baseline policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from edgemem.context.types import ContextState
from edgemem.policy.types import ActionType, PolicyAction, PolicyDecision
from edgemem.workload.types import SLAConfig, WorkloadProfile

if TYPE_CHECKING:
    from edgemem.allocator.types import ModelAllocation


class StaticPolicy:
    """Baseline policy that never adapts allocations or model variants."""

    @property
    def name(self) -> str:
        return "static"

    def decide(
        self,
        context: ContextState,
        workloads: Sequence[WorkloadProfile],
        allocations: Mapping[str, ModelAllocation],
        sla: SLAConfig,
    ) -> PolicyDecision:
        return PolicyDecision(
            timestamp_s=context.timestamp_s,
            policy_name=self.name,
            actions=(
                PolicyAction(
                    action_type=ActionType.NOOP,
                    reason="static baseline: fixed allocation",
                ),
            ),
            context_snapshot=context,
            reason="static baseline: no dynamic adaptation",
        )
