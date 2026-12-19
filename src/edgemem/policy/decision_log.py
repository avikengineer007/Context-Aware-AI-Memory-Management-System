"""Decision logging and human-readable explanation formatting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from edgemem.logging import get_logger
from edgemem.policy.types import PolicyDecision

_log = get_logger(__name__)


class DecisionLogger:
    """Stores PolicyDecisions with context snapshots and formats explanations."""

    def __init__(self, jsonl_path: str | Path | None = None, max_entries: int = 500) -> None:
        self._entries: list[PolicyDecision] = []
        self._max_entries = max_entries
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, decision: PolicyDecision) -> None:
        self._entries.append(decision)
        if len(self._entries) > self._max_entries:
            self._entries.pop(0)

        ctx = decision.context_snapshot
        _log.info(
            "policy_decision",
            policy=decision.policy_name,
            timestamp_s=round(decision.timestamp_s, 3),
            pressure=ctx.memory_pressure.value,
            trend=ctx.ram_trend.value,
            thermal=ctx.thermal_state.value,
            power=ctx.power_mode.value,
            actions=[
                {
                    "type": a.action_type.value,
                    "model": a.target_model_id,
                    "params": dict(a.params),
                    "reason": a.reason,
                }
                for a in decision.actions
            ],
            reason=decision.reason,
        )

        if self._jsonl_path is not None:
            payload: dict[str, Any] = {
                "timestamp_s": decision.timestamp_s,
                "policy_name": decision.policy_name,
                "reason": decision.reason,
                "context": {
                    "memory_pressure": ctx.memory_pressure.value,
                    "thermal_state": ctx.thermal_state.value,
                    "power_mode": ctx.power_mode.value,
                    "ram_trend": ctx.ram_trend.value,
                    "predicted_free_ram_bytes": ctx.predicted_free_ram_bytes,
                    "cpu_percent": ctx.cpu_percent,
                },
                "actions": [asdict(a) for a in decision.actions],
            }
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\n")

    def recent(self, limit: int = 20) -> list[PolicyDecision]:
        return self._entries[-limit:]

    @staticmethod
    def format_explain(decisions: list[PolicyDecision]) -> str:
        if not decisions:
            return "No policy decisions recorded."
        lines: list[str] = []
        for d in decisions:
            ctx = d.context_snapshot
            avail_mb = ctx.raw_sample.ram_available_bytes / (1024 * 1024)
            pred_mb = ctx.predicted_free_ram_bytes / (1024 * 1024)
            lines.append(
                f"[t={d.timestamp_s:6.2f}s] policy={d.policy_name} "
                f"pressure={ctx.memory_pressure.value} trend={ctx.ram_trend.value} "
                f"avail={avail_mb:.1f}MB pred={pred_mb:.1f}MB "
                f"thermal={ctx.thermal_state.value} power={ctx.power_mode.value}"
            )
            lines.append(f"  reason: {d.reason}")
            for a in d.actions:
                lines.append(
                    f"  -> {a.action_type.value} model={a.target_model_id} "
                    f"params={dict(a.params)} ({a.reason})"
                )
        return "\n".join(lines)
