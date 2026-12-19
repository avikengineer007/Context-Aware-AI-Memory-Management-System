"""Rich terminal dashboard rendering live EdgeMem context, allocations, and decisions."""

from __future__ import annotations

import time
from collections.abc import Mapping

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from edgemem.allocator.types import ModelAllocation
from edgemem.context.types import ContextState
from edgemem.policy.types import PolicyDecision


def build_dashboard_renderable(
    context: ContextState,
    allocations: Mapping[str, ModelAllocation],
    recent_decisions: list[PolicyDecision],
) -> Layout:
    """Build a Rich Layout snapshot for terminal display."""
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=5),
        Layout(name="allocs", size=10),
        Layout(name="decisions"),
    )

    avail_mb = context.raw_sample.ram_available_bytes / (1024 * 1024)
    pred_mb = context.predicted_free_ram_bytes / (1024 * 1024)
    header_text = (
        f"[bold cyan]EdgeMem Live Monitor[/bold cyan]  |  "
        f"Pressure: [bold]{context.memory_pressure.value.upper()}[/bold]  |  "
        f"Trend: {context.ram_trend.value}  |  "
        f"Free RAM: {avail_mb:.1f} MiB "
        f"(Pred +{context.prediction_horizon_s:.0f}s: {pred_mb:.1f} MiB)\n"
        f"Thermal: {context.thermal_state.value}  |  "
        f"Power: {context.power_mode.value}  |  "
        f"CPU: {context.cpu_percent:.1f}%"
    )
    layout["header"].update(Panel(header_text, title="Device Context"))

    table = Table(title="Model Allocations", expand=True)
    table.add_column("Model")
    table.add_column("Active Variant")
    table.add_column("Budget (MiB)", justify="right")
    table.add_column("Weights (MiB)", justify="right")
    table.add_column("Arena (MiB)", justify="right")
    table.add_column("KV (MiB)", justify="right")
    table.add_column("Batch", justify="right")
    for mid, al in allocations.items():
        table.add_row(
            mid,
            al.active_variant_id,
            f"{al.budget_bytes / (1024 * 1024):.1f}",
            f"{al.weights_resident_bytes / (1024 * 1024):.1f}",
            f"{al.arena_reserved_bytes / (1024 * 1024):.1f}",
            f"{al.kv_cache_bytes / (1024 * 1024):.2f}",
            str(al.batch_size),
        )
    layout["allocs"].update(Panel(table))

    dec_lines: list[str] = []
    for d in recent_decisions[-5:]:
        acts = ", ".join(f"{a.action_type.value}({a.target_model_id or '-'})" for a in d.actions)
        dec_lines.append(f"[t={d.timestamp_s:5.1f}s] {d.policy_name}: {acts} — {d.reason}")
    layout["decisions"].update(
        Panel("\n".join(dec_lines) if dec_lines else "No decisions yet.", title="Recent Decisions")
    )
    return layout


def run_live_dashboard(ticks: int = 10, interval_s: float = 0.25) -> None:
    """Run a live terminal dashboard using simulated or live telemetry."""
    from edgemem.allocator.manager import EdgeMemAllocator
    from edgemem.config import AllocatorConfig, ContextConfig
    from edgemem.context.analyzer import HysteresisContextAnalyzer
    from edgemem.modelzoo.registry import default_edge_zoo
    from edgemem.policy.decision_log import DecisionLogger
    from edgemem.policy.rule_based import RuleBasedPolicy
    from edgemem.telemetry.psutil_source import PsutilTelemetry

    zoo = default_edge_zoo()
    alloc = EdgeMemAllocator(zoo, AllocatorConfig(global_budget_bytes=512 * 1024 * 1024))
    alloc.register_model("vision", "vision-fp32")
    alloc.register_model("tinyllm", "tinyllm-fp16")
    telemetry = PsutilTelemetry()
    analyzer = HysteresisContextAnalyzer(ContextConfig())
    policy = RuleBasedPolicy(zoo)
    dlog = DecisionLogger()
    from edgemem.workload.types import SLAConfig

    sla = SLAConfig()
    console = Console()
    with Live(console=console, refresh_per_second=4) as live:
        for _ in range(ticks):
            sample = telemetry.sample()
            ctx = analyzer.update(sample)
            dec = policy.decide(ctx, [], alloc.allocations(), sla)
            dlog.record(dec)
            for a in dec.actions:
                alloc.apply_action(a)
            live.update(build_dashboard_renderable(ctx, alloc.allocations(), dlog.recent(5)))
            time.sleep(interval_s)
