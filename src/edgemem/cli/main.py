"""EdgeMem CLI: run, simulate, bench, dashboard, explain."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from edgemem.bench.report import generate_plots, write_markdown_report
from edgemem.bench.runner import run_benchmark_suite, write_csv
from edgemem.cli.dashboard import run_live_dashboard
from edgemem.config import load_config
from edgemem.guard.cgroup import apply_memory_limit
from edgemem.logging import configure_logging
from edgemem.modelzoo.registry import default_edge_zoo
from edgemem.policy.decision_log import DecisionLogger
from edgemem.policy.learned import train_learned_policy
from edgemem.policy.rule_based import RuleBasedPolicy
from edgemem.policy.static import StaticPolicy
from edgemem.policy.types import Policy
from edgemem.sim.engine import Simulator
from edgemem.sim.profiles import get_device_profile
from edgemem.sim.scenarios import ScenarioName

app = typer.Typer(name="edgemem", help="Context-Aware AI Memory Management System")


@app.command()
def simulate(
    profile: str = typer.Option("512MB-IoT", help="Device profile name"),
    scenario: str = typer.Option("leaking_neighbour", help="Scenario trace name"),
    policy: str = typer.Option("rule_based", help="Policy: static | rule_based | learned"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
    duration: float = typer.Option(90.0, help="Simulation duration in seconds"),
) -> None:
    """Run a deterministic simulation and print summary metrics."""
    configure_logging(level="WARNING", json_lines=False)
    zoo = default_edge_zoo()
    pol: Policy
    if policy == "static":
        pol = StaticPolicy()
    elif policy == "learned":
        pol = train_learned_policy(zoo, episodes_per_scenario=4, seed=7)
    else:
        pol = RuleBasedPolicy(zoo)

    res = Simulator(zoo).run(
        profile=get_device_profile(profile),
        scenario=ScenarioName(scenario),
        policy=pol,
        seed=seed,
        duration_s=duration,
    )
    typer.echo(
        f"policy={res.policy_name} scenario={res.scenario_name} profile={res.device_profile} "
        f"OOMs={res.oom_events} p99={res.p99_latency_ms:.1f}ms "
        f"peak_rss={res.peak_rss_bytes / (1024 * 1024):.1f}MiB "
        f"switches={res.variant_switches} acc_loss={res.accuracy_loss:.4f}"
    )


@app.command()
def bench(
    profile: str = typer.Option("512MB-IoT", help="Device profile name"),
    out_dir: Annotated[Path, typer.Option(help="Output directory")] = Path("artifacts/bench"),
    eval_seed: int = typer.Option(101, help="Held-out evaluation seed"),
    duration: float = typer.Option(90.0, help="Duration per scenario (s)"),
) -> None:
    """Run full benchmark suite across all policies and scenarios, generating CSV/plots/report."""
    configure_logging(level="WARNING", json_lines=False)
    rows, results = run_benchmark_suite(
        profile_name=profile, eval_seed=eval_seed, duration_s=duration
    )
    csv_path = write_csv(rows, out_dir / "results.csv")
    plots = generate_plots(rows, results, out_dir / "plots")
    report_path = write_markdown_report(rows, plots, out_dir / "report.md")
    typer.echo(f"Wrote CSV: {csv_path}")
    typer.echo(f"Wrote Report: {report_path}")


@app.command()
def explain(
    profile: str = typer.Option("512MB-IoT", help="Device profile name"),
    scenario: str = typer.Option("leaking_neighbour", help="Scenario name"),
    limit: int = typer.Option(10, help="Number of recent decisions to display"),
) -> None:
    """Print WHY the policy took each recent adaptive action."""
    configure_logging(level="WARNING", json_lines=False)
    zoo = default_edge_zoo()
    res = Simulator(zoo).run(
        profile=get_device_profile(profile),
        scenario=ScenarioName(scenario),
        policy=RuleBasedPolicy(zoo),
        seed=42,
        duration_s=45.0,
    )
    typer.echo(DecisionLogger.format_explain(res.decisions[-limit:]))


@app.command()
def dashboard(
    ticks: int = typer.Option(12, help="Number of live refresh ticks"),
    interval: float = typer.Option(0.25, help="Refresh interval (s)"),
) -> None:
    """Launch the live Rich terminal dashboard."""
    configure_logging(level="WARNING", json_lines=False)
    run_live_dashboard(ticks=ticks, interval_s=interval)


@app.command()
def run(
    config: Annotated[Path | None, typer.Option(help="Path to YAML config")] = None,
    enforce_cgroup: bool = typer.Option(False, help="Enforce cgroups v2 limit on Linux"),
    ticks: int = typer.Option(5, help="Control loop iterations"),
) -> None:
    """Run EdgeMem live control loop on the host device."""
    cfg = load_config(config)
    configure_logging(level=cfg.logging.level, json_lines=cfg.logging.json_lines)
    if enforce_cgroup:
        apply_memory_limit(cfg.allocator.global_budget_bytes)
    run_live_dashboard(ticks=ticks, interval_s=cfg.telemetry.interval_s)


if __name__ == "__main__":
    app()
