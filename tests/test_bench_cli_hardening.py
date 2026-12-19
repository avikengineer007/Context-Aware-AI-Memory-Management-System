from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from edgemem.bench import generate_plots, run_benchmark_suite, write_csv, write_markdown_report
from edgemem.cli.dashboard import build_dashboard_renderable
from edgemem.cli.main import app
from edgemem.context import ContextState, MemoryPressure, PowerMode, ThermalState, TrendDirection
from edgemem.guard.cgroup import apply_memory_limit
from edgemem.modelzoo import default_edge_zoo
from edgemem.policy import RuleBasedPolicy
from edgemem.sim import ScenarioName, Simulator, get_device_profile
from edgemem.telemetry import TelemetrySample


def test_benchmark_suite_csv_plots_and_report(tmp_path: Path) -> None:
    rows, results = run_benchmark_suite(
        profile_name="512MB-IoT",
        eval_seed=101,
        train_seed=7,
        duration_s=30.0,
    )
    assert len(rows) == 18  # 6 scenarios * 3 policies
    csv_p = write_csv(rows, tmp_path / "results.csv")
    plots = generate_plots(rows, results, tmp_path / "plots")
    rep_p = write_markdown_report(rows, plots, tmp_path / "report.md")
    assert csv_p.exists()
    assert rep_p.exists()
    assert len(plots) == 3
    for p in plots:
        assert p.exists() and p.stat().st_size > 0


def test_cli_simulate_and_explain() -> None:
    runner = CliRunner()
    r1 = runner.invoke(
        app,
        [
            "simulate",
            "--profile",
            "512MB-IoT",
            "--scenario",
            "leaking_neighbour",
            "--duration",
            "20",
        ],
    )
    assert r1.exit_code == 0
    assert "OOMs=0" in r1.stdout

    r2 = runner.invoke(app, ["explain", "--limit", "5"])
    assert r2.exit_code == 0
    assert "policy=rule_based" in r2.stdout


def test_dashboard_renderable_and_cgroup_fallback() -> None:
    sample = TelemetrySample(
        timestamp_s=1.0,
        ram_total_bytes=512 * 1024 * 1024,
        ram_used_bytes=256 * 1024 * 1024,
        ram_available_bytes=256 * 1024 * 1024,
        swap_total_bytes=0,
        swap_used_bytes=0,
        cpu_percent=30.0,
        process_rss_bytes=64 * 1024 * 1024,
    )
    ctx = ContextState(
        timestamp_s=1.0,
        memory_pressure=MemoryPressure.LOW,
        thermal_state=ThermalState.NORMAL,
        power_mode=PowerMode.AC,
        ram_trend=TrendDirection.STABLE,
        ram_slope_bytes_per_sec=0.0,
        ewma_free_ram_bytes=float(256 * 1024 * 1024),
        predicted_free_ram_bytes=256 * 1024 * 1024,
        prediction_horizon_s=5.0,
        cpu_percent=30.0,
        process_rss_bytes=64 * 1024 * 1024,
        raw_sample=sample,
    )
    layout = build_dashboard_renderable(ctx, {}, [])
    assert layout is not None
    # On Windows returns False gracefully; on Linux returns True or False cleanly
    res = apply_memory_limit(256 * 1024 * 1024)
    assert isinstance(res, bool)


def test_one_hour_soak_simulation() -> None:
    """1-hour (3600s) simulated soak test under multi-model contention."""
    zoo = default_edge_zoo()
    profile = get_device_profile("512MB-IoT")
    res = Simulator(zoo).run(
        profile=profile,
        scenario=ScenarioName.MULTI_MODEL_CONTENTION,
        policy=RuleBasedPolicy(zoo, switch_cooldown_s=4.0),
        seed=2026,
        duration_s=3600.0,
        dt_s=1.0,
    )
    assert res.oom_events == 0
    assert res.thrash_rate < 0.25
