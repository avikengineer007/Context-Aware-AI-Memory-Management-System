"""Generate matplotlib plots and markdown benchmark reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from edgemem.bench.runner import BenchmarkRow
from edgemem.sim.engine import SimulationResult


def generate_plots(
    rows: list[BenchmarkRow],
    results: dict[tuple[str, str], SimulationResult],
    plots_dir: str | Path,
) -> list[Path]:
    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = sorted({r.scenario for r in rows})
    policies = ["static", "rule_based", "learned"]
    colors = {"static": "#d62728", "rule_based": "#1f77b4", "learned": "#2ca02c"}
    lookup = {(r.policy, r.scenario): r for r in rows}

    x = np.arange(len(scenarios))
    width = 0.25

    # Plot 1: OOM Events and Peak RSS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, pol in enumerate(policies):
        ooms = [lookup[(pol, s)].oom_events for s in scenarios]
        rss = [lookup[(pol, s)].peak_rss_mb for s in scenarios]
        ax1.bar(x + (i - 1) * width, ooms, width, label=pol, color=colors[pol])
        ax2.bar(x + (i - 1) * width, rss, width, label=pol, color=colors[pol])

    ax1.set_title("OOM Events by Scenario")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("OOM Events")
    ax1.legend()

    ax2.set_title("Peak AI RSS (MiB) by Scenario")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Peak RSS (MiB)")
    ax2.legend()
    fig.tight_layout()
    p1 = out_dir / "oom_and_peak_rss.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # Plot 2: p99 Latency and Accuracy Loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, pol in enumerate(policies):
        p99 = [lookup[(pol, s)].p99_latency_ms for s in scenarios]
        acc_loss = [lookup[(pol, s)].accuracy_loss * 100.0 for s in scenarios]
        ax1.bar(x + (i - 1) * width, p99, width, label=pol, color=colors[pol])
        ax2.bar(x + (i - 1) * width, acc_loss, width, label=pol, color=colors[pol])

    ax1.set_title("p99 Latency (ms) by Scenario")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("p99 Latency (ms)")
    ax1.legend()

    ax2.set_title("Accuracy-Proxy Loss (%) by Scenario")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Accuracy Loss (%)")
    ax2.legend()
    fig.tight_layout()
    p2 = out_dir / "p99_latency_and_accuracy.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # Plot 3: Leaking Neighbour timeline
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for pol in policies:
        res = results.get((pol, "leaking_neighbour"))
        if res is not None and res.timeline:
            ts = [pt["t"] for pt in res.timeline]
            rss_mb = [pt["ai_rss_mb"] for pt in res.timeline]
            ax.plot(ts, rss_mb, label=f"{pol} (OOMs={res.oom_events})", color=colors[pol], lw=2)
    ax.set_title("Leaking-Neighbour Scenario: AI Memory Footprint Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AI RSS (MiB)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p3 = out_dir / "leaking_neighbour_timeline.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    return [p1, p2, p3]


def write_markdown_report(
    rows: list[BenchmarkRow],
    plot_paths: list[Path],
    report_path: str | Path,
) -> Path:
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = rows[0].device_profile if rows else "unknown"
    seed = rows[0].seed if rows else 0

    lines = [
        f"# EdgeMem Benchmark Report ({profile}, seed={seed})",
        "",
        "## Comparative Results",
        "",
        "| Scenario | Policy | OOMs | p50 (ms) | p95 (ms) | p99 (ms) | SLA Viol % | "
        "Peak RSS (MiB) | Switches | Thrash | Faults | Throughput (rps) | Acc Loss | Energy (J) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.scenario} | {r.policy} | {r.oom_events} | {r.p50_latency_ms:.1f} | "
            f"{r.p95_latency_ms:.1f} | {r.p99_latency_ms:.1f} | {r.sla_violation_pct:.1f}% | "
            f"{r.peak_rss_mb:.1f} | {r.variant_switches} | {r.thrash_rate:.3f} | "
            f"{r.page_faults} | {r.throughput_rps:.1f} | {r.accuracy_loss:.4f} | "
            f"{r.energy_joules:.1f} |"
        )
    lines.append("")
    lines.append("## Plots")
    lines.append("")
    for p in plot_paths:
        lines.append(f"- `{p.as_posix()}`")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
