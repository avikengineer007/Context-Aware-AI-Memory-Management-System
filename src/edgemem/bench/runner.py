"""Benchmark runner comparing Static, RuleBased, and Learned policies across scenarios."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from edgemem.modelzoo.registry import default_edge_zoo
from edgemem.policy.learned import LearnedPolicy, train_learned_policy
from edgemem.policy.rule_based import RuleBasedPolicy
from edgemem.policy.static import StaticPolicy
from edgemem.policy.types import Policy
from edgemem.sim.engine import SimulationResult, Simulator
from edgemem.sim.profiles import get_device_profile
from edgemem.sim.scenarios import ScenarioName


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    policy: str
    scenario: str
    device_profile: str
    seed: int
    oom_events: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    sla_violation_pct: float
    peak_rss_mb: float
    avg_mem_util: float
    variant_switches: int
    thrash_rate: float
    page_faults: int
    throughput_rps: float
    accuracy_loss: float
    energy_joules: float


def _to_row(res: SimulationResult) -> BenchmarkRow:
    return BenchmarkRow(
        policy=res.policy_name,
        scenario=res.scenario_name,
        device_profile=res.device_profile,
        seed=res.seed,
        oom_events=res.oom_events,
        p50_latency_ms=round(res.p50_latency_ms, 2),
        p95_latency_ms=round(res.p95_latency_ms, 2),
        p99_latency_ms=round(res.p99_latency_ms, 2),
        sla_violation_pct=round(res.sla_violation_pct, 2),
        peak_rss_mb=round(res.peak_rss_bytes / (1024 * 1024), 2),
        avg_mem_util=round(res.avg_mem_util, 4),
        variant_switches=res.variant_switches,
        thrash_rate=round(res.thrash_rate, 4),
        page_faults=res.page_faults,
        throughput_rps=round(res.throughput_rps, 2),
        accuracy_loss=round(res.accuracy_loss, 4),
        energy_joules=round(res.energy_joules, 2),
    )


def run_benchmark_suite(
    profile_name: str = "512MB-IoT",
    eval_seed: int = 101,
    train_seed: int = 7,
    duration_s: float = 90.0,
) -> tuple[list[BenchmarkRow], dict[tuple[str, str], SimulationResult]]:
    """Run all scenarios under Static, RuleBased, and Learned policies."""
    zoo = default_edge_zoo()
    profile = get_device_profile(profile_name)
    sim = Simulator(registry=zoo)

    learned = train_learned_policy(zoo, episodes_per_scenario=6, seed=train_seed)
    rows: list[BenchmarkRow] = []
    results: dict[tuple[str, str], SimulationResult] = {}

    for sname in ScenarioName:
        policies: list[Policy] = [
            StaticPolicy(),
            RuleBasedPolicy(zoo, switch_cooldown_s=4.0),
            learned,
        ]
        for pol in policies:
            res = sim.run(
                profile=profile,
                scenario=sname,
                policy=pol,
                seed=eval_seed,
                duration_s=duration_s,
            )
            rows.append(_to_row(res))
            results[(pol.name, sname.value)] = res

    return rows, results


def write_csv(rows: list[BenchmarkRow], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    fieldnames = list(asdict(rows[0]).keys())
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))
    return out


__all__ = [
    "BenchmarkRow",
    "LearnedPolicy",
    "run_benchmark_suite",
    "write_csv",
]
