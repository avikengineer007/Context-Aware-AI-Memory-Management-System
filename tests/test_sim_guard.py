from __future__ import annotations

from edgemem.guard import OOMGuard
from edgemem.modelzoo import default_edge_zoo
from edgemem.policy import RuleBasedPolicy, StaticPolicy
from edgemem.sim import ScenarioName, Simulator, get_device_profile


def test_leaking_neighbour_static_oom_vs_rule_based_zero_oom() -> None:
    zoo = default_edge_zoo()
    profile = get_device_profile("512MB-IoT")
    sim = Simulator(registry=zoo)

    res_static = sim.run(
        profile=profile,
        scenario=ScenarioName.LEAKING_NEIGHBOUR,
        policy=StaticPolicy(),
        seed=42,
        duration_s=90.0,
    )
    res_rule = sim.run(
        profile=profile,
        scenario=ScenarioName.LEAKING_NEIGHBOUR,
        policy=RuleBasedPolicy(zoo, switch_cooldown_s=4.0),
        seed=42,
        duration_s=90.0,
    )

    assert res_static.oom_events > 0
    assert res_rule.oom_events == 0
    assert res_rule.peak_rss_bytes < res_static.peak_rss_bytes
    assert res_rule.p99_latency_ms <= res_static.p99_latency_ms


def test_bursty_scenario_deterministic_and_zero_oom() -> None:
    zoo = default_edge_zoo()
    profile = get_device_profile("512MB-IoT")
    sim = Simulator(registry=zoo)

    r1 = sim.run(
        profile=profile,
        scenario=ScenarioName.BURSTY,
        policy=RuleBasedPolicy(zoo),
        seed=123,
        duration_s=60.0,
    )
    r2 = sim.run(
        profile=profile,
        scenario=ScenarioName.BURSTY,
        policy=RuleBasedPolicy(zoo),
        seed=123,
        duration_s=60.0,
    )
    assert r1.oom_events == 0
    assert r1.p99_latency_ms == r2.p99_latency_ms
    assert r1.variant_switches == r2.variant_switches
    assert isinstance(OOMGuard().emergency_mode, bool)
