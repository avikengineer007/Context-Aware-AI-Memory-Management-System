from __future__ import annotations

from pathlib import Path

from edgemem.modelzoo import default_edge_zoo
from edgemem.policy import LearnedPolicy, Policy, RuleBasedPolicy, train_learned_policy
from edgemem.sim import ScenarioName, Simulator, get_device_profile


def test_learned_policy_train_save_load_and_held_out_eval(tmp_path: Path) -> None:
    zoo = default_edge_zoo()
    learned = train_learned_policy(zoo, episodes_per_scenario=3, seed=7)
    assert isinstance(learned, Policy)

    ckpt = tmp_path / "learned_policy.json"
    learned.save(ckpt)
    reloaded = LearnedPolicy(zoo)
    reloaded.load(ckpt)

    sim = Simulator(registry=zoo)
    profile = get_device_profile("512MB-IoT")

    # Held-out scenario & held-out seed (never seen during training)
    for held_out_scenario in (
        ScenarioName.THERMAL_THROTTLING,
        ScenarioName.LOW_BATTERY,
        ScenarioName.MULTI_MODEL_CONTENTION,
    ):
        res_learned = sim.run(profile, held_out_scenario, reloaded, seed=999, duration_s=60.0)
        res_rule = sim.run(
            profile, held_out_scenario, RuleBasedPolicy(zoo), seed=999, duration_s=60.0
        )
        assert res_learned.oom_events == 0
        assert res_rule.oom_events == 0
