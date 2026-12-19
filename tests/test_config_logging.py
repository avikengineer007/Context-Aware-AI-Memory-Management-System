from __future__ import annotations

import json
from pathlib import Path

from edgemem.config import EdgeMemConfig, load_config
from edgemem.logging import configure_logging, get_logger


def test_load_default_config() -> None:
    cfg = load_config(None)
    assert isinstance(cfg, EdgeMemConfig)
    assert cfg.allocator.os_headroom_fraction == 0.15
    assert cfg.context.pressure_enter_high > cfg.context.pressure_exit_high


def test_load_yaml_config(tmp_path: Path) -> None:
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        "allocator:\n  global_budget_bytes: 536870912\npolicy:\n  kind: static\n",
        encoding="utf-8",
    )
    cfg = load_config(yaml_file)
    assert cfg.allocator.global_budget_bytes == 536_870_912
    assert cfg.policy.kind == "static"


def test_json_lines_logging(capsys: object) -> None:
    configure_logging(level="INFO", json_lines=True)
    log = get_logger("test")
    log.info("stage1_event", value=42)
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    line = captured.out.strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "stage1_event"
    assert payload["value"] == 42
    assert payload["level"] == "info"
