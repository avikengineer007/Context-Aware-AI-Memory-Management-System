"""Linux cgroups v2 / resource-limit enforcement with Windows graceful fallback."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from edgemem.logging import get_logger

_log = get_logger(__name__)


def apply_memory_limit(limit_bytes: int, cgroup_name: str = "edgemem") -> bool:
    """Enforce hard memory limit via cgroups v2 on Linux, or RLIMIT_AS fallback."""
    if sys.platform.startswith("win"):
        _log.info(
            "cgroup_skipped_windows",
            limit_bytes=limit_bytes,
            reason="cgroups v2 only supported on Linux; using in-process budgeter",
        )
        return False

    cg_dir = Path(f"/sys/fs/cgroup/{cgroup_name}")
    try:
        cg_dir.mkdir(parents=True, exist_ok=True)
        (cg_dir / "memory.max").write_text(str(limit_bytes), encoding="utf-8")
        (cg_dir / "cgroup.procs").write_text(str(os.getpid()), encoding="utf-8")
        _log.info("cgroup_v2_enforced", cgroup=str(cg_dir), limit_bytes=limit_bytes)
        return True
    except OSError as exc:
        _log.warning("cgroup_v2_unavailable", detail=str(exc))

    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        _log.info("rlimit_as_enforced", limit_bytes=limit_bytes)
        return True
    except Exception as exc:
        _log.warning("rlimit_unavailable", detail=str(exc))
        return False
