"""OOM protection watchdog, emergency shed mode, and automatic recovery."""

from edgemem.guard.watchdog import GuardStatus, OOMGuard

__all__ = ["GuardStatus", "OOMGuard"]
