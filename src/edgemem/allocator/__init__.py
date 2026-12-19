"""Core memory allocator: budgeter, tensor arena, weight manager, KV cache, and switcher."""

from edgemem.allocator.arena import ArenaBlock, TensorArena
from edgemem.allocator.budgeter import MemoryBudgeter
from edgemem.allocator.kv_cache import KVCacheManager
from edgemem.allocator.manager import EdgeMemAllocator
from edgemem.allocator.switcher import SwapStatus, VariantSwitcher
from edgemem.allocator.types import ActionResult, Allocator, ModelAllocation
from edgemem.allocator.weights import WeightManager

__all__ = [
    "ActionResult",
    "Allocator",
    "ArenaBlock",
    "EdgeMemAllocator",
    "KVCacheManager",
    "MemoryBudgeter",
    "ModelAllocation",
    "SwapStatus",
    "TensorArena",
    "VariantSwitcher",
    "WeightManager",
]
