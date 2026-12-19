from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from edgemem.allocator import (
    Allocator,
    EdgeMemAllocator,
    KVCacheManager,
    MemoryBudgeter,
    TensorArena,
    WeightManager,
)
from edgemem.config import AllocatorConfig
from edgemem.modelzoo import default_edge_zoo
from edgemem.policy.types import ActionType, PolicyAction


def test_memory_budgeter_enforces_headroom_and_ceiling() -> None:
    b = MemoryBudgeter(global_budget_bytes=1000, os_headroom_fraction=0.15)
    assert b.os_headroom_bytes == 150
    assert b.usable_budget_bytes == 850
    assert b.allocate_model("m1", 500) is True
    assert b.allocate_model("m2", 400) is False  # 500 + 400 > 850
    assert b.allocate_model("m2", 350) is True
    assert b.total_allocated_bytes() == 850
    assert b.remaining_bytes() == 0
    b.release_model("m1")
    assert b.remaining_bytes() == 500


@settings(max_examples=40)
@given(
    ops=st.lists(
        st.tuples(st.sampled_from(["alloc", "free", "compact"]), st.integers(64, 1024)),
        min_size=5,
        max_size=60,
    )
)
def test_tensor_arena_property_no_overlap_no_leak(ops: list[tuple[str, int]]) -> None:
    arena = TensorArena(capacity_bytes=8192, alignment=64)
    live_ids: list[int] = []
    for op, val in ops:
        if op == "alloc":
            bid = arena.alloc(val, tag="t")
            if bid is not None:
                live_ids.append(bid)
        elif op == "free" and live_ids:
            idx = val % len(live_ids)
            bid = live_ids.pop(idx)
            assert arena.free(bid) is True
        elif op == "compact":
            arena.compact()

        # Invariant 1: used <= capacity
        assert 0 <= arena.used_bytes <= arena.capacity_bytes
        # Invariant 2: no overlapping active blocks
        active = sorted(arena.active_blocks(), key=lambda x: x.offset)
        for a, b in zip(active, active[1:], strict=False):
            assert a.offset + a.size_bytes <= b.offset

    # Free all -> zero leak
    for bid in live_ids:
        assert arena.free(bid) is True
    assert arena.used_bytes == 0
    assert arena.free_bytes == arena.capacity_bytes


def test_weight_manager_mmap_lru_eviction(tmp_path: Path) -> None:
    wfile = tmp_path / "weights.bin"
    wfile.write_bytes(b"A" * 4096 + b"B" * 4096 + b"C" * 4096)

    wm = WeightManager(max_resident_bytes=8192)
    wm.register_model("m1", "v1", (4096, 4096, 4096), weights_path=wfile)
    wm.ensure_resident("m1", [0, 1])
    assert wm.total_resident_bytes() == 8192
    assert wm.resident_layer_indices("m1") == [0, 1]

    # Loading layer 2 must evict coldest (layer 0)
    wm.ensure_resident("m1", [2])
    assert wm.total_resident_bytes() == 8192
    assert wm.resident_layer_indices("m1") == [1, 2]
    assert wm.eviction_count == 1


def test_kv_cache_sliding_window_and_resize() -> None:
    kv = KVCacheManager(global_pool_bytes=1024)
    kv.register("llm", max_bytes=512, bytes_per_token=64)
    evicted = kv.append_tokens("llm", 10)  # max is 8 tokens
    assert evicted == 2
    assert kv.get_tokens("llm") == 8
    assert kv.get_used_bytes("llm") == 512

    freed = kv.resize("llm", 256)
    assert freed == 256
    assert kv.get_tokens("llm") == 4


def test_allocator_and_variant_switcher_no_drop_in_flight() -> None:
    zoo = default_edge_zoo()
    cfg = AllocatorConfig(
        global_budget_bytes=256 * 1024 * 1024,
        os_headroom_fraction=0.15,
        arena_fraction=0.20,
        kv_cache_fraction=0.15,
    )
    alloc = EdgeMemAllocator(zoo, cfg)
    assert isinstance(alloc, Allocator)
    alloc.register_model("vision", "vision-fp32")

    # Start an in-flight request on vision-fp32
    v = alloc.switcher.begin_request("vision")
    assert v.variant_id == "vision-fp32"

    # Request swap -> must queue, not drop
    res = alloc.apply_action(
        PolicyAction(
            action_type=ActionType.SWITCH_VARIANT,
            target_model_id="vision",
            params={"variant_id": "vision-int8"},
        )
    )
    assert res.applied is True
    assert alloc.switcher.active_variant("vision").variant_id == "vision-fp32"
    assert alloc.switcher.pending_variant("vision") is not None

    # Complete request -> drains and swaps atomically
    swapped = alloc.switcher.end_request("vision")
    assert swapped is True
    assert alloc.switcher.active_variant("vision").variant_id == "vision-int8"
    assert alloc.total_accounted_bytes() <= alloc.budgeter.usable_budget_bytes

    # Emergency shed
    shed_res = alloc.emergency_shed(10 * 1024 * 1024)
    assert shed_res.applied is True
    assert alloc.switcher.active_variant("vision").variant_id == "vision-int4-pruned"

    # Exercise remaining allocator actions & getters for thorough coverage
    assert alloc.global_budget_bytes == 256 * 1024 * 1024
    assert alloc.os_headroom_bytes == int(256 * 1024 * 1024 * 0.15)
    assert alloc.apply_action(PolicyAction(action_type=ActionType.NOOP)).applied is True
    assert alloc.apply_action(PolicyAction(action_type=ActionType.COMPACT_ARENA)).applied is True
    assert alloc.apply_action(
        PolicyAction(
            action_type=ActionType.SET_BATCH_SIZE,
            target_model_id="vision",
            params={"batch_size": 2},
        )
    ).applied is True
    assert alloc.apply_action(
        PolicyAction(
            action_type=ActionType.RESIZE_BUDGET,
            target_model_id="vision",
            params={"budget_bytes": 32 * 1024 * 1024},
        )
    ).applied is True
    assert alloc.apply_action(
        PolicyAction(
            action_type=ActionType.PREFETCH_LAYERS,
            target_model_id="vision",
            params={"start_layer": 2, "count": 2},
        )
    ).applied is True
    assert alloc.apply_action(
        PolicyAction(
            action_type=ActionType.EVICT_LAYERS,
            target_model_id="vision",
            params={"target_bytes": 1024 * 1024},
        )
    ).applied is True
    assert alloc.apply_action(
        PolicyAction(
            action_type=ActionType.DEFER_REQUEST,
            target_model_id="vision",
        )
    ).applied is True

    # Register LLM and test KV resize
    alloc.register_model("tinyllm", "tinyllm-int8")
    alloc.kv_cache.append_tokens("tinyllm", 100)
    kv_res = alloc.apply_action(
        PolicyAction(
            action_type=ActionType.RESIZE_KV_CACHE,
            target_model_id="tinyllm",
            params={"max_bytes": 512 * 1024},
        )
    )
    assert kv_res.applied is True
    assert alloc.kv_cache.set_pool_bytes(256 * 1024) >= 0
    assert alloc.kv_cache.flush("tinyllm") >= 0
    assert alloc.weights.set_max_resident_bytes(32 * 1024 * 1024) >= 0
    assert alloc.total_accounted_bytes() <= alloc.budgeter.usable_budget_bytes
