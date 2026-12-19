"""TensorArena: pre-allocated numpy buffer pool with reuse, alignment, and compaction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ArenaBlock:
    block_id: int
    offset: int
    size_bytes: int
    tag: str
    in_use: bool


class TensorArena:
    """Fixed-capacity numpy byte arena for activation tensors."""

    def __init__(self, capacity_bytes: int, alignment: int = 64) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError("alignment must be a positive power of two")
        self._capacity = int(capacity_bytes)
        self._alignment = alignment
        self._buffer: np.ndarray = np.zeros(self._capacity, dtype=np.uint8)
        self._blocks: list[ArenaBlock] = [
            ArenaBlock(block_id=0, offset=0, size_bytes=self._capacity, tag="free", in_use=False)
        ]
        self._next_id = 1
        self._active_ids: dict[int, ArenaBlock] = {}

    def _align_up(self, size_bytes: int) -> int:
        mask = self._alignment - 1
        return (size_bytes + mask) & ~mask

    @property
    def capacity_bytes(self) -> int:
        return self._capacity

    @property
    def used_bytes(self) -> int:
        return sum(b.size_bytes for b in self._blocks if b.in_use)

    @property
    def free_bytes(self) -> int:
        return self._capacity - self.used_bytes

    @property
    def fragmentation_ratio(self) -> float:
        """External fragmentation in [0, 1): 0 means single contiguous free block."""
        free_sizes = [b.size_bytes for b in self._blocks if not b.in_use]
        total_free = sum(free_sizes)
        if total_free == 0:
            return 0.0
        largest = max(free_sizes)
        return 1.0 - (largest / total_free)

    def active_blocks(self) -> list[ArenaBlock]:
        return [b for b in self._blocks if b.in_use]

    def alloc(self, size_bytes: int, tag: str = "activation") -> int | None:
        """Allocate aligned bytes from the arena; returns block_id or None if OOM."""
        if size_bytes <= 0:
            raise ValueError("size_bytes must be positive")
        aligned = self._align_up(size_bytes)
        for idx, blk in enumerate(self._blocks):
            if not blk.in_use and blk.size_bytes >= aligned:
                bid = self._next_id
                self._next_id += 1
                used_blk = ArenaBlock(
                    block_id=bid,
                    offset=blk.offset,
                    size_bytes=aligned,
                    tag=tag,
                    in_use=True,
                )
                rem = blk.size_bytes - aligned
                if rem > 0:
                    free_blk = ArenaBlock(
                        block_id=0,
                        offset=blk.offset + aligned,
                        size_bytes=rem,
                        tag="free",
                        in_use=False,
                    )
                    self._blocks[idx : idx + 1] = [used_blk, free_blk]
                else:
                    self._blocks[idx] = used_blk
                self._active_ids[bid] = used_blk
                return bid
        return None

    def view(self, block_id: int) -> memoryview:
        blk = self._active_ids.get(block_id)
        if blk is None or not blk.in_use:
            raise KeyError(f"Invalid or freed block_id: {block_id}")
        return memoryview(self._buffer[blk.offset : blk.offset + blk.size_bytes])

    def free(self, block_id: int) -> bool:
        blk = self._active_ids.pop(block_id, None)
        if blk is None:
            return False
        blk.in_use = False
        blk.tag = "free"
        blk.block_id = 0
        self._coalesce()
        return True

    def _coalesce(self) -> None:
        merged: list[ArenaBlock] = []
        for blk in self._blocks:
            if not blk.in_use and merged and not merged[-1].in_use:
                merged[-1].size_bytes += blk.size_bytes
            else:
                merged.append(blk)
        self._blocks = merged

    def compact(self) -> int:
        """Defragment live blocks to the front, returning largest contiguous free size."""
        live = [b for b in self._blocks if b.in_use]
        cursor = 0
        new_blocks: list[ArenaBlock] = []
        for blk in live:
            if blk.offset != cursor:
                self._buffer[cursor : cursor + blk.size_bytes] = self._buffer[
                    blk.offset : blk.offset + blk.size_bytes
                ]
                blk.offset = cursor
            new_blocks.append(blk)
            cursor += blk.size_bytes
        free_tail = self._capacity - cursor
        if free_tail > 0:
            new_blocks.append(
                ArenaBlock(
                    block_id=0,
                    offset=cursor,
                    size_bytes=free_tail,
                    tag="free",
                    in_use=False,
                )
            )
        self._blocks = new_blocks
        return free_tail

    def reset(self) -> None:
        self._active_ids.clear()
        self._blocks = [
            ArenaBlock(block_id=0, offset=0, size_bytes=self._capacity, tag="free", in_use=False)
        ]
