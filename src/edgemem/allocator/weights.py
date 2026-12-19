"""WeightManager: mmap-backed lazy weight loading and LRU + cost-aware layer eviction."""

from __future__ import annotations

import mmap
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class _LayerEntry:
    model_id: str
    layer_idx: int
    offset: int
    size_bytes: int
    resident: bool = False
    last_used_tick: int = 0
    reload_cost: float = 1.0
    data: bytes | None = None


@dataclass
class _ModelWeights:
    model_id: str
    variant_id: str
    layer_sizes: tuple[int, ...]
    weights_path: Path | None = None
    mmap_obj: mmap.mmap | None = None
    file_obj: object | None = None
    layers: list[_LayerEntry] = field(default_factory=list)


class WeightManager:
    """Manages layer-wise weight residency within a strict byte ceiling."""

    def __init__(self, max_resident_bytes: int) -> None:
        if max_resident_bytes < 0:
            raise ValueError("max_resident_bytes must be non-negative")
        self._max_resident_bytes = int(max_resident_bytes)
        self._models: dict[str, _ModelWeights] = {}
        self._tick = 0
        self._eviction_count = 0
        self._fault_count = 0

    @property
    def max_resident_bytes(self) -> int:
        return self._max_resident_bytes

    @property
    def eviction_count(self) -> int:
        return self._eviction_count

    @property
    def fault_count(self) -> int:
        return self._fault_count

    def set_max_resident_bytes(self, limit: int) -> int:
        self._max_resident_bytes = max(0, int(limit))
        freed = 0
        if self.total_resident_bytes() > self._max_resident_bytes:
            excess = self.total_resident_bytes() - self._max_resident_bytes
            freed = self.evict_cold(excess)
        return freed

    def register_model(
        self,
        model_id: str,
        variant_id: str,
        layer_sizes_bytes: tuple[int, ...],
        weights_path: str | Path | None = None,
    ) -> None:
        self.unregister_model(model_id)
        mm: mmap.mmap | None = None
        fobj: object | None = None
        wpath: Path | None = None
        if weights_path is not None:
            p = Path(weights_path)
            if p.exists() and p.stat().st_size > 0:
                wpath = p
                fh = p.open("rb")
                fobj = fh
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

        entries: list[_LayerEntry] = []
        offset = 0
        for idx, sz in enumerate(layer_sizes_bytes):
            entries.append(
                _LayerEntry(
                    model_id=model_id,
                    layer_idx=idx,
                    offset=offset,
                    size_bytes=int(sz),
                    resident=False,
                    reload_cost=float(max(1, sz)),
                )
            )
            offset += int(sz)

        self._models[model_id] = _ModelWeights(
            model_id=model_id,
            variant_id=variant_id,
            layer_sizes=layer_sizes_bytes,
            weights_path=wpath,
            mmap_obj=mm,
            file_obj=fobj,
            layers=entries,
        )

    def unregister_model(self, model_id: str) -> int:
        mw = self._models.pop(model_id, None)
        if mw is None:
            return 0
        freed = sum(layer.size_bytes for layer in mw.layers if layer.resident)
        for layer in mw.layers:
            layer.resident = False
            layer.data = None
        if mw.mmap_obj is not None:
            mw.mmap_obj.close()
        if mw.file_obj is not None:
            mw.file_obj.close()  # type: ignore[attr-defined]
        return freed

    def model_resident_bytes(self, model_id: str) -> int:
        mw = self._models.get(model_id)
        if mw is None:
            return 0
        return sum(layer.size_bytes for layer in mw.layers if layer.resident)

    def total_resident_bytes(self) -> int:
        return sum(
            layer.size_bytes
            for mw in self._models.values()
            for layer in mw.layers
            if layer.resident
        )

    def resident_layer_indices(self, model_id: str) -> list[int]:
        mw = self._models.get(model_id)
        if mw is None:
            return []
        return [layer.layer_idx for layer in mw.layers if layer.resident]

    def ensure_resident(self, model_id: str, layer_indices: list[int]) -> int:
        """Ensure specified layers are resident, evicting cold layers if needed."""
        mw = self._models.get(model_id)
        if mw is None:
            return 0
        loaded_bytes = 0
        for idx in layer_indices:
            if idx < 0 or idx >= len(mw.layers):
                continue
            self._tick += 1
            layer = mw.layers[idx]
            layer.last_used_tick = self._tick
            if layer.resident:
                continue
            needed = layer.size_bytes
            if self.total_resident_bytes() + needed > self._max_resident_bytes:
                deficit = self.total_resident_bytes() + needed - self._max_resident_bytes
                self.evict_cold(deficit, exclude=(model_id, idx))
            if self.total_resident_bytes() + needed <= self._max_resident_bytes:
                if mw.mmap_obj is not None and layer.offset + layer.size_bytes <= len(mw.mmap_obj):
                    layer.data = mw.mmap_obj[layer.offset : layer.offset + layer.size_bytes]
                layer.resident = True
                self._fault_count += 1
                loaded_bytes += needed
        return loaded_bytes

    def prefetch(self, model_id: str, start_layer: int, count: int) -> int:
        """Prefetch up to `count` layers if budget allows without evicting hot layers."""
        mw = self._models.get(model_id)
        if mw is None or count <= 0:
            return 0
        loaded = 0
        for idx in range(start_layer, min(len(mw.layers), start_layer + count)):
            layer = mw.layers[idx]
            if layer.resident:
                continue
            if self.total_resident_bytes() + layer.size_bytes <= self._max_resident_bytes:
                self._tick += 1
                layer.last_used_tick = self._tick
                if mw.mmap_obj is not None and layer.offset + layer.size_bytes <= len(mw.mmap_obj):
                    layer.data = mw.mmap_obj[layer.offset : layer.offset + layer.size_bytes]
                layer.resident = True
                loaded += layer.size_bytes
        return loaded

    def evict_cold(
        self,
        target_bytes: int,
        exclude: tuple[str, int] | None = None,
        model_id: str | None = None,
    ) -> int:
        """Evict coldest layers (oldest last_used_tick, lowest reload cost) until target freed."""
        if target_bytes <= 0:
            return 0
        candidates: list[_LayerEntry] = []
        for mid, mw in self._models.items():
            if model_id is not None and mid != model_id:
                continue
            for layer in mw.layers:
                if layer.resident and (mid, layer.layer_idx) != exclude:
                    candidates.append(layer)

        # Sort by oldest tick first, then smaller reload cost
        candidates.sort(key=lambda layer: (layer.last_used_tick, layer.reload_cost))
        freed = 0
        for layer in candidates:
            if freed >= target_bytes:
                break
            layer.resident = False
            layer.data = None
            freed += layer.size_bytes
            self._eviction_count += 1
        return freed
