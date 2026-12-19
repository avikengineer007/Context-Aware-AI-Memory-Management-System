"""Model variant metadata and registry."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelVariant:
    """Metadata for a single precision/pruned variant of a logical model."""

    variant_id: str
    model_id: str
    task: str
    precision: str  # fp32 | fp16 | int8 | int4
    pruned: bool
    total_weight_bytes: int
    layer_sizes_bytes: tuple[int, ...]
    peak_activation_bytes: int
    avg_latency_ms: float
    accuracy_proxy: float
    onnx_path: str | None = None
    weights_path: str | None = None
    is_llm: bool = False
    kv_bytes_per_token: int = 0


class ModelRegistry:
    """In-memory and JSON-serializable registry of model variants."""

    def __init__(self) -> None:
        self._variants: dict[str, ModelVariant] = {}
        self._by_model: dict[str, list[str]] = {}

    def register(self, variant: ModelVariant) -> None:
        self._variants[variant.variant_id] = variant
        bucket = self._by_model.setdefault(variant.model_id, [])
        if variant.variant_id not in bucket:
            bucket.append(variant.variant_id)

    def get(self, variant_id: str) -> ModelVariant:
        if variant_id not in self._variants:
            raise KeyError(f"Unknown variant_id: {variant_id}")
        return self._variants[variant_id]

    def model_ids(self) -> list[str]:
        return list(self._by_model.keys())

    def variants_for(self, model_id: str) -> list[ModelVariant]:
        ids = self._by_model.get(model_id, [])
        return sorted(
            (self._variants[vid] for vid in ids),
            key=lambda v: v.total_weight_bytes,
        )

    def smallest_variant(self, model_id: str) -> ModelVariant:
        variants = self.variants_for(model_id)
        if not variants:
            raise KeyError(f"No variants registered for model_id: {model_id}")
        return variants[0]

    def largest_variant(self, model_id: str) -> ModelVariant:
        variants = self.variants_for(model_id)
        if not variants:
            raise KeyError(f"No variants registered for model_id: {model_id}")
        return variants[-1]

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, Any]] = []
        for v in self._variants.values():
            d = asdict(v)
            d["layer_sizes_bytes"] = list(v.layer_sizes_bytes)
            payload.append(d)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ModelRegistry:
        p = Path(path)
        data: list[dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
        reg = cls()
        for item in data:
            item["layer_sizes_bytes"] = tuple(int(x) for x in item["layer_sizes_bytes"])
            reg.register(ModelVariant(**item))
        return reg


def default_edge_zoo() -> ModelRegistry:
    """Create a realistic multi-model edge zoo (vision classifier + tiny LLM)."""
    reg = ModelRegistry()
    # Vision model (~64 MB fp32 down to ~12 MB int4_pruned)
    mb = 1024 * 1024
    vision_variants = [
        ModelVariant(
            variant_id="vision-fp32",
            model_id="vision",
            task="classification",
            precision="fp32",
            pruned=False,
            total_weight_bytes=64 * mb,
            layer_sizes_bytes=tuple([8 * mb] * 8),
            peak_activation_bytes=24 * mb,
            avg_latency_ms=42.0,
            accuracy_proxy=1.00,
        ),
        ModelVariant(
            variant_id="vision-fp16",
            model_id="vision",
            task="classification",
            precision="fp16",
            pruned=False,
            total_weight_bytes=32 * mb,
            layer_sizes_bytes=tuple([4 * mb] * 8),
            peak_activation_bytes=16 * mb,
            avg_latency_ms=30.0,
            accuracy_proxy=0.995,
        ),
        ModelVariant(
            variant_id="vision-int8",
            model_id="vision",
            task="classification",
            precision="int8",
            pruned=False,
            total_weight_bytes=16 * mb,
            layer_sizes_bytes=tuple([2 * mb] * 8),
            peak_activation_bytes=12 * mb,
            avg_latency_ms=20.0,
            accuracy_proxy=0.975,
        ),
        ModelVariant(
            variant_id="vision-int4-pruned",
            model_id="vision",
            task="classification",
            precision="int4",
            pruned=True,
            total_weight_bytes=8 * mb,
            layer_sizes_bytes=tuple([1 * mb] * 8),
            peak_activation_bytes=8 * mb,
            avg_latency_ms=14.0,
            accuracy_proxy=0.920,
        ),
    ]
    for v in vision_variants:
        reg.register(v)

    # Small edge LLM (~160 MB fp16 down to ~40 MB int4)
    llm_variants = [
        ModelVariant(
            variant_id="tinyllm-fp16",
            model_id="tinyllm",
            task="llm",
            precision="fp16",
            pruned=False,
            total_weight_bytes=160 * mb,
            layer_sizes_bytes=tuple([16 * mb] * 10),
            peak_activation_bytes=32 * mb,
            avg_latency_ms=85.0,
            accuracy_proxy=0.990,
            is_llm=True,
            kv_bytes_per_token=65536,
        ),
        ModelVariant(
            variant_id="tinyllm-int8",
            model_id="tinyllm",
            task="llm",
            precision="int8",
            pruned=False,
            total_weight_bytes=80 * mb,
            layer_sizes_bytes=tuple([8 * mb] * 10),
            peak_activation_bytes=20 * mb,
            avg_latency_ms=55.0,
            accuracy_proxy=0.965,
            is_llm=True,
            kv_bytes_per_token=32768,
        ),
        ModelVariant(
            variant_id="tinyllm-int4",
            model_id="tinyllm",
            task="llm",
            precision="int4",
            pruned=True,
            total_weight_bytes=40 * mb,
            layer_sizes_bytes=tuple([4 * mb] * 10),
            peak_activation_bytes=14 * mb,
            avg_latency_ms=36.0,
            accuracy_proxy=0.910,
            is_llm=True,
            kv_bytes_per_token=16384,
        ),
    ]
    for v in llm_variants:
        reg.register(v)

    return reg
