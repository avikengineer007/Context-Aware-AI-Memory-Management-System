"""Model zoo registry and inference runners (ONNX Runtime CPU + optional llama.cpp)."""

from edgemem.modelzoo.registry import ModelRegistry, ModelVariant, default_edge_zoo
from edgemem.modelzoo.runner import InferenceRunner, LlamaCppAdapter, OnnxCpuRunner

__all__ = [
    "InferenceRunner",
    "LlamaCppAdapter",
    "ModelRegistry",
    "ModelVariant",
    "OnnxCpuRunner",
    "default_edge_zoo",
]
