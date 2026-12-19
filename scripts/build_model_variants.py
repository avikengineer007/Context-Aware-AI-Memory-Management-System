"""Build quantized and pruned ONNX variants of a compact edge model and measure them."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from edgemem.modelzoo.registry import ModelRegistry, ModelVariant
from edgemem.modelzoo.runner import OnnxCpuRunner


class CompactEdgeNet(nn.Module):
    """Small multi-layer MLP/CNN-like classifier for edge benchmarking."""

    def __init__(self, in_dim: int = 128, hidden_dim: int = 512, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(a_flat, b_flat) / denom)


def _benchmark_onnx(
    path: Path, sample_input: np.ndarray, runs: int = 30
) -> tuple[float, np.ndarray]:
    runner = OnnxCpuRunner(path, intra_op_threads=2)
    in_name = runner.input_names[0]
    # Warmup
    out = runner.run({in_name: sample_input})
    t0 = time.perf_counter()
    for _ in range(runs):
        out = runner.run({in_name: sample_input})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    first_out = next(iter(out.values()))
    runner.close()
    return elapsed_ms, first_out


def build_variants(out_dir: Path) -> ModelRegistry:
    """Export FP32, pruned-FP32, and INT8-quantized ONNX models and profile them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    sample_input = rng.standard_normal((4, 128), dtype=np.float32)

    model = CompactEdgeNet().eval()
    fp32_path = out_dir / "compact_fp32.onnx"
    torch.onnx.export(
        model,
        (torch.from_numpy(sample_input),),
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )

    int8_path = out_dir / "compact_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Magnitude-pruned (50% sparsity) + INT8 quantized variant
    pruned_model = CompactEdgeNet().eval()
    pruned_model.load_state_dict(model.state_dict())
    with torch.no_grad():
        for p in pruned_model.parameters():
            if p.ndim >= 2:
                thresh = torch.quantile(p.abs().flatten(), 0.5)
                p.mul_(p.abs() >= thresh)

    pruned_fp32_path = out_dir / "compact_pruned_fp32.onnx"
    torch.onnx.export(
        pruned_model,
        (torch.from_numpy(sample_input),),
        str(pruned_fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )
    pruned_int8_path = out_dir / "compact_pruned_int8.onnx"
    quantize_dynamic(
        model_input=str(pruned_fp32_path),
        model_output=str(pruned_int8_path),
        weight_type=QuantType.QInt8,
    )

    fp32_lat, fp32_out = _benchmark_onnx(fp32_path, sample_input)
    int8_lat, int8_out = _benchmark_onnx(int8_path, sample_input)
    pruned_lat, pruned_out = _benchmark_onnx(pruned_int8_path, sample_input)

    reg = ModelRegistry()
    specs = [
        ("compact-fp32", "fp32", False, fp32_path, fp32_lat, 1.0),
        (
            "compact-int8",
            "int8",
            False,
            int8_path,
            int8_lat,
            _cosine_similarity(fp32_out, int8_out),
        ),
        (
            "compact-pruned-int8",
            "int8",
            True,
            pruned_int8_path,
            pruned_lat,
            _cosine_similarity(fp32_out, pruned_out),
        ),
    ]
    for vid, prec, pruned, path, lat, acc in specs:
        size = path.stat().st_size
        layer_sz = size // 4
        reg.register(
            ModelVariant(
                variant_id=vid,
                model_id="compact-mlp",
                task="classification",
                precision=prec,
                pruned=pruned,
                total_weight_bytes=size,
                layer_sizes_bytes=(layer_sz, layer_sz, layer_sz, size - 3 * layer_sz),
                peak_activation_bytes=4 * 512 * 4 * 4,
                avg_latency_ms=round(lat, 3),
                accuracy_proxy=round(acc, 4),
                onnx_path=str(path),
            )
        )

    reg.save_json(out_dir / "variants.json")
    return reg


if __name__ == "__main__":
    registry = build_variants(Path("artifacts/modelzoo"))
    for v in registry.variants_for("compact-mlp"):
        print(
            f"{v.variant_id}: size={v.total_weight_bytes}B, "
            f"lat={v.avg_latency_ms:.3f}ms, acc_proxy={v.accuracy_proxy:.4f}"
        )
