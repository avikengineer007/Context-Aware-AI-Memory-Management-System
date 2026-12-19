from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgemem.modelzoo import ModelRegistry, OnnxCpuRunner, default_edge_zoo
from edgemem.workload import PriorityClass, WorkloadProfiler


def test_workload_profiler_rolling_stats() -> None:
    prof = WorkloadProfiler(window_size=10)
    for i in range(5):
        prof.record(
            model_id="vision",
            latency_ms=10.0 + i * 2.0,
            peak_activation_bytes=1024 * (i + 1),
            timestamp_s=float(i) * 0.5,
            input_size_bucket="224x224",
            priority=PriorityClass.REALTIME,
            weight_bytes_per_layer=(4096, 4096),
        )
    p = prof.get_profile("vision", "224x224")
    assert p is not None
    assert p.sample_count == 5
    assert p.peak_activation_bytes == 5 * 1024
    assert p.avg_latency_ms == pytest.approx(14.0)
    assert p.p99_latency_ms >= p.p95_latency_ms >= p.avg_latency_ms
    assert p.request_rate_rps == pytest.approx(2.0)


def test_model_registry_roundtrip(tmp_path: Path) -> None:
    reg = default_edge_zoo()
    out = tmp_path / "zoo.json"
    reg.save_json(out)
    loaded = ModelRegistry.load_json(out)
    assert loaded.model_ids() == reg.model_ids()
    assert loaded.smallest_variant("vision").precision == "int4"
    assert loaded.largest_variant("vision").precision == "fp32"


def test_build_and_run_real_onnx_variants(tmp_path: Path) -> None:
    from scripts.build_model_variants import build_variants

    reg = build_variants(tmp_path)
    variants = reg.variants_for("compact-mlp")
    assert len(variants) == 3
    fp32 = reg.get("compact-fp32")
    int8 = reg.get("compact-int8")
    assert int8.total_weight_bytes < fp32.total_weight_bytes
    assert int8.accuracy_proxy > 0.90
    assert int8.onnx_path is not None

    runner = OnnxCpuRunner(int8.onnx_path)
    x = np.ones((2, 128), dtype=np.float32)
    out = runner.run({runner.input_names[0]: x})
    assert "logits" in out
    assert out["logits"].shape == (2, 10)
    runner.close()
