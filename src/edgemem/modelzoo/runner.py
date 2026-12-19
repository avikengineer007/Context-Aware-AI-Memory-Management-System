"""Inference runners for ONNX Runtime (CPU) and optional llama.cpp."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import onnxruntime as ort


@runtime_checkable
class InferenceRunner(Protocol):
    """Unified inference backend interface."""

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]: ...

    def close(self) -> None: ...


class OnnxCpuRunner:
    """ONNX Runtime inference runner pinned to CPUExecutionProvider."""

    def __init__(self, model_path: str | Path, intra_op_threads: int = 2) -> None:
        self._path = Path(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, intra_op_threads)
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
        self._session = ort.InferenceSession(
            str(self._path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._output_names = [o.name for o in self._session.get_outputs()]

    @property
    def input_names(self) -> list[str]:
        return [i.name for i in self._session.get_inputs()]

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        outputs = self._session.run(self._output_names, dict(inputs))
        return dict(zip(self._output_names, outputs, strict=True))

    def close(self) -> None:
        # Release reference to InferenceSession
        self._session = None


class LlamaCppAdapter:
    """Optional adapter for GGUF small LLMs via llama-cpp-python."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 512,
        n_threads: int = 2,
    ) -> None:
        try:
            import llama_cpp
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed; install it to use LlamaCppAdapter."
            ) from exc

        self._n_ctx = n_ctx
        self._llm: Any = llama_cpp.Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=False,
        )

    def generate(self, prompt: str, max_tokens: int = 32) -> str:
        out = self._llm(prompt, max_tokens=max_tokens, echo=False)
        return str(out["choices"][0]["text"])

    def close(self) -> None:
        self._llm = None
