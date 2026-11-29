"""ONNX Runtime helpers: picks the fastest available execution provider automatically."""

from __future__ import annotations

import os

import onnxruntime as ort

_PREFERRED = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider",
              "CPUExecutionProvider"]


def available_providers() -> list[str]:
    return ort.get_available_providers()


def pick_providers(device: str = "auto") -> list[str]:
    avail = available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "gpu":
        gpu = [p for p in _PREFERRED[:-1] if p in avail]
        if not gpu:
            raise RuntimeError(
                "No GPU provider found. Install onnxruntime-gpu (NVIDIA) or onnxruntime-directml "
                f"(any Windows GPU). Available: {avail}")
        return gpu + ["CPUExecutionProvider"]
    return [p for p in _PREFERRED if p in avail] or avail


def create_session(path: str, providers: list[str] | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    opts.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=opts, providers=providers or pick_providers())
