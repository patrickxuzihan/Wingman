"""ONNX Runtime inference and latency on one CPU thread (GUIDE.md, section 5.7). No torch."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from wingman.protocol import LatencyParams


def make_session(path: Path, latency: LatencyParams) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = latency.intra_op_threads
    options.inter_op_num_threads = latency.inter_op_threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def time_calls(
    call: Callable[[], Any],
    latency: LatencyParams,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, float]:
    """Median and 90th percentile in milliseconds, after the warm-up calls."""
    for _ in range(latency.warmup_runs):
        call()
    durations = np.empty(latency.timed_runs)
    for i in range(latency.timed_runs):
        start = clock()
        call()
        durations[i] = clock() - start
    return {
        "median_ms": float(np.median(durations) * 1e3),
        "p90_ms": float(np.percentile(durations, 90) * 1e3),
        "timed_runs": latency.timed_runs,
    }


def measure_latency(
    path: Path, latency: LatencyParams, size_wh: tuple[int, int]
) -> dict[str, float]:
    """Latency of one model on a fixed random input of the protocol's size."""
    session = make_session(path, latency)
    model_input = session.get_inputs()[0]
    width, height = size_wh
    shape = (latency.batch_size, model_input.shape[1], height, width)
    if list(model_input.shape) != list(shape):
        raise ValueError(f"{path}: input {model_input.shape} does not fit the protocol")
    image = np.random.default_rng(0).random(shape, dtype=np.float32)
    return time_calls(lambda: session.run(None, {model_input.name: image}), latency)


def file_record(path: Path) -> dict[str, Any]:
    """Size and hash, which tie a latency result to the exact model that was evaluated."""
    data = Path(path).read_bytes()
    return {"onnx_bytes": len(data), "onnx_sha256": hashlib.sha256(data).hexdigest()}


def sigmoid(x: NDArray[np.floating]) -> NDArray[np.floating]:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
