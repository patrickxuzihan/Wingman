"""Find out why the int8 models are slower than the float models.

Example (Colab, after scripts/evaluate_q1.py):

    python scripts/profile_q1.py --pack-dir /content/wingman_data/imrc \
        --checkpoint-root /content/drive/MyDrive/wingman/checkpoints/q1 \
        --results-root /content/drive/MyDrive/wingman/results

Records which integer instructions the CPU has, which operators ONNX Runtime really runs
after its graph optimisation, how the time is spread over them, and how fast the same
network is with other quantization options. The variants are timed only, never evaluated.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from wingman.inference import file_record, measure_latency
from wingman.pack import PackedSplit
from wingman.protocol import REPO_ROOT, LatencyParams, load_protocol
from wingman.q1_config import DEFAULT_CONFIG_PATH, ONNX_FILES, load_config, model_name, run_name
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record

CPU_FLAGS = ("avx2", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni", "amx_int8")
PROFILED_RUNS = 50
VARIANT_WIDTH = 16
CALIBRATION_FRAMES = 32  # enough for a speed test


def cpu_features(cpuinfo: str) -> dict[str, bool] | None:
    """Presence of the instructions that matter for int8, from ``/proc/cpuinfo``."""
    for line in cpuinfo.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            return {name: name in flags for name in CPU_FLAGS}
    return None


def time_by_operator(events: Iterable[Mapping[str, Any]], runs: int) -> list[dict[str, Any]]:
    """Milliseconds per inference and operator type, from an ONNX Runtime profile."""
    total: dict[str, float] = defaultdict(float)
    calls: Counter[str] = Counter()
    for event in events:
        if event.get("cat") == "Node" and str(event.get("name", "")).endswith("_kernel_time"):
            operator = event["args"]["op_name"]
            total[operator] += event["dur"]
            calls[operator] += 1
    return [
        {"operator": name, "ms_per_run": t / 1e3 / runs, "nodes": round(calls[name] / runs)}
        for name, t in sorted(total.items(), key=lambda item: -item[1])
    ]


def profile_model(path: Path, latency: LatencyParams, size_wh: tuple[int, int]) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    width, height = size_wh
    image = np.random.default_rng(0).random((1, 1, height, width), dtype=np.float32)
    with tempfile.TemporaryDirectory() as folder:
        options = ort.SessionOptions()
        options.intra_op_num_threads = latency.intra_op_threads
        options.inter_op_num_threads = latency.inter_op_threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = str(Path(folder) / "optimized.onnx")
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(folder) / "profile")
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        for _ in range(PROFILED_RUNS):
            session.run(None, {name: image})
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
        graph = onnx.load(options.optimized_model_filepath).graph
    return {
        "operators_after_optimisation": dict(Counter(n.op_type for n in graph.node).most_common()),
        "time_by_operator": time_by_operator(events, PROFILED_RUNS),
    }


def quantization_variants() -> dict[str, dict[str, Any]]:
    """Single changes to the options that the reported int8 models use."""
    from onnxruntime.quantization import QuantFormat, QuantType

    return {
        "as_reported": {},
        "weights_per_tensor": {"per_channel": False},
        "full_weight_range": {"reduce_range": False},
        "signed_activations": {"activation_type": QuantType.QInt8, "reduce_range": False},
        "operator_format": {"quant_format": QuantFormat.QOperator},
        "convolutions_only": {"op_types_to_quantize": ["Conv"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from wingman.models.export import quantize

    protocol, config = load_protocol(), load_config(args.config)
    started = utc_now()
    cpuinfo = Path("/proc/cpuinfo")
    report: dict[str, Any] = {
        "cpu_features": cpu_features(cpuinfo.read_text()) if cpuinfo.exists() else None,
        "models": [],
        "variants": [],
    }
    print("CPU:", report["cpu_features"])
    for width in config.widths:
        for variant in ("float", "int8"):
            path = args.checkpoint_root / run_name(width, args.seed) / ONNX_FILES[variant]
            row = {"name": model_name(width, variant), **file_record(path)}
            row |= measure_latency(path, protocol.latency, protocol.q1_size_wh)
            row |= profile_model(path, protocol.latency, protocol.q1_size_wh)
            report["models"].append(row)
            slowest = ", ".join(
                f"{t['operator']} {t['ms_per_run']:.2f}" for t in row["time_by_operator"][:4]
            )
            print(f"{row['name']}: {row['median_ms']:.2f} ms; {slowest}", flush=True)

    width = VARIANT_WIDTH if VARIANT_WIDTH in config.widths else config.widths[0]
    float_path = args.checkpoint_root / run_name(width, args.seed) / ONNX_FILES["float"]
    pack = PackedSplit(args.pack_dir, config.quantization.calibration_split)
    settings = replace(config.quantization, calibration_frames=CALIBRATION_FRAMES)
    with tempfile.TemporaryDirectory() as folder:
        for name, overrides in quantization_variants().items():
            path = Path(folder) / f"{name}.onnx"
            row: dict[str, Any] = {"variant": name, "width": width}
            try:
                quantize(float_path, path, pack, settings, overrides)
                row |= measure_latency(path, protocol.latency, protocol.q1_size_wh)
                print(f"w{width} {name}: {row['median_ms']:.2f} ms", flush=True)
            except Exception as exc:  # one unsupported option must not hide the others
                row["error"] = f"{type(exc).__name__}: {exc}"[:500]
                print(f"w{width} {name}: {row['error']}", flush=True)
            report["variants"].append(row)

    run_id = make_run_id(date.today(), "imrc", "q1_profile", args.seed)
    meta = build_meta(
        run_id,
        protocol=protocol,
        seed=args.seed,
        started_at=started,
        finished_at=utc_now(),
        repo_dir=REPO_ROOT,
    )
    out_dir = args.results_root / run_id
    settings_used = {
        "script": "scripts/profile_q1.py",
        "seed": args.seed,
        "widths": [*config.widths],
        "profiled_runs": PROFILED_RUNS,
        "variant_calibration_frames": CALIBRATION_FRAMES,
    }
    write_run_record(out_dir, config=settings_used, meta=meta)
    (out_dir / "profile.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
