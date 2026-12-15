"""The Q1 scripts: with stand-ins anywhere, and for real where PyTorch is installed (Colab)."""

import importlib.util
import json

import numpy as np
import pytest
import yaml

from q1_fixtures import make_pack
from wingman import q1
from wingman.protocol import REPO_ROOT
from wingman.q1_config import ONNX_FILES, load_config, run_name


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_packs(directory) -> None:
    flights = {
        "synthetic_train": "blender_train", "train": "a/01", "val": "a/02",
        "test": "a/03", "test_downwash": "d/01", "synthetic_test": "blender_test",
    }  # fmt: skip
    for seed, (name, flight) in enumerate(flights.items()):
        make_pack(directory, name, {flight: seed}, frames=6)


def test_evaluation_and_latency_with_stand_ins(tmp_path, monkeypatch) -> None:
    """Everything around the models: run records, files, hashes and skipping finished work."""
    packs, results, checkpoints = (tmp_path / d for d in ("packs", "results", "checkpoints"))
    make_packs(packs)
    evaluate, latency, train = (_script(f"{n}_q1") for n in ("evaluate", "latency", "train"))
    widths = load_config().widths
    exports = []

    def fake_export(run_dir, width, config, pack_dir, protocol):
        exports.append(width)
        train.record_session(run_dir / "sessions.json", width, 0)
        (run_dir / "history.json").write_text("[]")
        for variant, name in ONNX_FILES.items():
            (run_dir / name).write_bytes(f"{width} {variant}".encode())
        return {"n_parameters": 100 * width, "calibration_frame_ids": ["a/01/x"]}

    class NoisyModel:
        def __init__(self, path, settings) -> None:
            self._rng = np.random.default_rng(0)

        def __call__(self, images):
            return self._rng.random((len(images), q1.CHANNELS, 40, 40)) * 0.9

    monkeypatch.setattr(evaluate, "export_variants", fake_export)
    monkeypatch.setattr(evaluate, "OnnxQ1Model", NoisyModel)
    monkeypatch.setattr(
        latency, "measure_latency", lambda *a: {"median_ms": 1.0, "p90_ms": 2.0, "timed_runs": 5}
    )
    common = ["--checkpoint-root", str(checkpoints), "--results-root", str(results)]
    assert evaluate.main([*common, "--pack-dir", str(packs)]) == 0
    assert latency.main(common) == 0
    assert exports == list(widths)
    runs = sorted(p.name.split("_", 1)[1] for p in results.iterdir())
    assert len(runs) == 3 * len(widths) + 1
    assert "imrc_tinynet_w16_int8_s0" in runs

    (run,) = results.glob("*_imrc_tinynet_w16_int8_s0")
    assert {p.name for p in run.iterdir()} == {
        "config.yaml", "meta.json", "metrics.json", "training.json",
        "predictions_test.csv", "predictions_test_downwash.csv", "predictions_synthetic_test.csv",
    }  # fmt: skip
    settings = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert settings["calibration_frame_ids"] == ["a/01/x"]
    model = json.loads((run / "metrics.json").read_text())["model"]
    timed = json.loads(next(results.glob("*_q1_latency_s0/latency.json")).read_text())["models"]
    assert {r["name"]: r["onnx_sha256"] for r in timed}[model["name"]] == model["onnx_sha256"]
    assert len({r["onnx_sha256"] for r in timed}) == 2 * len(widths)

    report = _script("report_q1")
    out = tmp_path / "figures"
    assert report.main(["--results-root", str(results), "--out-dir", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {
        "q1_tables.md", "q1_accuracy_test.png", "q1_accuracy_test_downwash.png",
        "q1_error_by_distance.png", "q1_confusion.png",
    }  # fmt: skip
    tables = (out / "q1_tables.md").read_text(encoding="utf-8")
    assert "| tinynet_w16_int8 | 1,600 |" in tables
    assert run.name in tables
    assert "no latency" not in tables

    assert evaluate.main([*common, "--pack-dir", str(packs)]) == 0
    assert exports == list(widths)  # nothing was exported or evaluated again
    (run / "metrics.json").unlink()  # as if the session ended in the middle of this variant
    assert evaluate.main([*common, "--pack-dir", str(packs)]) == 0
    assert exports == [*widths, 16]
    assert run_name(16, 0) in {p.name for p in checkpoints.iterdir()}


def test_the_whole_q1_pipeline(tmp_path) -> None:
    """Train, export, quantize, evaluate and time a micro model through the real scripts."""
    for package in ("torch", "onnxruntime", "onnxscript"):
        pytest.importorskip(package)
    packs = tmp_path / "packs"
    make_packs(packs)
    raw = load_config().to_dict()
    raw |= {"widths": [4], "batch_size": 3, "num_workers": 0, "warmup_steps": 1}
    raw["stages"] = [
        {"name": "synthetic", "split": "synthetic_train", "epochs": 2, "lr": 0.005},
        {"name": "real", "split": "train", "epochs": 8, "lr": 0.005},
    ]
    raw["quantization"]["calibration_frames"] = 4
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    results, checkpoints = tmp_path / "results", tmp_path / "checkpoints"
    common = ["--config", str(config), "--checkpoint-root", str(checkpoints)]

    assert _script("train_q1").main([*common, "--pack-dir", str(packs), "--allow-cpu"]) == 0
    evaluate = [*common, "--pack-dir", str(packs), "--results-root", str(results)]
    assert _script("evaluate_q1").main(evaluate) == 0
    assert _script("latency_q1").main([*common, "--results-root", str(results)]) == 0

    runs = {p.name.split("_", 1)[1]: p for p in results.iterdir()}
    assert set(runs) == {
        "imrc_tinynet_w4_float_s0", "imrc_tinynet_w4_int8_s0", "imrc_tinynet_w4_synthonly_s0",
        "imrc_q1_latency_s0",
    }  # fmt: skip
    metrics = {
        k: json.loads((p / "metrics.json").read_text()) for k, p in runs.items() if "w4" in k
    }
    for m in metrics.values():
        assert set(m["splits"]) == {"val", "test", "test_downwash", "synthetic_test"}
        assert m["splits"]["test"]["frames"] == 6
    latency = json.loads((runs["imrc_q1_latency_s0"] / "latency.json").read_text())["models"]
    timed = {row["name"]: row["onnx_sha256"] for row in latency}
    for variant in ("float", "int8"):
        model = metrics[f"imrc_tinynet_w4_{variant}_s0"]["model"]
        assert timed[model["name"]] == model["onnx_sha256"]

    # Running everything again must find the finished work and leave it alone.
    before = {p: p.stat().st_mtime_ns for p in results.rglob("metrics.json")}
    assert _script("train_q1").main([*common, "--pack-dir", str(packs), "--allow-cpu"]) == 0
    assert _script("evaluate_q1").main(evaluate) == 0
    assert {p: p.stat().st_mtime_ns for p in results.rglob("metrics.json")} == before


def test_the_report_flags_results_that_look_wrong(tmp_path) -> None:
    report = _script("report_q1")

    def fake(variant: str, near: float, far: float) -> dict:
        bins = [
            {"bin": "near", "count": 50, "mean": near},
            {"bin": "far", "count": 50, "mean": far},
        ]
        overall = {
            "protocol_digest": "x",
            "errors": {"position_m": {"mean": (near + far) / 2}},
            "errors_by_distance": {"position_m": bins},
        }
        return {
            "model": {"name": f"w8_{variant}", "width": 8, "variant": variant},
            "latency": {"median_ms": 1.0},
            "splits": {name: {"overall": overall} for name in report.REAL_SPLITS},
        }

    assert report.sanity_problems([fake("float", 0.05, 0.1), fake("int8", 0.05, 0.11)]) == []
    better = report.sanity_problems([fake("float", 0.05, 0.1), fake("int8", 0.03, 0.06)])
    assert len(better) == 2 and all("int8 is clearly better" in p for p in better)
    upside_down = report.sanity_problems([fake("float", 0.1, 0.05)])
    assert len(upside_down) == 2 and all("far drones" in p for p in upside_down)
    assert report.main(["--results-root", str(tmp_path), "--out-dir", str(tmp_path / "out")]) == 1
