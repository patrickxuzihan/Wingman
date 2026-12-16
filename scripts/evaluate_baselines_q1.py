"""Evaluate the authors' published YOLO and LocaNet weights with the Q1 protocol.

Example (Colab, after scripts/prepare_imrc.py):

    python scripts/evaluate_baselines_q1.py --pack-dir /content/wingman_data/imrc \
        --archive-dir /content/drive/MyDrive/wingman/data/imrc \
        --checkpoint-root /content/drive/MyDrive/wingman/checkpoints/q1 \
        --results-root /content/drive/MyDrive/wingman/results \
        --preview-dir /content/wingman_data/previews

Same splits, matching and threshold choice as my own models. The authors trained on frames
of the random and teleoperated flights, which include flights of our test split, so only
test_downwash is a clean comparison. Every published weight file is tried; files with
another architecture are listed as skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from wingman.baselines import locanet_detections, locanet_input, yolo_detections, yolo_input
from wingman.inference import file_record
from wingman.pack import PackedSplit
from wingman.probe import load_yaml_lenient
from wingman.protocol import REPO_ROOT, Protocol, load_protocol
from wingman.q1 import Detection
from wingman.q1_eval import MIN_SCORE, choose_threshold, evaluate_split, write_predictions
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record

TEST_SPLITS = ("test", "test_downwash", "synthetic_test")
YOLO_FILE = re.compile(r"models/yolo/([^/]+)/weights/best\.pt")
LOCANET_FILE = re.compile(r"models/locanet/([^/]+)\.h5")
Detector = Callable[[PackedSplit], list[list[Detection]]]


def published_weights(names: Sequence[str]) -> list[tuple[str, str, str]]:
    """(method, weight name, path in the archive) of every published weight file."""
    found = []
    for path in sorted(names):
        for method, pattern in (("yolo", YOLO_FILE), ("locanet", LOCANET_FILE)):
            match = pattern.fullmatch(path)
            if match:
                found.append((method, match.group(1), path))
    return found


def model_id(method: str, weight_name: str) -> str:
    """``random-flight-refine`` -> ``yolo_random_flight_refine``, as run ids need it."""
    return f"{method}_" + re.sub(r"[^a-z0-9]+", "_", weight_name.lower()).strip("_")


def training_notes(archive: zipfile.ZipFile, weight_path: str) -> dict[str, Any]:
    """What the authors' YOLO options say about the training, without their folder names."""
    options = weight_path.replace("weights/best.pt", "opt.yaml")
    if options == weight_path or options not in archive.namelist():
        return {}
    values = load_yaml_lenient(archive.read(options).decode("utf-8"))[0]
    notes = {k: values.get(k) for k in ("epochs", "batch_size", "imgsz")}
    start = Path(str(values.get("weights") or ""))
    # .../<run name>/weights/best.pt -> <run name>; anything else keeps its file name.
    notes["started_from"] = start.parts[-3] if start.parent.name == "weights" else start.name
    return notes


def build_detector(method: str, weights: Path, onnx_path: Path, size_wh: tuple[int, int]):
    """(detector, number of parameters); also writes the ONNX file for the latency test."""
    import torch

    from wingman.models.baselines import load_locanet, load_tiny_yolo
    from wingman.models.export import export_onnx
    from wingman.models.tinynet import count_parameters

    model = load_tiny_yolo(weights) if method == "yolo" else load_locanet(weights)
    outputs = ["stride16", "stride32"] if method == "yolo" else ["grid"]
    export_onnx(model, 3 if method == "yolo" else 1, outputs, onnx_path, size_wh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    def run(images: np.ndarray) -> list[np.ndarray]:
        prepare = yolo_input if method == "yolo" else locanet_input
        with torch.no_grad():
            result = model(torch.from_numpy(prepare(images)).to(device))
        return [r.cpu().numpy() for r in (result if method == "yolo" else [result])]

    anchors = model.model[20].anchors.cpu().numpy() if method == "yolo" else None

    def detector(pack: PackedSplit, batch: int = 32) -> list[list[Detection]]:
        found = []
        for start in range(0, len(pack), batch):
            maps = run(np.asarray(pack.images[start : start + batch]))
            for i in range(len(maps[0])):
                frame = pack.frame(start + i)
                if method == "yolo":
                    found.append(yolo_detections([m[i] for m in maps], anchors, frame, MIN_SCORE))
                else:
                    found.append(locanet_detections(maps[0][i], frame, MIN_SCORE))
        return found

    return detector, count_parameters(model)


def evaluate(
    detector: Detector, pack_dir: Path, protocol: Protocol, out_dir: Path
) -> tuple[dict[str, Any], list[list[Detection]]]:
    """Threshold on val, metrics on every split. Also returns the kept val detections."""
    val = PackedSplit(pack_dir, "val")
    found = detector(val)
    threshold = choose_threshold(val, found, protocol)

    def strong(frames: list[list[Detection]]) -> list[list[Detection]]:
        return [[d for d in frame if d.score >= threshold] for frame in frames]

    splits = {"val": evaluate_split(val, found, threshold, protocol)}
    shown = strong(found)
    for name in TEST_SPLITS:
        pack = PackedSplit(pack_dir, name)
        found = detector(pack)
        splits[name] = evaluate_split(pack, found, threshold, protocol)
        write_predictions(out_dir / f"predictions_{name}.csv", pack, strong(found))
    return {"threshold": threshold, "splits": splits}, shown


def save_preview(
    pack: PackedSplit, found: Sequence[Sequence[Detection]], title: str, path: Path, n: int = 12
) -> None:
    """Labels (orange box) and detections (blue circle) on frames with a drone."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_drones = [i for i in range(len(pack)) if pack.frame(i).annotation.drones]
    picks = [with_drones[int(k)] for k in np.linspace(0, len(with_drones) - 1, n)]
    fig, axes = plt.subplots(2, n // 2, figsize=(2.6 * (n // 2), 5.6))
    for ax, i in zip(axes.flat, picks, strict=True):
        ax.imshow(pack.images[i], cmap="gray", vmin=0, vmax=255)
        for d in pack.frame(i).annotation.drones:
            x0, y0, x1, y1 = d.bbox_xyxy
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#f47230"))
        for d in found[i]:
            ax.plot(*d.center_uv, "o", ms=14, mfc="none", mec="#257de0", mew=1.5)
        ax.set_xlim(0, 320)
        ax.set_ylim(320, 0)
        ax.axis("off")
    fig.suptitle(f"{title}: blue circles should sit on the orange boxes")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    protocol = load_protocol()
    out_root = args.checkpoint_root / "baselines"
    skipped = {}
    with zipfile.ZipFile(args.archive_dir / "models.zip") as archive:
        for method, weight_name, path in published_weights(archive.namelist()):
            name = model_id(method, weight_name)
            if any(args.results_root.glob(f"*_imrc_{name}/metrics.json")):
                print(f"{name}: already evaluated")
                continue
            started = utc_now()
            onnx_path = out_root / f"{name}.onnx"
            try:
                with tempfile.TemporaryDirectory() as folder:
                    weights = Path(folder) / f"weights{Path(path).suffix}"
                    weights.write_bytes(archive.read(path))
                    detector, n_parameters = build_detector(
                        method, weights, onnx_path, protocol.q1_size_wh
                    )
            except ValueError as exc:
                skipped[name] = str(exc)
                print(f"{name}: skipped, {exc}")
                continue
            run_id = make_run_id(date.today(), "imrc", name)
            out_dir = args.results_root / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            result, shown = evaluate(detector, args.pack_dir, protocol, out_dir)
            save_preview(
                PackedSplit(args.pack_dir, "val"), shown, name, args.preview_dir / f"{name}.png"
            )
            meta = build_meta(
                run_id,
                protocol=protocol,
                seed=None,
                started_at=started,
                finished_at=utc_now(),
                repo_dir=REPO_ROOT,
            )
            settings = {
                "script": "scripts/evaluate_baselines_q1.py",
                "weights": path,
                "training_by_the_authors": training_notes(archive, path),
                "test_splits": list(TEST_SPLITS),
            }
            write_run_record(out_dir, config=settings, meta=meta)
            model = {"name": name, "method": method, "n_parameters": n_parameters}
            model |= file_record(onnx_path)
            (out_dir / "metrics.json").write_text(
                json.dumps({"model": model, **result}, indent=1, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            for split in ("test", "test_downwash", "synthetic_test"):
                overall = result["splits"][split]["overall"]
                detection, error = overall["detection"], overall["errors"]["position_m"]["mean"]
                print(
                    f"{name} {split}: precision {detection['precision'] or 0:.2f}, "
                    f"recall {detection['recall']:.2f}, "
                    f"mean error {'n/a' if error is None else f'{error:.3f} m'}",
                    flush=True,
                )
    for name, reason in skipped.items():
        print(f"not evaluated: {name} ({reason})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
