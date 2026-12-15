"""Download the IMRCLab archives to Drive once, then pack the Q1 splits on Colab's disk.

Example (Colab):

    python scripts/prepare_imrc.py \
        --archive-dir /content/drive/MyDrive/wingman/data/imrc \
        --pack-dir /content/wingman_data/imrc \
        --results-root /content/drive/MyDrive/wingman/results \
        --preview-dir /content/wingman_data/previews

Writes ``results/<run_id>/`` with counts only. The preview images show dataset frames with
their labels; they are for checking by eye in the notebook and are never committed.
Refuses to run outside Colab unless ``--allow-non-colab`` is given.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
import zipfile
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from wingman import remote
from wingman.datasets import imrclab
from wingman.environment import on_colab
from wingman.pack import PackedSplit, is_complete, write_pack
from wingman.probe import bin_counts, load_yaml_lenient, numeric_summary
from wingman.protocol import REPO_ROOT, Protocol, load_protocol
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record
from wingman.splits import load_splits

REAL_ARCHIVE = "physical_all.zip"
ARCHIVES = (REAL_ARCHIVE, "blender_train50k.zip", "blender_test500.zip", "models.zip")
MAX_ARCHIVE_BYTES = 2 * 1024 * remote.MIB
MIN_KNOWN_EXCLUSIONS = 0.95
MAX_LEVEL_RESIDUAL_M = 0.01


def download_archives(archive_dir: Path) -> dict[str, int]:
    """Fetch missing or incomplete archives; returns the size of each."""
    listing = None
    for base, headers in remote.nextcloud_share_endpoints(imrclab.SHARE_HOST, imrclab.SHARE_TOKEN):
        try:
            listing = dict(remote.webdav_walk(base, headers)["files"])
            break
        except OSError as exc:
            print(f"{base}: {exc}")
    if listing is None:
        raise RuntimeError("the dataset share did not answer")
    for name in ARCHIVES:
        path = archive_dir / name
        if path.exists() and path.stat().st_size == listing[name]:
            print(f"{name}: already on Drive")
            continue
        print(f"{name}: downloading {listing[name] / 1e6:.0f} MB", flush=True)
        url = f"{base.rstrip('/')}/{urllib.parse.quote(name)}"
        remote.download(url, path, max_bytes=MAX_ARCHIVE_BYTES, headers=headers)
        if path.stat().st_size != listing[name]:
            raise RuntimeError(f"{name}: incomplete download, run this again")
    return {name: listing[name] for name in ARCHIVES}


def read_gray(archive: zipfile.ZipFile, path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(archive.read(path))) as im:
        pixels = np.asarray(im)
    return pixels if pixels.ndim == 2 else pixels[..., 0]  # colour channels are identical


def load_labels(archive: zipfile.ZipFile, path: str) -> Any:
    return load_yaml_lenient(archive.read(path).decode("utf-8"))[0]


def collect_frames(
    archive: zipfile.ZipFile, sequences: Sequence[str]
) -> tuple[list[imrclab.LabelledFrame], dict[str, Any]]:
    """Labelled frames of the given sequences, with a report of what was dropped."""
    names = set(archive.namelist())
    label_files = imrclab.flight_label_files([n for n in names if n.endswith(".yaml")])
    missing = sorted(set(sequences) - set(label_files))
    if missing:
        raise ValueError(f"no label file for {missing}")
    frames: list[imrclab.LabelledFrame] = []
    dropped: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    per_sequence = {}
    for sequence in sequences:
        path = label_files[sequence]
        root = path.rsplit("/", 1)[0]
        labels = load_labels(archive, path)
        exclude: set[str] = set()
        if imrclab.exclusion_file(path) in names:
            exclude = imrclab.excluded_images(load_labels(archive, imrclab.exclusion_file(path)))
            # The label file may have been filtered already. A listed image that is in
            # neither the labels nor the archive means that the names do not line up.
            known = {k for k in exclude if k in labels["images"] or f"{root}/{k}" in names}
            exclusions.update(flights_with_list=1, listed=len(exclude), known=len(known))
        found, reasons = imrclab.labelled_frames(
            labels, sequence_id=sequence, image_root=root, exclude=exclude
        )
        present = [f for f in found if f.image_path in names]
        dropped["image_missing"] += len(found) - len(present)
        dropped.update(reasons)
        if not present:
            raise RuntimeError(f"{sequence}: no usable frame, dropped {reasons}")
        per_sequence[sequence] = len(present)
        frames += present
    if exclusions["known"] < MIN_KNOWN_EXCLUSIONS * exclusions["listed"]:
        raise RuntimeError(f"the exclusion lists do not match the images: {dict(exclusions)}")
    return frames, {
        "dropped": dict(dropped),
        "exclusion_lists": dict(exclusions),
        "frames_per_sequence": per_sequence,
    }


def level_residuals(frames: Sequence[imrclab.LabelledFrame]) -> dict[str, float]:
    """Per flight, the median gap between two routes to the same level-frame position.

    One route uses the motion-capture positions, the other the camera-frame position and
    the camera mount. They agree only if the coordinate conventions hold for that flight.
    """
    gaps: dict[str, list[float]] = {}
    for f in frames:
        for d in f.annotation.drones:
            p = imrclab.camera_to_level(d.p_camera, f.rvec, f.tvec, f.quaternion)[0]
            gap = float(np.linalg.norm(p - np.asarray(d.p_level)))
            gaps.setdefault(f.annotation.sequence_id, []).append(gap)
    return {sequence: float(np.median(g)) for sequence, g in gaps.items()}


def describe(frames: Sequence[imrclab.LabelledFrame], protocol: Protocol) -> dict[str, Any]:
    drones = [d for f in frames for d in f.annotation.drones]
    distances = [float(np.linalg.norm(d.p_level)) for d in drones]
    return {
        "frames": len(frames),
        "sequences": len({f.annotation.sequence_id for f in frames}),
        "neighbours": len(drones),
        "frames_by_visible_neighbours": dict(
            sorted(Counter(str(len(f.annotation.drones)) for f in frames).items())
        ),
        "distance_m": numeric_summary(distances),
        "distance_bins_q1": bin_counts(distances, protocol.bins.q1_distance_m),
    }


def save_preview(pack: PackedSplit, path: Path, n: int = 12) -> None:
    """Frames with their labelled centre and box, for a check by eye."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_drones = [i for i in range(len(pack)) if pack.frame(i).annotation.drones]
    picks = [with_drones[int(k)] for k in np.linspace(0, len(with_drones) - 1, n)]
    fig, axes = plt.subplots(2, n // 2, figsize=(2.6 * (n // 2), 5.6))
    for ax, i in zip(axes.flat, picks, strict=False):
        frame = pack.frame(i).annotation
        ax.imshow(pack.images[i], cmap="gray", vmin=0, vmax=255)
        for d in frame.drones:
            x0, y0, x1, y1 = d.bbox_xyxy
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="orange"))
            ax.plot(*d.center_uv, "+", color="orange")
        ax.set_title(frame.sequence_id, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{pack.name}: every orange box should sit on a drone")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--allow-non-colab", action="store_true")
    args = parser.parse_args(argv)
    if not on_colab() and not args.allow_non_colab:
        print("This script downloads a dataset and is meant for Colab. Refusing to run here.")
        return 2

    protocol = load_protocol()
    splits = {k: v for k, v in load_splits("imrc").items() if k != "unused"}
    started = utc_now()
    archive_bytes = download_archives(args.archive_dir)
    if all(is_complete(args.pack_dir, name) for name in splits):
        print(f"All splits are already packed in {args.pack_dir}")
        return 0

    summary: dict[str, Any] = {"archive_bytes": archive_bytes, "splits": {}}
    with zipfile.ZipFile(args.archive_dir / REAL_ARCHIVE) as real:
        for name, sequences in splits.items():
            synthetic = name.startswith("synthetic")
            archive = (
                zipfile.ZipFile(args.archive_dir / f"{sequences[0]}.zip") if synthetic else real
            )
            frames, report = collect_frames(archive, sequences)
            residuals = level_residuals(frames)
            broken = {k: v for k, v in residuals.items() if v > MAX_LEVEL_RESIDUAL_M}
            if broken:
                raise RuntimeError(f"coordinate conventions do not hold for {broken}")
            report["max_level_residual_m"] = max(residuals.values(), default=None)
            write_pack(args.pack_dir, name, frames, lambda f, a=archive: read_gray(a, f.image_path))
            summary["splits"][name] = {**describe(frames, protocol), **report}
            save_preview(PackedSplit(args.pack_dir, name), args.preview_dir / f"{name}.png")
            print(f"{name}: {len(frames)} frames", flush=True)

    run_id = args.run_id or make_run_id(date.today(), "imrc", "prepare")
    meta = build_meta(
        run_id,
        protocol=protocol,
        seed=None,
        started_at=started,
        finished_at=utc_now(),
        repo_dir=REPO_ROOT,
    )
    run_dir = args.results_root / run_id
    write_run_record(
        run_dir,
        config={
            "script": "scripts/prepare_imrc.py",
            "splits": {k: list(v) for k, v in splits.items()},
        },
        meta=meta,
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
