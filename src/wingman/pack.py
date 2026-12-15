"""A split packed into two files: fast to read at random, and free of image decoding.

- ``<name>.images.npy``: uint8 images (N, H, W), memory-mapped when read.
- ``<name>.labels.npz``: frame ids, cameras, observer attitude, and all neighbours in flat
  arrays; frame ``i`` owns neighbours ``start[i]:start[i + 1]``.

Packs hold dataset images, so they stay on Colab and are never committed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from wingman.annotations import DroneAnnotation, FrameAnnotation
from wingman.datasets.imrclab import LabelledFrame

PER_FRAME = ("camera_matrix", "dist_coeffs", "rvec", "tvec", "quaternion")


def pack_paths(directory: Path, name: str) -> tuple[Path, Path]:
    directory = Path(directory)
    return directory / f"{name}.images.npy", directory / f"{name}.labels.npz"


def write_pack(
    directory: Path,
    name: str,
    frames: Sequence[LabelledFrame],
    read_image: Callable[[LabelledFrame], NDArray[np.uint8]],
) -> None:
    """Write one split. The labels are written last, so a pack with labels is complete."""
    if not frames:
        raise ValueError(f"split {name!r} has no frames")
    images_path, labels_path = pack_paths(directory, name)
    images_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.unlink(missing_ok=True)
    height, width = frames[0].annotation.height, frames[0].annotation.width
    images = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(len(frames), height, width)
    )
    for i, frame in enumerate(frames):
        image = read_image(frame)
        if image.shape != (height, width) or image.dtype != np.uint8:
            raise ValueError(f"{frame.image_path}: expected uint8 {height}x{width}")
        images[i] = image
    images.flush()
    del images

    drones = [d for f in frames for d in f.annotation.drones]
    counts = [len(f.annotation.drones) for f in frames]
    np.savez(
        labels_path,
        frame_id=np.array([f.annotation.frame_id for f in frames]),
        sequence_id=np.array([f.annotation.sequence_id for f in frames]),
        image_path=np.array([f.image_path for f in frames]),
        start=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        center_uv=np.array([d.center_uv for d in drones], dtype=float).reshape(-1, 2),
        bbox_xyxy=np.array([d.bbox_xyxy for d in drones], dtype=float).reshape(-1, 4),
        p_camera=np.array([d.p_camera for d in drones], dtype=float).reshape(-1, 3),
        p_level=np.array([d.p_level for d in drones], dtype=float).reshape(-1, 3),
        **{k: np.stack([getattr(f, k) for f in frames]) for k in PER_FRAME},
    )


def is_complete(directory: Path, name: str) -> bool:
    return all(p.exists() for p in pack_paths(directory, name))


class PackedSplit:
    """Random access to the images and labels of one packed split."""

    def __init__(self, directory: Path, name: str) -> None:
        images_path, labels_path = pack_paths(directory, name)
        self.name = name
        self.images = np.load(images_path, mmap_mode="r")
        with np.load(labels_path) as labels:
            self._labels = {k: labels[k] for k in labels.files}
        if len(self.images) != len(self._labels["frame_id"]):
            raise ValueError(f"{name}: images and labels have different lengths")

    def __len__(self) -> int:
        return len(self.images)

    def sequences(self) -> list[str]:
        return sorted(set(self._labels["sequence_id"].tolist()))

    def frame(self, i: int) -> LabelledFrame:
        lab = self._labels
        drones = tuple(
            DroneAnnotation(
                center_uv=tuple(lab["center_uv"][j]),
                bbox_xyxy=tuple(lab["bbox_xyxy"][j]),
                p_camera=tuple(lab["p_camera"][j]),
                p_level=tuple(lab["p_level"][j]),
            )
            for j in range(lab["start"][i], lab["start"][i + 1])
        )
        annotation = FrameAnnotation(
            frame_id=str(lab["frame_id"][i]),
            sequence_id=str(lab["sequence_id"][i]),
            width=self.images.shape[2],
            height=self.images.shape[1],
            drones=drones,
        )
        return LabelledFrame(
            annotation, str(lab["image_path"][i]), **{k: lab[k][i] for k in PER_FRAME}
        )
