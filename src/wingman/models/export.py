"""Export a trained network to ONNX, and quantize it to int8 (GUIDE.md, section 5.7)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wingman.models.tinynet import TinyNet, fused_copy
from wingman.pack import PackedSplit
from wingman.q1 import prepare_input
from wingman.q1_config import Quantization


def export_onnx(
    model: torch.nn.Module, channels: int, outputs: list[str], path: Path, size_wh: tuple[int, int]
) -> None:
    """Write a float32 ONNX file with a fixed 1xCxHxW input called ``image``."""
    width, height = size_wh
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.cpu().eval(),
        (torch.zeros(1, channels, height, width),),
        str(path),
        input_names=["image"],
        output_names=outputs,
        external_data=False,
        dynamo=True,
    )


def export_float(model: TinyNet, path: Path, size_wh: tuple[int, int]) -> None:
    """Export a Q1 network, with its batch normalisation folded in."""
    export_onnx(fused_copy(model), 1, ["confidence", "regression"], path, size_wh)


def calibration_indices(n_frames: int, n_wanted: int) -> list[int]:
    """Evenly spaced frames, so every flight contributes and the choice is repeatable."""
    n = min(n_wanted, n_frames)
    return np.linspace(0, n_frames - 1, n).round().astype(int).tolist()


def quantize(
    float_path: Path,
    int8_path: Path,
    pack: PackedSplit,
    settings: Quantization,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    """Static QDQ quantization. Returns the ids of the calibration frames.

    ``overrides`` changes single options of ONNX Runtime's ``quantize_static``. Only the
    speed diagnosis uses it; every reported int8 model has the options below.
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    rows = calibration_indices(len(pack), settings.calibration_frames)

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._images: Iterator[int] = iter(rows)

        def get_next(self) -> dict[str, np.ndarray] | None:
            i = next(self._images, None)
            if i is None:
                return None
            return {"image": prepare_input(np.asarray(pack.images[i : i + 1]))}

    options = {
        "quant_format": QuantFormat.QDQ,
        "per_channel": True,
        "reduce_range": settings.reduce_range,
        "activation_type": QuantType.QUInt8,
        "weight_type": QuantType.QInt8,
    }
    quantize_static(str(float_path), str(int8_path), Reader(), **(options | (overrides or {})))
    return [pack.frame(i).annotation.frame_id for i in rows]
