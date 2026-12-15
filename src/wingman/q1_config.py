"""Settings of the Q1 models, read from ``configs/q1_train.yaml``. No torch here."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from wingman.protocol import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "q1_train.yaml"


@dataclass(frozen=True)
class Stage:
    name: str
    split: str
    epochs: int
    lr: float


@dataclass(frozen=True)
class LossWeights:
    offset_weight: float
    distance_weight: float


@dataclass(frozen=True)
class Augment:
    flip_probability: float
    contrast: tuple[float, float]
    brightness: tuple[float, float]
    max_noise_std: float


@dataclass(frozen=True)
class Quantization:
    calibration_split: str
    calibration_frames: int
    reduce_range: bool


@dataclass(frozen=True)
class Q1Config:
    widths: tuple[int, ...]
    batch_size: int
    num_workers: int
    weight_decay: float
    warmup_steps: int
    stages: tuple[Stage, ...]
    loss: LossWeights
    augment: Augment
    quantization: Quantization

    def __post_init__(self) -> None:
        names = [s.name for s in self.stages]
        if not names or len(set(names)) != len(names):
            raise ValueError("stages need unique names")
        if any(s.epochs < 1 or s.lr <= 0 for s in self.stages):
            raise ValueError("every stage needs at least one epoch and a positive lr")
        if any("test" in s.split for s in self.stages) or "test" in (
            self.quantization.calibration_split
        ):
            raise ValueError("test splits must not be used for training or calibration")

    def to_dict(self) -> dict[str, Any]:
        """Plain lists and dicts, for YAML and for checkpoints."""
        return yaml.safe_load(yaml.safe_dump(_plain(asdict(self))))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def parse_config(raw: dict[str, Any]) -> Q1Config:
    """Unknown or missing keys raise, so a typo cannot silently fall back to a default."""
    values = dict(raw)
    augment = dict(values.pop("augment"))
    augment["contrast"] = tuple(augment["contrast"])
    augment["brightness"] = tuple(augment["brightness"])
    return Q1Config(
        widths=tuple(values.pop("widths")),
        stages=tuple(Stage(**s) for s in values.pop("stages")),
        loss=LossWeights(**values.pop("loss")),
        augment=Augment(**augment),
        quantization=Quantization(**values.pop("quantization")),
        **values,
    )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Q1Config:
    return parse_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def learning_rate(step: int, total_steps: int, base: float, warmup_steps: int) -> float:
    """Linear warm-up, then a cosine down to 1% of ``base`` at the last step."""
    warmup = min(warmup_steps, total_steps // 10)
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total_steps - 1 - warmup, 1)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def model_name(width: int, variant: str) -> str:
    """Name used in run ids, e.g. ``tinynet_w16_int8``."""
    return f"tinynet_w{width}_{variant}"


def run_name(width: int, seed: int) -> str:
    """Folder of one training run, e.g. ``tinynet_w16_s0``."""
    return f"tinynet_w{width}_s{seed}"


# Variant -> file name of its exported model, inside the training folder. ``synthonly`` is the
# float model before it saw any real image: the ablation for training on synthetic data alone.
ONNX_FILES = {"float": "float.onnx", "int8": "int8.onnx", "synthonly": "synthonly.onnx"}
