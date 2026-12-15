"""Data splits by whole sequence (GUIDE.md, section 5.5)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from wingman.protocol import REPO_ROOT

SPLITS_DIR = REPO_ROOT / "configs" / "splits"


def parse_splits(raw: Any) -> dict[str, tuple[str, ...]]:
    """Split name -> sequence ids. A sequence may appear only once in the whole file."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("splits"), Mapping):
        raise ValueError("a split file needs a 'splits' mapping")
    splits: dict[str, tuple[str, ...]] = {}
    owner: dict[str, str] = {}
    for name, sequences in raw["splits"].items():
        if not isinstance(sequences, list) or not sequences:
            raise ValueError(f"split {name!r} must be a non-empty list")
        for sequence in map(str, sequences):
            if sequence in owner:
                raise ValueError(f"{sequence!r} is in both {owner[sequence]!r} and {name!r}")
            owner[sequence] = str(name)
        splits[str(name)] = tuple(map(str, sequences))
    return splits


def load_splits(dataset: str, directory: Path = SPLITS_DIR) -> dict[str, tuple[str, ...]]:
    path = Path(directory) / f"{dataset}.yaml"
    return parse_splits(yaml.safe_load(path.read_text(encoding="utf-8")))
