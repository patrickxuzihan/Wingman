"""Pure helpers for summarising unfamiliar datasets (phase 0b probes).

Nothing here touches the network or the file system, so everything is unit-tested on
synthetic inputs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from wingman.metrics import bin_index, bin_labels


def describe_structure(obj: Any, *, max_keys: int = 30, max_depth: int = 6) -> Any:
    """A compact, JSON-ready description of nested data: types, keys, lengths, examples."""

    def walk(value: Any, depth: int) -> Any:
        if depth > max_depth:
            return {"type": type(value).__name__, "truncated": True}
        if isinstance(value, Mapping):
            keys = list(value)
            return {
                "type": "dict",
                "n_keys": len(keys),
                "keys": {str(k): walk(value[k], depth + 1) for k in keys[:max_keys]},
            }
        if isinstance(value, list | tuple):
            return {
                "type": "list",
                "length": len(value),
                "item": walk(value[0], depth + 1) if value else None,
            }
        if isinstance(value, str):
            return {"type": "str", "example": value[:80]}
        if isinstance(value, bytes):
            return {"type": "bytes", "length": len(value)}
        if value is None or isinstance(value, bool | int | float):
            return {"type": type(value).__name__, "example": value}
        return {"type": type(value).__name__}

    return walk(obj, 0)


def inventory(entries: Iterable[tuple[str, int | None]], *, n_largest: int = 10) -> dict[str, Any]:
    """Counts and bytes by extension and by top-level folder for (posix path, size) pairs."""
    files = [(str(p), s) for p, s in entries]
    by_ext: dict[str, dict[str, int]] = {}
    by_top: dict[str, dict[str, int]] = {}
    for path, size in files:
        pure = PurePosixPath(path)
        ext = pure.suffix.lower() or "(none)"
        if pure.suffixes[-2:-1] == [".tar"]:
            ext = ".tar" + ext
        top = pure.parts[0] if len(pure.parts) > 1 else "(root)"
        for table, key in ((by_ext, ext), (by_top, top)):
            slot = table.setdefault(key, {"count": 0, "bytes": 0})
            slot["count"] += 1
            slot["bytes"] += size or 0
    largest = sorted(files, key=lambda item: -(item[1] or 0))[:n_largest]
    return {
        "n_files": len(files),
        "total_bytes": sum(s or 0 for _, s in files),
        "unknown_sizes": sum(s is None for _, s in files),
        "by_extension": dict(sorted(by_ext.items(), key=lambda kv: -kv[1]["bytes"])),
        "by_top_level": dict(sorted(by_top.items())),
        "largest": [{"path": p, "bytes": s} for p, s in largest],
        "sample": [p for p, _ in files[:n_largest]],
    }


def numeric_summary(values: ArrayLike) -> dict[str, Any]:
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"count": 0}
    p10, median, p90 = np.percentile(v, [10, 50, 90])
    return {
        "count": int(v.size),
        "min": float(v.min()),
        "p10": float(p10),
        "median": float(median),
        "p90": float(p90),
        "max": float(v.max()),
    }


def bin_counts(values: ArrayLike, edges: Sequence[float]) -> list[dict[str, Any]]:
    """How many values fall in each protocol bin (values below the first edge are skipped)."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v) & (v >= edges[0])]
    idx = bin_index(v, edges)
    return [
        {"bin": label, "count": int(np.sum(idx == k))} for k, label in enumerate(bin_labels(edges))
    ]


def top_counts(values: Iterable[Any], n: int = 10) -> list[dict[str, Any]]:
    return [{"value": str(k), "count": c} for k, c in Counter(values).most_common(n)]


# ---------------------------------------------------------------------------
# YAML written with yaml.dump() from numpy values
# ---------------------------------------------------------------------------

_PY = "tag:yaml.org,2002:python/"


def _base_loader() -> type:
    return getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_yaml_lenient(text: str) -> tuple[Any, dict[str, int]]:
    """Safe-load YAML that may contain ``yaml.dump`` tags for numpy scalars and tuples.

    Numpy scalars become plain Python numbers and tuples become lists. Any other Python
    object tag becomes a placeholder dict; the second return value counts them by tag.
    No arbitrary objects are ever constructed.
    """
    unsupported: Counter[str] = Counter()

    class Loader(_base_loader()):  # type: ignore[misc]
        pass

    def construct_tuple(loader: Any, node: Any) -> list[Any]:
        return loader.construct_sequence(node, deep=True)

    def construct_apply(loader: Any, suffix: str, node: Any) -> Any:
        if isinstance(node, yaml.SequenceNode):
            args, state = loader.construct_sequence(node, deep=True), None
        elif isinstance(node, yaml.MappingNode):
            mapping = loader.construct_mapping(node, deep=True)
            args, state = mapping.get("args", []), mapping.get("state")
        else:
            args, state = [loader.construct_scalar(node)], None
        if suffix == "numpy.dtype":
            return {"__numpy_dtype__": args, "state": state}
        if suffix.endswith("multiarray.scalar") and len(args) == 2:
            dtype_info, raw = args
            if isinstance(dtype_info, dict) and "__numpy_dtype__" in dtype_info:
                dtype = np.dtype(dtype_info["__numpy_dtype__"][0])
                st = dtype_info.get("state")
                if isinstance(st, list) and len(st) > 1 and st[1] in ("<", ">"):
                    dtype = dtype.newbyteorder(st[1])
                if isinstance(raw, str):  # older numpy dumps raw bytes as a latin-1 string
                    raw = raw.encode("latin-1")
                return np.frombuffer(raw, dtype=dtype)[0].item()
        unsupported[f"python/object/apply:{suffix}"] += 1
        return {"__unsupported_tag__": f"python/object/apply:{suffix}"}

    def construct_other(loader: Any, suffix: str, node: Any) -> Any:
        unsupported[f"python/{suffix}"] += 1
        return {"__unsupported_tag__": f"python/{suffix}"}

    Loader.add_constructor(_PY + "tuple", construct_tuple)
    Loader.add_multi_constructor(_PY + "object/apply:", construct_apply)
    Loader.add_multi_constructor(_PY, construct_other)
    data = yaml.load(text, Loader=Loader)  # Loader derives from the safe loader
    return data, dict(unsupported)


# ---------------------------------------------------------------------------
# OpenCV camera model
# ---------------------------------------------------------------------------


def project_opencv(
    points: ArrayLike, camera_matrix: ArrayLike, dist_coeffs: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Project camera-frame points (N, 3) like ``cv2.projectPoints`` with zero rvec/tvec.

    Supports 4, 5 or 8 distortion coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6]]).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    k = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    d = np.zeros(8) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=float).ravel()
    if d.size not in (0, 4, 5, 8):
        raise ValueError("expected 4, 5 or 8 distortion coefficients")
    d = np.concatenate([d, np.zeros(8 - d.size)])
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    x = p[:, 0] / p[:, 2]
    y = p[:, 1] / p[:, 2]
    r2 = x * x + y * y
    radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = k[0, 0] * xd + k[0, 1] * yd + k[0, 2]
    v = k[1, 1] * yd + k[1, 2]
    return np.stack([u, v], axis=-1)
