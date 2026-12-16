"""Read published model weights as plain numpy arrays, without running code from the files.

A PyTorch ``.pt`` file is a zip with a pickle inside, and unpickling can call any function
the file names. :func:`read_torch_checkpoint` therefore replaces everything except tensors
and plain containers with inert placeholders. Neither PyTorch nor the original model code
is needed.
"""

from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

STORAGE_DTYPES = {
    "DoubleStorage": np.dtype("<f8"),
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


class _Placeholder:
    """Stands in for a class or function of the file. Creating or calling it does nothing."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _Placeholder:
        return super().__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, Mapping):
            self.__dict__.update(state)

    def __setitem__(self, key: Any, value: Any) -> None:
        pass

    def append(self, value: Any) -> None:
        pass

    def extend(self, values: Any) -> None:
        pass


def _rebuild_tensor(
    storage: NDArray[Any], offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_: Any
) -> NDArray[Any]:
    """The array view that PyTorch describes by offset, size and stride, as a copy."""
    if len(size) != len(stride) or min((offset, *size, *stride), default=0) < 0:
        raise ValueError("invalid tensor layout")
    if 0 in size:
        return np.zeros(size, dtype=storage.dtype)
    last = offset + sum((n - 1) * s for n, s in zip(size, stride, strict=True))
    if last >= storage.size:
        raise ValueError("a tensor reaches beyond its storage")
    steps = tuple(s * storage.itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(storage[offset:], size, steps).copy()


class _SafeUnpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, archive: zipfile.ZipFile, root: str) -> None:
        super().__init__(file)
        self._archive = archive
        self._root = root
        self._storages: dict[str, NDArray[Any]] = {}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module in ("builtins", "__builtin__") and name == "set":
            return set
        if module == "torch" and name in STORAGE_DTYPES:
            return STORAGE_DTYPES[name]
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *_: data
        return type(name, (_Placeholder,), {"__module__": module})

    def persistent_load(self, pid: Any) -> NDArray[Any]:
        kind, dtype, key, _, n_items = pid
        if kind != "storage" or not isinstance(dtype, np.dtype):
            raise ValueError("unsupported storage in the checkpoint")
        if key not in self._storages:
            data = self._archive.read(f"{self._root}/data/{key}")
            self._storages[key] = np.frombuffer(data, dtype=dtype, count=int(n_items))
        return self._storages[key]


@dataclass(frozen=True, eq=False)
class Checkpoint:
    tensors: dict[str, NDArray[Any]]  # as in a PyTorch state dict
    modules: dict[str, tuple[str, dict[str, Any]]]  # name -> (class name, simple attributes)


def _collect(module: Any, prefix: str, found: Checkpoint) -> None:
    state = vars(module)
    simple = {k: v for k, v in state.items() if isinstance(v, int | float | str | bool)}
    found.modules[prefix.rstrip(".")] = (type(module).__name__, simple)
    for group in ("_parameters", "_buffers"):
        for name, value in (state.get(group) or {}).items():
            if isinstance(value, np.ndarray):
                found.tensors[prefix + name] = value
    for name, child in (state.get("_modules") or {}).items():
        if isinstance(child, _Placeholder):
            _collect(child, f"{prefix}{name}.", found)


def read_torch_checkpoint(path: Path) -> Checkpoint:
    """Weights of a YOLO checkpoint: a dict with the whole network under 'ema' or 'model'."""
    with zipfile.ZipFile(path) as archive:
        (index,) = (n for n in archive.namelist() if n.endswith("/data.pkl"))
        root = index.rsplit("/", 1)[0]
        content = _SafeUnpickler(io.BytesIO(archive.read(index)), archive, root).load()
    if not isinstance(content, Mapping):
        raise ValueError("expected a dict in the checkpoint")
    network = content.get("ema") or content.get("model")
    if not isinstance(network, _Placeholder):
        raise ValueError("no network in the checkpoint")
    found = Checkpoint({}, {})
    _collect(network, "", found)
    return found


def read_keras_layers(path: Path) -> list[dict[str, NDArray[Any]]]:
    """Weights of a Keras ``.h5`` model: one dict per layer that has any, in network order.

    Keys are the short names: kernel, bias, gamma, beta, moving_mean, moving_variance.
    """
    import h5py

    def text(value: Any) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    layers = []
    with h5py.File(path, "r") as f:
        root = f.get("model_weights", f)
        for layer in map(text, root.attrs["layer_names"]):
            names = [text(n) for n in root[layer].attrs["weight_names"]]
            if names:
                layers.append(
                    {n.rsplit("/", 1)[-1].split(":")[0]: root[layer][n][()] for n in names}
                )
    return layers
