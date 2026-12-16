"""Reading published weights. The fake checkpoint is written byte by byte in PyTorch's file
format, so the reader is tested without PyTorch, and against a file that tries to run code."""

import io
import pickle
import zipfile
from collections import OrderedDict

import numpy as np
import pytest

from wingman.weights import read_torch_checkpoint


class Named:
    """A class or function that only the file knows, written as 'module name'."""

    def __init__(self, module: str, name: str) -> None:
        self.module, self.name = module, name

    def __call__(self) -> None:
        raise AssertionError("never called while writing")


class Call:
    """Pickles as: call ``function`` with ``args``, then set ``state``."""

    def __init__(self, function: Named, args: tuple = (), state: dict | None = None) -> None:
        self._parts = (function, args, state)

    def __reduce__(self):
        return self._parts


class Storage:
    def __init__(self, kind: str, data: np.ndarray) -> None:
        self.kind, self.data = kind, data


class Writer(pickle._Pickler):
    def __init__(self, file) -> None:
        super().__init__(file, protocol=2)
        self.storages: list[Storage] = []

    def persistent_id(self, obj):
        if not isinstance(obj, Storage):
            return None
        self.storages.append(obj)
        key = str(len(self.storages) - 1)
        return ("storage", Named("torch", obj.kind), key, "cpu", obj.data.size)

    def save(self, obj, save_persistent_id=True):
        if isinstance(obj, Named):
            self.write(b"c" + f"{obj.module}\n{obj.name}\n".encode())
            return None
        return super().save(obj, save_persistent_id)


def tensor(data: np.ndarray, kind: str, size=None, stride=None, offset: int = 0) -> Call:
    size = data.shape if size is None else size
    if stride is None:
        stride = tuple(int(np.prod(size[i + 1 :])) for i in range(len(size)))
    args = (Storage(kind, data.ravel()), offset, size, stride, False, OrderedDict())
    return Call(Named("torch._utils", "_rebuild_tensor_v2"), args)


def module(class_name: str, parameters=None, buffers=None, children=None, **attributes) -> Call:
    state = {
        "_parameters": OrderedDict(parameters or {}),
        "_buffers": OrderedDict(buffers or {}),
        "_modules": OrderedDict(children or {}),
        **attributes,
    }
    return Call(Named("models.yolo", class_name), (), state)


def write_checkpoint(path, content) -> None:
    buffer = io.BytesIO()
    writer = Writer(buffer)
    writer.dump(content)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("best/data.pkl", buffer.getvalue())
        for i, storage in enumerate(writer.storages):
            zf.writestr(f"best/data/{i}", storage.data.tobytes())


def network(weight: Call) -> Call:
    norm = module(
        "BatchNorm2d",
        buffers={"num_batches_tracked": tensor(np.array(7, np.int64), "LongStorage", (), ())},
        eps=0.001,
    )
    conv = module("Conv2d", parameters={"weight": weight, "bias": None})
    layer = module("Conv", children={"conv": conv, "bn": norm, "act": module("SiLU")})
    return module("Model", children={"model": module("Sequential", children={"0": layer})})


def test_weights_come_back_as_arrays_with_their_names(tmp_path) -> None:
    weight = np.arange(24, dtype=np.float16).reshape(2, 3, 2, 2)
    content = {"epoch": -1, "ema": None, "model": network(tensor(weight, "HalfStorage"))}
    write_checkpoint(tmp_path / "best.pt", content)
    checkpoint = read_torch_checkpoint(tmp_path / "best.pt")
    assert set(checkpoint.tensors) == {"model.0.conv.weight", "model.0.bn.num_batches_tracked"}
    np.testing.assert_array_equal(checkpoint.tensors["model.0.conv.weight"], weight)
    assert checkpoint.tensors["model.0.bn.num_batches_tracked"] == 7
    assert checkpoint.modules["model.0.act"][0] == "SiLU"
    assert checkpoint.modules["model.0.bn"] == ("BatchNorm2d", {"eps": 0.001})


def test_views_into_a_shared_storage(tmp_path) -> None:
    data = np.arange(12, dtype=np.float32)
    transposed = tensor(data, "FloatStorage", size=(4, 2), stride=(1, 4), offset=4)
    write_checkpoint(tmp_path / "best.pt", {"model": network(transposed)})
    found = read_torch_checkpoint(tmp_path / "best.pt").tensors["model.0.conv.weight"]
    np.testing.assert_array_equal(found, data.reshape(3, 4)[1:].T)


def test_code_in_the_file_is_never_run(tmp_path) -> None:
    target = tmp_path / "attacked"
    attacks = [
        Call(Named("os", "system"), (f'echo x > "{target}"',)),
        Call(Named("builtins", "exec"), (f"open({str(target)!r}, 'w')",)),
        Call(Named("pathlib", "Path"), (str(target),), {"x": 1}),
    ]
    content = {"model": network(tensor(np.ones(4, np.float32), "FloatStorage")), "x": attacks}
    write_checkpoint(tmp_path / "best.pt", content)
    assert "model.0.conv.weight" in read_torch_checkpoint(tmp_path / "best.pt").tensors
    assert not target.exists()


def test_a_tensor_cannot_reach_beyond_its_storage(tmp_path) -> None:
    broken = tensor(np.ones(4, np.float32), "FloatStorage", size=(100,), stride=(1,))
    write_checkpoint(tmp_path / "best.pt", {"model": network(broken)})
    with pytest.raises(ValueError, match="beyond its storage"):
        read_torch_checkpoint(tmp_path / "best.pt")
