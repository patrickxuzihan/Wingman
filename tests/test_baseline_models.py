"""The baseline networks and their weight files. Needs PyTorch, so it runs on Colab."""

import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from wingman.models.baselines import (  # noqa: E402
    LocaNet,
    TinyYolo,
    YoloConv,
    load_locanet,
    load_tiny_yolo,
)
from wingman.models.tinynet import count_parameters  # noqa: E402
from wingman.weights import read_torch_checkpoint  # noqa: E402


def trained(model: nn.Module, channels: int) -> nn.Module:
    """Random weights with batch normalisation statistics that are not the defaults."""
    torch.manual_seed(0)
    for p in model.parameters():
        if p.ndim > 1:
            nn.init.kaiming_normal_(p)
    model.train()(torch.rand(2, channels, 320, 320))
    return model.eval()


def save_yolo(model: TinyYolo, path, activation: type = nn.SiLU) -> None:
    """In the format of the published files: the whole network, in half precision."""
    for module in model.modules():
        if isinstance(module, YoloConv):
            module.act = activation()
    torch.save({"epoch": -1, "model": model.half(), "ema": None, "optimizer": None}, path)
    model.float()


def save_locanet(model: LocaNet, path) -> None:
    """In the layout of a Keras .h5 file."""
    h5py = pytest.importorskip("h5py")
    arrays = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    layers = [("input_1", {})]
    for i in range(4):
        tail = "" if i == 0 else f"_{i}"
        kernel = arrays[f"convs.{i}.weight"].transpose(2, 3, 1, 0)
        layers.append((f"conv2d{tail}", {"kernel": kernel}))
        names = {"gamma": "weight", "beta": "bias", "moving_mean": "running_mean",
                 "moving_variance": "running_var"}  # fmt: skip
        values = {k: arrays[f"norms.{i}.{v}"] for k, v in names.items()}
        layers.append((f"batch_normalization{tail}", values))
        layers.append((f"activation{tail}", {}))
    head = {"kernel": arrays["head.weight"].transpose(2, 3, 1, 0), "bias": arrays["head.bias"]}
    layers.append(("conv2d_4", head))
    with h5py.File(path, "w") as f:
        root = f.create_group("model_weights")
        root.attrs["layer_names"] = [name.encode() for name, _ in layers]
        for name, values in layers:
            group = root.create_group(name)
            group.attrs["weight_names"] = [f"{name}/{k}:0".encode() for k in values]
            for k, v in values.items():
                group.create_dataset(f"{name}/{k}:0", data=v)


def test_sizes_match_the_published_architectures() -> None:
    assert count_parameters(TinyYolo()) == 8_669_876
    assert count_parameters(LocaNet()) == 24_634
    with torch.no_grad():
        fine, coarse = TinyYolo()(torch.zeros(1, 3, 320, 320))
        grid = LocaNet()(torch.zeros(1, 1, 320, 320))
    assert (fine.shape, coarse.shape) == ((1, 18, 20, 20), (1, 18, 10, 10))
    assert grid.shape == (1, 2, 40, 40)


def test_yolo_weights_survive_the_file(tmp_path) -> None:
    model = trained(TinyYolo(), 3)
    model.model[20].anchors.copy_(torch.rand(2, 3, 2))
    save_yolo(model, tmp_path / "best.pt")
    assert read_torch_checkpoint(tmp_path / "best.pt").modules["model.0.act"][0] == "SiLU"
    loaded = load_tiny_yolo(tmp_path / "best.pt")
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        for a, b in zip(loaded(x), model.half().float()(x), strict=True):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(loaded.model[20].anchors, model.model[20].anchors)


def test_another_network_or_activation_is_refused(tmp_path) -> None:
    save_yolo(TinyYolo(), tmp_path / "relu.pt", activation=nn.ReLU)
    with pytest.raises(ValueError, match="activation"):
        load_tiny_yolo(tmp_path / "relu.pt")
    torch.save({"model": nn.Sequential(nn.Conv2d(3, 8, 3))}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="YOLOv3-tiny"):
        load_tiny_yolo(tmp_path / "other.pt")


def test_locanet_weights_survive_the_file(tmp_path) -> None:
    model = trained(LocaNet(), 1)
    save_locanet(model, tmp_path / "model.h5")
    loaded = load_locanet(tmp_path / "model.h5")
    x = torch.rand(1, 1, 320, 320)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), model(x), atol=1e-5, rtol=1e-5)


def test_baselines_and_profile_run_end_to_end(tmp_path) -> None:
    """Real files through the real scripts, with random weights and tiny packs."""
    for package in ("onnxruntime", "onnxscript", "h5py"):
        pytest.importorskip(package)
    import dataclasses

    from test_q1_scripts import _script, make_packs
    from wingman.models.export import export_float
    from wingman.models.tinynet import TinyNet
    from wingman.protocol import load_protocol
    from wingman.q1_config import ONNX_FILES, load_config, run_name

    packs, checkpoints, results = (tmp_path / d for d in ("packs", "checkpoints", "results"))
    make_packs(packs)
    yolo = trained(TinyYolo(), 3)
    yolo.model[20].anchors.copy_(torch.tensor([[[1, 1], [2, 2], [3, 4]], [[3, 3], [4, 5], [9, 9]]]))
    save_yolo(yolo, tmp_path / "best.pt")
    save_locanet(trained(LocaNet(), 1), tmp_path / "net.h5")
    torch.save({"model": nn.Sequential(nn.Conv2d(3, 8, 3))}, tmp_path / "other.pt")
    with zipfile.ZipFile(tmp_path / "models.zip", "w") as zf:
        zf.write(tmp_path / "best.pt", "models/yolo/real-run/weights/best.pt")
        zf.write(tmp_path / "other.pt", "models/yolo/large-net/weights/best.pt")
        zf.write(tmp_path / "net.h5", "models/locanet/real-run.h5")
    common = ["--checkpoint-root", str(checkpoints), "--results-root", str(results)]
    data = ["--pack-dir", str(packs)]
    baselines = _script("evaluate_baselines_q1")
    extra = ["--archive-dir", str(tmp_path), "--preview-dir", str(tmp_path / "previews")]
    assert baselines.main([*common, *data, *extra]) == 0
    names = {p.name.split("_", 2)[2] for p in results.iterdir()}
    assert names == {"yolo_real_run", "locanet_real_run"}

    size = load_protocol().q1_size_wh
    config = dataclasses.replace(load_config(), widths=(4,))
    path = checkpoints / run_name(4, 0) / ONNX_FILES["float"]
    export_float(trained(TinyNet(4), 1), path, size)
    from wingman.models.export import quantize
    from wingman.pack import PackedSplit

    settings = dataclasses.replace(config.quantization, calibration_frames=4)
    quantize(path, path.with_name(ONNX_FILES["int8"]), PackedSplit(packs, "train"), settings)
    import json

    import yaml

    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    use_config = ["--config", str(tmp_path / "config.yaml")]
    assert _script("profile_q1").main([*common, *data, *use_config]) == 0
    report = json.loads(next(results.glob("*_q1_profile_s0/profile.json")).read_text())
    assert [m["name"] for m in report["models"]] == ["tinynet_w4_float", "tinynet_w4_int8"]
    assert all(m["time_by_operator"] for m in report["models"])
    assert "median_ms" in report["variants"][0]

    assert _script("latency_q1").main([*common, *use_config]) == 0
    timed = json.loads(next(results.glob("*_q1_latency_s0/latency.json")).read_text())["models"]
    assert {"yolo_real_run", "locanet_real_run"} <= {row["name"] for row in timed}
    assert np.isfinite([row["median_ms"] for row in timed]).all()
