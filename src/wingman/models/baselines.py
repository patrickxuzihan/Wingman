"""The two published IMRCLab baselines as PyTorch networks, filled with the authors' weights.

Written from the published layer tables. Both return raw maps; :mod:`wingman.baselines`
turns them into detections.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from wingman.weights import read_keras_layers, read_torch_checkpoint


class YoloConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.bn(self.conv(x)))


class YoloHead(nn.Module):
    """One 1x1 convolution per stride: 3 anchors with x, y, w, h, objectness and one class."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchors", torch.zeros(2, 3, 2))
        self.m = nn.ModuleList([nn.Conv2d(c, 18, 1) for c in (256, 512)])


class TinyYolo(nn.Module):
    """YOLOv3-tiny with one class. Layer numbers follow the published table, so the
    parameter names match the checkpoint. Outputs maps at stride 16 and 32."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.ModuleList(
            [
                YoloConv(3, 16, 3), nn.MaxPool2d(2, 2),
                YoloConv(16, 32, 3), nn.MaxPool2d(2, 2),
                YoloConv(32, 64, 3), nn.MaxPool2d(2, 2),
                YoloConv(64, 128, 3), nn.MaxPool2d(2, 2),
                YoloConv(128, 256, 3), nn.MaxPool2d(2, 2),  # layer 8 is reused below
                YoloConv(256, 512, 3), nn.ZeroPad2d((0, 1, 0, 1)), nn.MaxPool2d(2, 1),
                YoloConv(512, 1024, 3),
                YoloConv(1024, 256, 1),
                YoloConv(256, 512, 3),
                YoloConv(256, 128, 1), nn.Upsample(scale_factor=2.0, mode="nearest"),
                nn.Identity(),  # 18: joins layers 17 and 8
                YoloConv(128 + 256, 256, 3),
                YoloHead(),
            ]
        )  # fmt: skip

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        layers = self.model
        for layer in layers[:9]:
            x = layer(x)
        fine = x
        for layer in layers[9:15]:
            x = layer(x)
        up = layers[17](layers[16](x))
        medium = layers[19](torch.cat([up, fine], dim=1))
        head = layers[20].m
        return head[0](medium), head[1](layers[15](x))


def load_tiny_yolo(path: Path) -> TinyYolo:
    """Raises ValueError when the file holds another architecture."""
    checkpoint = read_torch_checkpoint(path)
    tensors = {k: torch.from_numpy(v) for k, v in checkpoint.tensors.items()}
    tensors = {k: v.float() if v.is_floating_point() else v for k, v in tensors.items()}
    model = TinyYolo()
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    if {k: tuple(v.shape) for k, v in tensors.items()} != expected:
        raise ValueError("not a one-class YOLOv3-tiny")
    kinds = {name.rsplit(".", 1)[-1]: kind for name, (kind, _) in checkpoint.modules.items()}
    if kinds.get("act") != "SiLU":
        raise ValueError(f"unexpected activation {kinds.get('act')}")
    for name, (kind, attributes) in checkpoint.modules.items():
        if kind == "BatchNorm2d":
            model.get_submodule(name).eps = float(attributes["eps"])
    model.load_state_dict(tensors)
    return model.eval()


class LocaNet(nn.Module):
    """Four 3x3 convolutions with pooling in between. Output (2, 40, 40): log depth and
    confidence logit."""

    WIDTHS = (1, 8, 16, 32, 64)

    def __init__(self) -> None:
        super().__init__()
        pairs = list(zip(self.WIDTHS[:-1], self.WIDTHS[1:], strict=True))
        self.convs = nn.ModuleList([nn.Conv2d(a, b, 3, padding=1, bias=False) for a, b in pairs])
        self.norms = nn.ModuleList([nn.BatchNorm2d(b, eps=1e-3) for _, b in pairs])
        self.head = nn.Conv2d(self.WIDTHS[-1], 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = F.relu(norm(conv(x)))
        return self.head(x)


def load_locanet(path: Path) -> LocaNet:
    layers = read_keras_layers(path)
    kernels = [layer for layer in layers if "kernel" in layer]
    norms = [layer for layer in layers if "gamma" in layer]
    model = LocaNet()
    if len(kernels) != 5 or len(norms) != 4:
        raise ValueError("not a LocaNet")

    def put(target: Tensor, value: np.ndarray) -> None:
        if tuple(target.shape) != value.shape:
            raise ValueError(f"not a LocaNet: {value.shape} where {tuple(target.shape)} belongs")
        with torch.no_grad():
            target.copy_(torch.from_numpy(np.ascontiguousarray(value)))

    for conv, layer in zip([*model.convs, model.head], kernels, strict=True):
        put(conv.weight, layer["kernel"].transpose(3, 2, 0, 1))  # Keras stores H, W, in, out
    put(model.head.bias, kernels[-1]["bias"])
    for norm, layer in zip(model.norms, norms, strict=True):
        put(norm.weight, layer["gamma"])
        put(norm.bias, layer["beta"])
        put(norm.running_mean, layer["moving_mean"])
        put(norm.running_var, layer["moving_variance"])
    return model.eval()
