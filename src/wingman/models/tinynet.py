"""The small Q1 network and its loss. Output layout is described in :mod:`wingman.q1`."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from wingman.q1_config import LossWeights

REGRESSION_CHANNELS = 3  # offset u, offset v, log distance


class ConvBN(nn.Module):
    """Convolution, batch normalisation, ReLU."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            c_in, c_out, kernel, stride, padding=kernel // 2, groups=groups, bias=False
        )
        self.bn: nn.Module = nn.BatchNorm2d(c_out)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.bn(self.conv(x)))


def separable(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    """Depthwise 3x3 then pointwise 1x1: about 8 times cheaper than a full 3x3."""
    return nn.Sequential(ConvBN(c_in, c_in, 3, stride, groups=c_in), ConvBN(c_in, c_out, 1))


class TinyNet(nn.Module):
    """1x320x320 image -> confidence logits (1, 40, 40) and regression (3, 40, 40).

    ``width`` scales every layer. Features are computed at stride 8 and 16; the stride-16
    branch adds context (a drone at 0.25 m is about 70 px wide) and is added back at stride 8.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        w = width
        self.stem = ConvBN(1, w, 3, stride=2)
        self.to_stride_8 = nn.Sequential(
            separable(w, 2 * w, stride=2),
            separable(2 * w, 2 * w),
            separable(2 * w, 4 * w, stride=2),
            separable(4 * w, 4 * w),
        )
        self.context = nn.Sequential(
            separable(4 * w, 8 * w, stride=2),
            separable(8 * w, 8 * w),
            separable(8 * w, 8 * w),
            ConvBN(8 * w, 4 * w, 1),
        )
        self.merge = separable(4 * w, 4 * w)
        # Two heads, so that int8 does not force logits and distances onto one scale.
        self.confidence = nn.Conv2d(4 * w, 1, 1)
        self.regression = nn.Conv2d(4 * w, REGRESSION_CHANNELS, 1)
        nn.init.constant_(self.confidence.bias, -2.19)  # start at 10% confidence everywhere

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        fine = self.to_stride_8(self.stem(x))
        coarse = F.interpolate(self.context(fine), scale_factor=2.0, mode="nearest")
        features = self.merge(fine + coarse)
        return self.confidence(features), self.regression(features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fused_copy(model: nn.Module) -> nn.Module:
    """CPU copy for export, with every batch normalisation folded into its convolution."""
    model = copy.deepcopy(model).cpu().eval()
    for module in list(model.modules()):
        if isinstance(module, ConvBN):
            module.conv = fuse_conv_bn_eval(module.conv, module.bn)
            module.bn = nn.Identity()
    return model


def q1_loss(
    confidence_logits: Tensor,
    regression: Tensor,
    target_confidence: Tensor,
    target_regression: Tensor,
    mask: Tensor,
    weights: LossWeights,
) -> dict[str, Tensor]:
    """Focal loss on the confidence map, L1 on offset and log distance at drone centres.

    Shapes: logits (N, 1, H, W), regression (N, 3, H, W), target confidence and mask
    (N, H, W). Every term is averaged over the drones in the batch. Cells near a centre
    are penalised less for being confident, following CenterNet.
    """
    logits = confidence_logits[:, 0]
    p = torch.sigmoid(logits)
    hit = -((1 - p) ** 2) * F.logsigmoid(logits)
    miss = -((1 - target_confidence) ** 4) * p**2 * F.logsigmoid(-logits)
    n = mask.sum().clamp(min=1)
    focal = torch.where(mask, hit, miss).sum() / n
    error = (regression - target_regression).abs() * mask[:, None]
    offset = error[:, :2].sum() / n
    distance = error[:, 2].sum() / n
    total = focal + weights.offset_weight * offset + weights.distance_weight * distance
    return {"total": total, "confidence": focal, "offset": offset, "distance": distance}
