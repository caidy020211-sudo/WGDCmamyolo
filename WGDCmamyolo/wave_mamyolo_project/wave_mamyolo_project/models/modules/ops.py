import math
from typing import Optional

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Standard Conv-BN-Activation block."""
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1,
                 p: Optional[int] = None, g: int = 1, d: int = 1,
                 act: bool = True):
        super().__init__()
        if p is None:
            p = ((k - 1) // 2) * d
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SimpleStem(nn.Module):
    """Two stride-2 3x3 convolutions: HxW -> H/4 x W/4."""
    def __init__(self, c1: int = 3, c2: int = 64):
        super().__init__()
        mid = max(c2 // 2, 16)
        self.stem = nn.Sequential(
            ConvBNAct(c1, mid, k=3, s=2),
            ConvBNAct(mid, c2, k=3, s=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class VisionClueMerge(nn.Module):
    """
    Placeholder for Mamba-YOLO's Vision Clue Merge downsampling.
    Replace this with the official implementation if available.
    """
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.down = ConvBNAct(c1, c2, k=3, s=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class SPPF(nn.Module):
    """YOLO-style SPPF."""
    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        c_ = max(c1 // 2, 8)
        self.cv1 = ConvBNAct(c1, c_, 1, 1)
        self.cv2 = ConvBNAct(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), dim=1))


def make_divisible(x: int, divisor: int = 8) -> int:
    return int(math.ceil(x / divisor) * divisor)
