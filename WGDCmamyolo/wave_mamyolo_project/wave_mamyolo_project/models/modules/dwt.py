from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedHaarDWT2D(nn.Module):
    """
    Fixed 2D Haar DWT implemented as depthwise stride-2 convolution.

    Convention:
    - LL: low-frequency approximation
    - LH: vertical-edge cue, high variation along width
    - HL: horizontal-edge cue, high variation along height
    - HH: diagonal/fine detail
    """
    def __init__(self, channels: int):
        super().__init__()
        ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) / 2.0
        lh = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) / 2.0
        hl = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) / 2.0
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2.0
        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        weight = filt.repeat(channels, 1, 1, 1)
        self.channels = channels
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
        y = F.conv2d(x, self.weight, stride=2, padding=0, groups=c)
        y = y.view(b, c, 4, y.shape[-2], y.shape[-1])
        ll, lh, hl, hh = y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]
        return ll, lh, hl, hh


class WaveletGuidance(nn.Module):
    """
    Generates directional edge masks from DWT high-frequency sub-bands.
    Masks are lightweight priors and are upsampled to the original HxW.
    """
    def __init__(self, channels: int, shared_mask: bool = True):
        super().__init__()
        self.dwt = FixedHaarDWT2D(channels)
        mask_c = 1 if shared_mask else channels
        self.lh_to_wver = nn.Sequential(nn.Conv2d(channels, mask_c, 1, bias=True), nn.Sigmoid())
        self.hl_to_whor = nn.Sequential(nn.Conv2d(channels, mask_c, 1, bias=True), nn.Sigmoid())
        self.shared_mask = shared_mask

    def forward(self, x: torch.Tensor):
        _, lh, hl, _ = self.dwt(x)
        w_ver = self.lh_to_wver(lh)
        w_hor = self.hl_to_whor(hl)
        w_ver = F.interpolate(w_ver, size=x.shape[-2:], mode="bilinear", align_corners=False)
        w_hor = F.interpolate(w_hor, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if self.shared_mask:
            w_ver = w_ver.expand(-1, x.shape[1], -1, -1)
            w_hor = w_hor.expand(-1, x.shape[1], -1, -1)
        w_edge = 0.5 * (w_ver + w_hor)
        return w_ver, w_hor, w_edge
