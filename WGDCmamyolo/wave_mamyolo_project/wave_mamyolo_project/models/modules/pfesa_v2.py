import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import ConvBNAct


class ScharrEdgeExtractor(nn.Module):
    """Fixed depthwise Scharr edge extractor."""
    def __init__(self, channels: int):
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0],
                           [-10.0, 0.0, 10.0],
                           [-3.0, 0.0, 3.0]]) / 32.0
        ky = torch.tensor([[-3.0, -10.0, -3.0],
                           [0.0, 0.0, 0.0],
                           [3.0, 10.0, 3.0]]) / 32.0
        self.channels = channels
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1), persistent=False)
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(channels, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.kx, padding=1, groups=self.channels)
        gy = F.conv2d(x, self.ky, padding=1, groups=self.channels)
        return gx.abs() + gy.abs()


class DCTChannelAttention(nn.Module):
    """
    Lightweight DCT-based frequency attention.
    """
    def __init__(self, channels: int, pool_size: int = 8, low_size: int = 4, reduction: int = 16):
        super().__init__()
        assert 1 <= low_size <= pool_size
        self.pool_size = pool_size
        self.low_size = low_size
        dct = self._build_dct_matrix(pool_size)
        self.register_buffer("dct", dct, persistent=False)
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    @staticmethod
    def _build_dct_matrix(n: int) -> torch.Tensor:
        mat = torch.zeros(n, n)
        for k in range(n):
            for i in range(n):
                alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
                mat[k, i] = alpha * math.cos(math.pi * (i + 0.5) * k / n)
        return mat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        p = F.adaptive_avg_pool2d(x, (self.pool_size, self.pool_size))
        coeff = torch.einsum("ui,bcij,vj->bcuv", self.dct, p, self.dct)
        low = coeff[:, :, :self.low_size, :self.low_size].mean(dim=(-1, -2))
        attn = self.mlp(low).view(b, c, 1, 1)
        return attn


class PFESAv2(nn.Module):
    """
    Progressive Frequency-Edge Selective Attention.
    """
    def __init__(self, in_channels: int, out_channels: int,
                 pool_size: int = 8, low_size: int = 4, reduction: int = 16):
        super().__init__()
        self.pre = ConvBNAct(in_channels, out_channels, k=3, s=1)
        c = out_channels
        hidden = max(c // reduction, 8)

        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1, bias=True),
            nn.Sigmoid(),
        )
        self.scharr = ScharrEdgeExtractor(c)
        self.beta = nn.Parameter(torch.zeros(1))
        self.spatial_refine = nn.Sequential(
            ConvBNAct(c, c, k=3, s=1),
            ConvBNAct(c, c, k=3, s=1, d=2),
        )

        self.freq_attn = DCTChannelAttention(c, pool_size=pool_size, low_size=low_size, reduction=reduction)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(c, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2 * c, bias=True),
        )
        self.final_proj = ConvBNAct(c, c, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.pre(x)

        g_s = self.cross_gate(f)
        e_s = self.scharr(f)
        f_e = f + self.beta * g_s * e_s
        f_spatial = self.spatial_refine(f_e)

        a_freq = self.freq_attn(f)
        f_freq = f * a_freq

        z = F.adaptive_avg_pool2d(f_spatial + f_freq, 1).flatten(1)
        w = self.fuse_mlp(z).view(x.shape[0], 2, f.shape[1], 1, 1)
        w = torch.softmax(w, dim=1)
        fused = w[:, 0] * f_spatial + w[:, 1] * f_freq
        return self.final_proj(fused)
