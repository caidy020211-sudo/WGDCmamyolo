from typing import Optional

import torch
import torch.nn as nn

from .ops import ConvBNAct
from .dwt import WaveletGuidance


class ConvSelectiveScan2D(nn.Module):
    """
    Runnable fallback for a 2D selective-scan-like core.

    This is NOT a replacement for the real Mamba S6/SS2D core. It is provided so
    the project can run without custom CUDA/Triton dependencies. In Mamba-YOLO,
    replace this with the official SS2D/S6 implementation.
    """
    def __init__(self, dim: int, kernel_size: int = 7):
        super().__init__()
        p = kernel_size // 2
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, kernel_size), padding=(0, p), groups=dim, bias=False)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(kernel_size, 1), padding=(p, 0), groups=dim, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.Sigmoid(),
        )
        self.proj = ConvBNAct(dim, dim, 1, 1)

    def forward(self, x: torch.Tensor, delta_mod: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.dw_h(x) + self.dw_v(x)
        if delta_mod is not None:
            y = y * delta_mod
        y = y * self.gate(x)
        return self.proj(y)


class WGSS2DBlock(nn.Module):
    """
    Wavelet-Guided Selective Scan 2D block.

    Formula:
        x'      = x * (1 + alpha * W_edge)
        Delta'  = Delta * exp(beta * W_edge)

    In this runnable scaffold, Delta modulation is passed as `delta_mod` to the
    fallback scan core. If you plug in a real Mamba-YOLO SS2D core, map
    `delta_mod` to its internal Delta/dt parameterization if exposed.
    """
    def __init__(self, dim: int, mlp_ratio: float = 2.0, use_wavelet: bool = True,
                 shared_mask: bool = True, scan_core: Optional[nn.Module] = None):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.norm1 = nn.BatchNorm2d(dim)
        self.in_proj = ConvBNAct(dim, dim, 1, 1)
        self.wavelet = WaveletGuidance(dim, shared_mask=shared_mask) if use_wavelet else None
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
        self.scan = scan_core if scan_core is not None else ConvSelectiveScan2D(dim)
        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = nn.Sequential(
            ConvBNAct(dim, hidden, 1, 1),
            nn.Conv2d(hidden, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x1 = self.in_proj(self.norm1(x))
        delta_mod = None
        if self.use_wavelet:
            _, _, w_edge = self.wavelet(x1)
            x1 = x1 * (1.0 + self.alpha * w_edge)
            delta_mod = torch.exp(self.beta * w_edge)

        try:
            y = self.scan(x1, delta_mod=delta_mod)
        except TypeError:
            y = self.scan(x1)

        x = identity + y
        x = x + self.mlp(self.norm2(x))
        return x
