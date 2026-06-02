import torch
import torch.nn as nn

from .ops import ConvBNAct
from .pfesa_v2 import PFESAv2


class PAFPNPFESA(nn.Module):
    """
    PAFPN neck with PFESA-v2 inserted at all concat fusion nodes.
    """
    def __init__(self, c3: int, c4: int, c5: int, out_channels: int = 256):
        super().__init__()
        self.lat3 = ConvBNAct(c3, out_channels, 1, 1)
        self.lat4 = ConvBNAct(c4, out_channels, 1, 1)
        self.lat5 = ConvBNAct(c5, out_channels, 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

        self.fuse_td4 = PFESAv2(out_channels * 2, out_channels)
        self.fuse_td3 = PFESAv2(out_channels * 2, out_channels)
        self.down3 = ConvBNAct(out_channels, out_channels, k=3, s=2)
        self.fuse_bu4 = PFESAv2(out_channels * 2, out_channels)
        self.down4 = ConvBNAct(out_channels, out_channels, k=3, s=2)
        self.fuse_bu5 = PFESAv2(out_channels * 2, out_channels)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor):
        c3 = self.lat3(c3)
        c4 = self.lat4(c4)
        c5 = self.lat5(c5)

        td4 = self.fuse_td4(torch.cat([self.up(c5), c4], dim=1))
        p3 = self.fuse_td3(torch.cat([self.up(td4), c3], dim=1))

        p4 = self.fuse_bu4(torch.cat([self.down3(p3), td4], dim=1))
        p5 = self.fuse_bu5(torch.cat([self.down4(p4), c5], dim=1))
        return p3, p4, p5
