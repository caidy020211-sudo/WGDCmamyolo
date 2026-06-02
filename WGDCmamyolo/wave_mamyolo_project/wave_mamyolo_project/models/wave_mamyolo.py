from typing import List

import torch
import torch.nn as nn

from .modules.ops import ConvBNAct, SimpleStem, VisionClueMerge, SPPF
from .modules.wg_ss2d import WGSS2DBlock
from .modules.neck import PAFPNPFESA


class WGSS2DStage(nn.Module):
    def __init__(self, channels: int, depth: int, use_wavelet: bool = True):
        super().__init__()
        self.blocks = nn.Sequential(*[
            WGSS2DBlock(channels, use_wavelet=use_wavelet)
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class WGSS2DBackbone(nn.Module):
    """
    Mamba-YOLO-style backbone with ODSSBlock replaced by WGSS2DBlock.
    """
    def __init__(self, in_channels: int = 3, widths=(64, 128, 256, 512),
                 depths=(3, 6, 6, 3), l1_wavelet: bool = False):
        super().__init__()
        c1, c2, c3, c4 = widths
        d1, d2, d3, d4 = depths
        self.stem = SimpleStem(in_channels, c1)
        self.stage1 = WGSS2DStage(c1, d1, use_wavelet=l1_wavelet)
        self.merge2 = VisionClueMerge(c1, c2)
        self.stage2 = WGSS2DStage(c2, d2, use_wavelet=True)
        self.merge3 = VisionClueMerge(c2, c3)
        self.stage3 = WGSS2DStage(c3, d3, use_wavelet=True)
        self.merge4 = VisionClueMerge(c3, c4)
        self.stage4 = WGSS2DStage(c4, d4, use_wavelet=True)
        self.sppf = SPPF(c4, c4)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.merge2(x)
        c3 = self.stage2(x)
        x = self.merge3(c3)
        c4 = self.stage3(x)
        x = self.merge4(c4)
        c5 = self.stage4(x)
        c5 = self.sppf(c5)
        return c3, c4, c5


class DecoupledDetectHead(nn.Module):
    """
    Minimal decoupled detection head.
    Training requires your YOLO assigner and loss pipeline.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.cls_tower = nn.Sequential(
            ConvBNAct(in_channels, in_channels, 3, 1),
            ConvBNAct(in_channels, in_channels, 3, 1),
        )
        self.reg_tower = nn.Sequential(
            ConvBNAct(in_channels, in_channels, 3, 1),
            ConvBNAct(in_channels, in_channels, 3, 1),
        )
        self.cls_pred = nn.Conv2d(in_channels, num_classes, 1)
        self.box_pred = nn.Conv2d(in_channels, 4, 1)
        self.obj_pred = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x: torch.Tensor):
        cls_feat = self.cls_tower(x)
        reg_feat = self.reg_tower(x)
        return {
            "cls": self.cls_pred(cls_feat),
            "box": self.box_pred(reg_feat),
            "obj": self.obj_pred(reg_feat),
        }


class WaveMamYOLO(nn.Module):
    """
    Full improved architecture:
    SimpleStem -> WG-SS2D Backbone -> PAFPN+PFESA-v2 -> Decoupled Head
    """
    def __init__(self, num_classes: int = 80, in_channels: int = 3,
                 widths=(64, 128, 256, 512), depths=(3, 6, 6, 3),
                 neck_channels: int = 256):
        super().__init__()
        self.backbone = WGSS2DBackbone(in_channels=in_channels, widths=widths, depths=depths)
        self.neck = PAFPNPFESA(c3=widths[1], c4=widths[2], c5=widths[3], out_channels=neck_channels)
        self.heads = nn.ModuleList([
            DecoupledDetectHead(neck_channels, num_classes),
            DecoupledDetectHead(neck_channels, num_classes),
            DecoupledDetectHead(neck_channels, num_classes),
        ])

    def forward(self, x: torch.Tensor) -> List[dict]:
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        return [head(feat) for head, feat in zip(self.heads, (p3, p4, p5))]
