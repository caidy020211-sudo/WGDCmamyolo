# Wave-MamYOLO / WG-PF-MamYOLO

Compact PyTorch implementation scaffold for the improved architecture:

- **WG-SS2D**: Wavelet-guided selective scan block for backbone feature extraction.
- **PFESA-v2**: Progressive Frequency-Edge Selective Attention for PAFPN fusion nodes.
- **WaveMamYOLO**: runnable detector skeleton showing how to replace Mamba-YOLO's old modules.

> Important: `ConvSelectiveScan2D` is a runnable fallback scan core used to verify tensor shapes.
> For real Mamba-YOLO, replace it with the official SS2D/S6 implementation and keep the
> wavelet-guidance modulation wrapper.

## Quick test

```bash
pip install torch
python test_forward.py
```

## Replacement logic

Original Mamba-YOLO:

```text
ODSSBlock in backbone             -> WGSS2DBlock
Conv/C2f after PAFPN concatenation -> PFESAv2
```

Recommended insertion:

- L1: `WGSS2DBlock(use_wavelet=False)` or a lite version.
- L2/L3: full `WGSS2DBlock`.
- L4: full or lite depending on latency.
- Neck: PFESA-v2 at concat fusion nodes, especially P3/P4.
