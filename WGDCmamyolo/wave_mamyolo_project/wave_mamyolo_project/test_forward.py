import torch
from models.wave_mamyolo import WaveMamYOLO


def main():
    # Tiny smoke test for CPU. Use larger widths/depths in real training.
    model = WaveMamYOLO(
        num_classes=10,
        widths=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        neck_channels=32,
    )
    model.eval()

    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        outputs = model(x)

    for i, out in enumerate(outputs):
        print(
            f"scale {i}: "
            f"cls {tuple(out['cls'].shape)}, "
            f"box {tuple(out['box'].shape)}, "
            f"obj {tuple(out['obj'].shape)}"
        )


if __name__ == "__main__":
    main()
