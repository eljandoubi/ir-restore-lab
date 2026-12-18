import numpy as np
import torch

from ir_restore.data import to_tensor
from ir_restore.degrade import degrade_test_frames
from ir_restore.metrics import psnr
from ir_restore.models import UNet
from ir_restore.restore import restore_frames, unet_restorer
from ir_restore.train import train


def test_a_trained_regressor_beats_the_degraded_input():
    rng = np.random.default_rng(0)
    small = torch.from_numpy(rng.random((12, 1, 5, 5)).astype(np.float32))
    smooth = torch.nn.functional.interpolate(small, size=(32, 32), mode="bicubic")
    frames = (smooth[:, 0].clamp(0, 1) * 255).round().to(torch.uint8)
    torch.manual_seed(0)
    model = UNet(in_channels=1, base=16)
    train(
        "regression", frames[:8], steps=100, batch_size=8, crop=32, lr=1e-3, model=model
    )

    clean = to_tensor(frames[8:].numpy())
    degraded = degrade_test_frames(clean, "noise")
    restored = restore_frames(unet_restorer(model), degraded, [0] * len(clean))
    assert psnr(restored, clean).mean() > psnr(degraded, clean).mean() + 3.0
