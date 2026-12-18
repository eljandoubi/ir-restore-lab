import pytest
import torch
from skimage.metrics import structural_similarity

from ir_restore.metrics import psnr, ssim


def smooth_frames(n=2, size=48, seed=0):
    gen = torch.Generator().manual_seed(seed)
    small = torch.rand((n, 1, 6, 6), generator=gen)
    return torch.nn.functional.interpolate(small, size=(size, size), mode="bicubic")


def test_psnr_hand_values():
    target = torch.full((2, 1, 8, 8), 0.5)
    pred = target.clone()
    pred[0] += 0.1
    pred[1] += 0.01
    assert psnr(pred, target).tolist() == pytest.approx([20.0, 40.0], abs=1e-3)


def test_psnr_of_identical_frames_is_capped():
    frame = torch.rand(1, 1, 8, 8)
    assert psnr(frame, frame).item() == pytest.approx(100.0)


def test_ssim_of_identical_frames_is_one():
    frames = smooth_frames()
    assert ssim(frames, frames).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


def test_ssim_of_constant_frames_is_the_luminance_term():
    a = torch.full((1, 1, 16, 16), 0.2)
    b = torch.full((1, 1, 16, 16), 0.6)
    c1 = 0.01**2
    expected = (2 * 0.2 * 0.6 + c1) / (0.2**2 + 0.6**2 + c1)
    assert ssim(a, b).item() == pytest.approx(expected, abs=1e-4)


def test_ssim_is_symmetric():
    x, y = smooth_frames(n=1, seed=1), smooth_frames(n=1, seed=2)
    assert ssim(x, y).item() == pytest.approx(ssim(y, x).item(), abs=1e-6)


def test_ssim_agrees_with_scikit_image():
    x = smooth_frames(n=2, seed=3)
    y = (
        x + 0.05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(4))
    ).clamp(0, 1)
    ours = ssim(x, y).tolist()
    for i, value in enumerate(ours):
        reference = structural_similarity(
            x[i, 0].numpy(),
            y[i, 0].numpy(),
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        assert value == pytest.approx(reference, abs=1e-4)


def test_ssim_falls_as_the_noise_grows():
    x = smooth_frames(n=1)
    gen = torch.Generator().manual_seed(5)
    noise = torch.randn(x.shape, generator=gen)
    mild = (x + 0.05 * noise).clamp(0, 1)
    strong = (x + 0.2 * noise).clamp(0, 1)
    assert ssim(x, strong).item() < ssim(x, mild).item() < 1.0
