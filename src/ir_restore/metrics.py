"""Image metrics on frames in [0, 1]."""

import torch
import torch.nn.functional as F

SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PSNR in dB of every frame of two (B, 1, H, W) batches, capped at 100 dB."""
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gaussian_window(size: int, sigma: float, like: torch.Tensor) -> torch.Tensor:
    taps = torch.arange(size, dtype=like.dtype, device=like.device) - (size - 1) / 2
    kernel = torch.exp(-(taps**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return (kernel[:, None] * kernel[None, :]).view(1, 1, size, size)


def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of each frame: Gaussian window 11 x 11, sigma 1.5, valid region."""
    window = _gaussian_window(11, 1.5, pred)

    def smooth(z: torch.Tensor) -> torch.Tensor:
        return F.conv2d(z, window)

    mean_x, mean_y = smooth(pred), smooth(target)
    var_x = smooth(pred * pred) - mean_x**2
    var_y = smooth(target * target) - mean_y**2
    covariance = smooth(pred * target) - mean_x * mean_y
    numerator = (2 * mean_x * mean_y + SSIM_C1) * (2 * covariance + SSIM_C2)
    denominator = (mean_x**2 + mean_y**2 + SSIM_C1) * (var_x + var_y + SSIM_C2)
    return (numerator / denominator).flatten(1).mean(dim=1)
