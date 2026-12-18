"""Stability of restored frames from one frame to the next on a fixed camera."""

from collections.abc import Sequence

import torch

from ir_restore.degrade import degrade_test_frames, gaussian_blur, item_seed
from ir_restore.restore import Restorer, restore_frames


def static_mask(
    clean_a: torch.Tensor,
    clean_b: torch.Tensor,
    sigma: float = 2.0,
    threshold: float = 0.03,
) -> torch.Tensor:
    """Pixels where the blurred clean frames differ by less than `threshold`."""
    blurred = gaussian_blur(clean_a, sigma) - gaussian_blur(clean_b, sigma)
    return blurred.abs() < threshold


def flicker(out_a: torch.Tensor, out_b: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean absolute difference of two outputs over the static pixels, nan if none."""
    count = mask.sum().item()
    if count == 0:
        return float("nan")
    return ((out_b - out_a).abs().double() * mask).sum().item() / count


def clip_flicker(
    restorer: Restorer,
    clean_a: torch.Tensor,
    clean_b: torch.Tensor,
    family: str,
    same_noise: bool = False,
    batch_size: int = 32,
) -> float:
    """Degrade each frame of a pair on its own, restore both and measure the flicker."""
    count = len(clean_a)
    degraded_a = degrade_test_frames(clean_a, family, stream="clip_a")
    degraded_b = degrade_test_frames(clean_b, family, stream="clip_b")
    seeds_a = [item_seed(family, i, "clip_noise_a") for i in range(count)]
    seeds_b: Sequence[int] = seeds_a
    if not same_noise:
        seeds_b = [item_seed(family, i, "clip_noise_b") for i in range(count)]
    out_a = restore_frames(restorer, degraded_a, seeds_a, batch_size)
    out_b = restore_frames(restorer, degraded_b, seeds_b, batch_size)
    return flicker(out_a, out_b, static_mask(clean_a, clean_b))
