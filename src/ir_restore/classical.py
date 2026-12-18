"""Classical restoration filters, collected in a bank, and a per-family choice."""

from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from scipy import ndimage
from skimage.restoration import denoise_tv_chambolle

from ir_restore.metrics import psnr

Pipeline = Callable[[np.ndarray], np.ndarray]


def destripe(x: np.ndarray, sigma: float = 16.0) -> np.ndarray:
    """Subtract the high-pass part of the per-column median profile of a frame."""
    profile = np.median(x, axis=0)
    high = profile - ndimage.gaussian_filter1d(profile, sigma, mode="reflect")
    return x - high[None, :]


def unsharp(x: np.ndarray, amount: float, sigma: float = 1.0) -> np.ndarray:
    """Add `amount` times the detail removed by a Gaussian blur of `sigma`."""
    return x + amount * (x - ndimage.gaussian_filter(x, sigma))


def tv(x: np.ndarray, weight: float) -> np.ndarray:
    """Total variation denoising (Chambolle)."""
    return denoise_tv_chambolle(x, weight=weight)


def _build_bank() -> dict[str, Pipeline]:
    bank: dict[str, Pipeline] = {"identity": lambda x: x}
    for sigma in (0.7, 1.0, 1.5):
        bank[f"gaussian_{sigma}"] = partial(ndimage.gaussian_filter, sigma=sigma)
    for size in (3, 5):
        bank[f"median_{size}"] = partial(ndimage.median_filter, size=size)
    for weight in (0.05, 0.1, 0.2):
        bank[f"tv_{weight}"] = partial(tv, weight=weight)
    bank["destripe"] = destripe
    bank["destripe_tv_0.1"] = lambda x: tv(destripe(x), 0.1)
    for amount in (0.5, 1.0, 1.5):
        bank[f"unsharp_{amount}"] = partial(unsharp, amount=amount)
    bank["tv_0.05_unsharp_1.0"] = lambda x: unsharp(tv(x, 0.05), 1.0)
    return bank


BANK = _build_bank()


def apply_pipeline(pipeline: Pipeline, frames: np.ndarray) -> np.ndarray:
    """Run a pipeline on every frame of (n, H, W) and clip to [0, 1]."""
    out = np.stack([pipeline(frame) for frame in frames]).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def select_pipeline(
    degraded: np.ndarray, clean: np.ndarray, bank: dict[str, Pipeline] | None = None
) -> tuple[str, dict[str, float]]:
    """Name of the best pipeline by mean PSNR on (n, H, W) frames, and every score."""
    bank = BANK if bank is None else bank
    reference = torch.from_numpy(clean).unsqueeze(1)
    scores = {}
    for name, pipeline in bank.items():
        restored = torch.from_numpy(apply_pipeline(pipeline, degraded)).unsqueeze(1)
        scores[name] = psnr(restored, reference).mean().item()
    return max(scores, key=scores.get), scores


def classical_restorer(name: str, bank: dict[str, Pipeline] | None = None):
    """Restorer that applies the named pipeline to every frame, ignoring the seeds."""
    pipeline = (BANK if bank is None else bank)[name]

    def restore(degraded: torch.Tensor, seeds=None) -> torch.Tensor:
        frames = degraded[:, 0].cpu().numpy()
        return torch.from_numpy(apply_pipeline(pipeline, frames)).unsqueeze(1)

    return restore
