"""Image metrics on frames in [0, 1], and a paired bootstrap over frames."""

import warnings
from pathlib import Path

import numpy as np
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


class Lpips:
    """LPIPS (AlexNet) between single-channel frames in [0, 1], built on first use."""

    def __init__(self, device="cpu", pretrained_backbone: bool = True):
        self.device = device
        self.pretrained_backbone = pretrained_backbone
        self._net = None

    def _build(self):
        import lpips

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            net = lpips.LPIPS(
                net="alex",
                pretrained=False,
                pnet_rand=not self.pretrained_backbone,
                verbose=False,
            )
        weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
        # A 6 KB file of linear-layer tensors in the legacy format, which
        # torch.load refuses with weights_only=True.
        state = torch.load(weights, map_location="cpu", weights_only=False)
        if net.load_state_dict(state, strict=False).unexpected_keys:
            raise RuntimeError(f"unexpected tensors in {weights}")
        return net.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """LPIPS of every frame of two (B, 1, H, W) batches."""
        if self._net is None:
            self._net = self._build()
        a = pred.to(self.device).repeat(1, 3, 1, 1) * 2 - 1
        b = target.to(self.device).repeat(1, 3, 1, 1) * 2 - 1
        return self._net(a, b).flatten().cpu()


def score_frames(
    clean: torch.Tensor,
    restored: torch.Tensor,
    lpips: Lpips | None = None,
    batch_size: int = 50,
) -> dict[str, np.ndarray]:
    """Per-frame PSNR and SSIM, and LPIPS when `lpips` is given."""
    scores: dict[str, list[torch.Tensor]] = {"psnr": [], "ssim": []}
    if lpips is not None:
        scores["lpips"] = []
    for start in range(0, len(clean), batch_size):
        reference = clean[start : start + batch_size]
        output = restored[start : start + batch_size]
        scores["psnr"].append(psnr(output, reference))
        scores["ssim"].append(ssim(output, reference))
        if lpips is not None:
            scores["lpips"].append(lpips(output, reference))
    return {name: torch.cat(parts).numpy() for name, parts in scores.items()}


def paired_bootstrap(
    a, b, n_resamples: int = 1000, seed: int = 0, level: float = 0.95, groups=None
) -> tuple[float, float, float]:
    """Mean of a - b and a percentile interval over resampled frames or groups."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if groups is None:
        picks = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
        means = diff[picks].mean(axis=1)
    else:
        # whole groups are drawn with replacement, so frames of one scene stay together
        labels = np.unique(np.asarray(groups), return_inverse=True)[1].ravel()
        if len(labels) != len(diff):
            raise ValueError("groups needs one label for each frame")
        sums = np.bincount(labels, weights=diff)
        sizes = np.bincount(labels).astype(np.float64)
        picks = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
        means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(diff.mean()), float(low), float(high)
