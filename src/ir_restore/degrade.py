"""Seeded, parametric degradations of single-channel frames in [0, 1]."""

import math

import torch
import torch.nn.functional as F

FAMILIES = ("noise", "stripe", "blur", "lowres", "mixed")
STREAMS = {
    "degrade": 0,
    "noise": 1,
    "clip_a": 2,
    "clip_b": 3,
    "clip_noise_a": 4,
    "clip_noise_b": 5,
    "val": 6,
}

TEST_SEVERITY = {
    "noise": {"sigma": 0.08},
    "stripe": {"offset": 0.06, "sigma": 0.01},
    "blur": {"blur": 2.0, "sigma": 0.01},
    "lowres": {"factor": 4, "sigma": 0.01},
    "mixed": {"blur": 1.5, "offset": 0.03, "sigma": 0.06},
}

# Uniform ranges for training; parameters not listed keep their test value.
TRAIN_RANGE = {
    "noise": {"sigma": (0.03, 0.12)},
    "stripe": {"offset": (0.02, 0.08)},
    "blur": {"blur": (1.0, 3.0)},
    "lowres": {},
    "mixed": {"blur": (1.0, 2.0), "offset": (0.02, 0.04), "sigma": (0.04, 0.08)},
}
LOWRES_FACTORS = (2, 3, 4)


def item_seed(family: str, index: int, stream: str = "degrade") -> int:
    """Seed of the generator for frame `index` of `family` in a named stream."""
    return (FAMILIES.index(family) * 1_000_003 + index) * 8 + STREAMS[stream]


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur (B, C, H, W) frames with a Gaussian of `sigma` pixels, reflect padding."""
    radius = math.ceil(3 * sigma)
    taps = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-(taps**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, horizontal, groups=channels)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, vertical, groups=channels)


def downsample_area(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Average (B, C, H, W) frames over cells of `factor` pixels, sizes rounded up."""
    size = (math.ceil(x.shape[-2] / factor), math.ceil(x.shape[-1] / factor))
    return F.interpolate(x, size=size, mode="area")


def _randn(shape: tuple[int, ...], gen: torch.Generator, device) -> torch.Tensor:
    return torch.randn(shape, generator=gen).to(device)


def apply_degradation(
    x: torch.Tensor, params: dict[str, float], gen: torch.Generator
) -> torch.Tensor:
    """Degrade one frame (1, H, W): lowres, blur, column offsets, noise, clip."""
    out = x.unsqueeze(0)
    if "factor" in params:
        low = downsample_area(out, params["factor"])
        out = F.interpolate(
            low, size=out.shape[-2:], mode="bicubic", align_corners=False
        )
    if "blur" in params:
        out = gaussian_blur(out, params["blur"])
    if "offset" in params:
        offsets = _randn((1, 1, 1, out.shape[-1]), gen, out.device)
        out = out + params["offset"] * offsets
    if "sigma" in params:
        out = out + params["sigma"] * _randn(tuple(out.shape), gen, out.device)
    return out.squeeze(0).clamp(0, 1)


def sample_params(family: str, gen: torch.Generator) -> dict[str, float]:
    """Draw the severity of one training item of `family`."""
    params = dict(TEST_SEVERITY[family])
    for key, (low, high) in TRAIN_RANGE[family].items():
        params[key] = low + (high - low) * torch.rand((), generator=gen).item()
    if family == "lowres":
        pick = int(torch.randint(len(LOWRES_FACTORS), (), generator=gen))
        params["factor"] = LOWRES_FACTORS[pick]
    return params


def draw_family(gen: torch.Generator) -> str:
    """Pick a family uniformly."""
    return FAMILIES[int(torch.randint(len(FAMILIES), (), generator=gen))]


def degrade_test_frames(
    frames: torch.Tensor, family: str, indices=None, stream: str = "degrade"
) -> torch.Tensor:
    """Degrade (n, 1, H, W) frames at test severity, frame i seeded by indices[i]."""
    if indices is None:
        indices = range(len(frames))
    out = []
    for frame, index in zip(frames, indices, strict=True):
        gen = torch.Generator().manual_seed(item_seed(family, int(index), stream))
        out.append(apply_degradation(frame, TEST_SEVERITY[family], gen))
    return torch.stack(out)


def degrade_training_batch(clean: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Degrade a (B, 1, H, W) batch; every item gets its own family and severity."""
    out = []
    for frame in clean:
        family = draw_family(gen)
        out.append(apply_degradation(frame, sample_params(family, gen), gen))
    return torch.stack(out)
