"""A small time-conditioned U-Net and the flow matching pieces built on it."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding (B, dim) of times t in [0, 1], scaled by 1000."""
    half = dim // 2
    exponent = torch.arange(half, dtype=torch.float32, device=t.device) / half
    freqs = torch.exp(-math.log(10000.0) * exponent)
    angles = 1000.0 * t.float()[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    """Two 3 x 3 convolutions with GroupNorm and a time-driven scale and shift."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, 2 * out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.conv2(F.silu(h)) + self.skip(x)


class UNet(nn.Module):
    """Residual U-Net with a time input; its last layer starts at zero."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base: int = 32,
        mults: tuple[int, ...] = (1, 2, 4),
        blocks: int = 2,
        groups: int = 8,
    ):
        super().__init__()
        self.base = base
        time_dim = 4 * base
        self.time_mlp = nn.Sequential(
            nn.Linear(base, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        self.stem = nn.Conv2d(in_channels, base, 3, padding=1)
        widths = [base * m for m in mults]

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skip_channels = []
        channels = base
        for level, width in enumerate(widths):
            level_blocks = nn.ModuleList()
            for _ in range(blocks):
                level_blocks.append(ResBlock(channels, width, time_dim, groups))
                channels = width
                skip_channels.append(channels)
            self.down.append(level_blocks)
            if level < len(widths) - 1:
                self.downsample.append(nn.Conv2d(channels, channels, 3, 2, 1))
        self.mid = ResBlock(channels, channels, time_dim, groups)

        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level in reversed(range(len(widths))):
            level_blocks = nn.ModuleList()
            for _ in range(blocks):
                joined = channels + skip_channels.pop()
                level_blocks.append(ResBlock(joined, widths[level], time_dim, groups))
                channels = widths[level]
            self.up.append(level_blocks)
            if level > 0:
                self.upsample.append(nn.Conv2d(channels, channels, 3, padding=1))
        self.out_norm = nn.GroupNorm(groups, channels)
        self.out_conv = nn.Conv2d(channels, out_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        factor = 2 ** len(self.downsample)
        if x.shape[-2] % factor or x.shape[-1] % factor:
            raise ValueError(f"frame sides must be multiples of {factor}")
        emb = self.time_mlp(time_embedding(t, self.base))
        h = self.stem(x)
        skips = []
        for level, level_blocks in enumerate(self.down):
            for block in level_blocks:
                h = block(h, emb)
                skips.append(h)
            if level < len(self.downsample):
                h = self.downsample[level](h)
        h = self.mid(h, emb)
        for level, level_blocks in enumerate(self.up):
            for block in level_blocks:
                h = block(torch.cat([h, skips.pop()], dim=1), emb)
            if level < len(self.upsample):
                h = self.upsample[level](F.interpolate(h, scale_factor=2.0))
        return self.out_conv(F.silu(self.out_norm(h)))


def build_model(kind: str, base: int = 32) -> UNet:
    """U-Net for `regression` (one input channel) or `flow` (state and condition)."""
    return UNet(in_channels={"regression": 1, "flow": 2}[kind], base=base)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
