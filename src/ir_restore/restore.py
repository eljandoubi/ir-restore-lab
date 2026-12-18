"""Restorers: callables that turn degraded frames into restored frames."""

from collections.abc import Callable, Sequence

import torch

from ir_restore.models import restore_flow, restore_regression

# restorer(degraded (B, 1, H, W) in [0, 1], one seed per item) -> restored, same shape.
Restorer = Callable[[torch.Tensor, Sequence[int]], torch.Tensor]

# test frames that are degraded, restored and scored together to bound memory
CHUNK_FRAMES = 100


def restore_frames(
    restorer: Restorer,
    degraded: torch.Tensor,
    seeds: Sequence[int],
    batch_size: int = 32,
) -> torch.Tensor:
    """Run a restorer over (n, 1, H, W) frames in batches; the result is on the CPU."""
    parts = [
        restorer(
            degraded[start : start + batch_size], seeds[start : start + batch_size]
        )
        for start in range(0, len(degraded), batch_size)
    ]
    return torch.cat(parts).cpu()


def identity_restorer() -> Restorer:
    """Restorer that returns the degraded frames, the floor of every comparison."""

    def restore(degraded: torch.Tensor, seeds: Sequence[int] | None = None):
        return degraded.cpu()

    return restore


def unet_restorer(model: torch.nn.Module) -> Restorer:
    """Restorer for the residual regression U-Net, on the device of the model."""
    model.eval()
    device = next(model.parameters()).device

    @torch.no_grad()
    def restore(degraded: torch.Tensor, seeds: Sequence[int] | None = None):
        restored = restore_regression(model, degraded.to(device) * 2 - 1)
        return ((restored + 1) / 2).cpu()

    return restore


def flow_restorer(model: torch.nn.Module, steps: int) -> Restorer:
    """Restorer that samples with `steps` Euler steps, noise seeded per item."""
    model.eval()
    device = next(model.parameters()).device

    @torch.no_grad()
    def restore(degraded: torch.Tensor, seeds: Sequence[int]):
        restored = restore_flow(model, degraded.to(device) * 2 - 1, seeds, steps)
        return ((restored + 1) / 2).cpu()

    return restore
