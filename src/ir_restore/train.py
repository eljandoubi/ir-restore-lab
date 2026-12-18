"""Training loop shared by the regression U-Net and the flow matching model."""

import math

import numpy as np
import torch

from ir_restore.degrade import degrade_training_batch
from ir_restore.models import build_model, flow_loss, regression_loss

KINDS = ("regression", "flow")
# Seed offset of the generator that draws the flow noise and times. The crops and
# the degradations come from another generator, so both kinds see the same batches.
NOISE_SEED_OFFSET = 1_000_003


def default_device() -> str:
    """Device name for torch: cuda when a GPU is visible, else cpu."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(
    frames: torch.Tensor, gen: torch.Generator, batch_size: int = 16, crop: int = 128
) -> torch.Tensor:
    """Random crops, half of them mirrored, as (B, 1, crop, crop) in [0, 1]."""
    count, height, width = frames.shape
    if crop > min(height, width):
        raise ValueError(f"crop {crop} is larger than the {height} x {width} frames")
    picks = torch.randint(count, (batch_size,), generator=gen).tolist()
    tops = torch.randint(height - crop + 1, (batch_size,), generator=gen).tolist()
    lefts = torch.randint(width - crop + 1, (batch_size,), generator=gen).tolist()
    flips = (torch.rand(batch_size, generator=gen) < 0.5).tolist()
    patches = []
    for pick, top, left, flip in zip(picks, tops, lefts, flips, strict=True):
        patch = frames[pick, top : top + crop, left : left + crop]
        patches.append(patch.flip(-1) if flip else patch)
    return torch.stack(patches).unsqueeze(1).float() / 255


def cosine_factor(step: int, steps: int, final: float = 0.1) -> float:
    """Learning rate factor: 1 at the start, cosine decay to `final` at the end."""
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * step / steps))


def train(
    kind: str,
    frames,
    steps: int = 3000,
    batch_size: int = 16,
    crop: int = 128,
    lr: float = 3e-4,
    seed: int = 0,
    device="cpu",
    model: torch.nn.Module | None = None,
) -> tuple[torch.nn.Module, list[float]]:
    """Train on clean (n, H, W) uint8 frames; returns the model and per-step losses."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    device = torch.device(device)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator().manual_seed(seed + NOISE_SEED_OFFSET)
    model = (build_model(kind) if model is None else model).to(device)
    frames = torch.as_tensor(np.asarray(frames)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_factor(step, steps)
    )
    half_precision = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half_precision)

    losses = []
    model.train()
    for _ in range(steps):
        clean01 = make_batch(frames, gen, batch_size, crop)
        degraded = degrade_training_batch(clean01, gen) * 2 - 1
        clean = clean01 * 2 - 1
        with torch.autocast(device.type, dtype=torch.float16, enabled=half_precision):
            if kind == "regression":
                loss = regression_loss(model, degraded, clean)
            else:
                loss = flow_loss(model, degraded, clean, noise_gen)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(loss.detach())
    model.eval()
    history = torch.stack(losses)
    if not torch.isfinite(history).all():
        raise RuntimeError("the training loss became NaN or infinite")
    return model, history.tolist()
