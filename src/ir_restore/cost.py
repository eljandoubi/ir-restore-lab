"""Parameters and milliseconds per frame of each method on the device that runs it."""

import time

import numpy as np
import torch

from ir_restore.classical import classical_restorer
from ir_restore.degrade import FAMILIES, degrade_test_frames
from ir_restore.models import count_parameters
from ir_restore.restore import flow_restorer, unet_restorer

REPEATS = 20
WARMUP = 3


def median_seconds(call, repeats: int = REPEATS, warmup: int = WARMUP) -> float:
    """Median duration of `repeats` calls that follow `warmup` calls."""
    for _ in range(warmup):
        call()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def cost_settings(
    device, clean: torch.Tensor, base: int, ks, pipelines=None, cache=None
) -> dict:
    """What a cost file depends on: device, frame size, batch, width, steps, inputs."""
    settings = {
        "device": str(device),
        "frame_size": int(clean.shape[-1]),
        "batch": len(clean),
        "base": base,
        "ks": list(ks),
        "repeats": REPEATS,
        "warmup": WARMUP,
    }
    # the classical rows name a pipeline for each family, chosen on one cache
    if pipelines is not None:
        settings["pipelines"] = dict(pipelines)
    if cache is not None:
        settings["cache"] = cache
    return settings


def measure_cost(models: dict, choice: dict, clean: torch.Tensor, settings: dict):
    """Parameters and ms per frame of unet_l1, each flow_K and each classical filter."""
    # the learned models run on the device of their weights and the classical filters
    # on the CPU; a call restores one batch and includes the copy back to the CPU
    seeds = list(range(len(clean)))
    where = settings["device"]
    noisy = degrade_test_frames(clean, "noise")

    def row(method, k, restorer, frames, device, parameters, **more):
        def call():
            return restorer(frames, seeds)

        seconds = median_seconds(call, settings["repeats"], settings["warmup"])
        return (
            {"method": method, "K": k}
            | more
            | {"device": device, "parameters": parameters}
            | {"ms_per_frame": round(1000 * seconds / len(frames), 3)}
        )

    regression, flow = models["regression"], models["flow"]
    rows = [
        row(
            "unet_l1",
            None,
            unet_restorer(regression),
            noisy,
            where,
            count_parameters(regression),
        )
    ]
    for k in settings["ks"]:
        restorer = flow_restorer(flow, k)
        rows.append(row("flow", k, restorer, noisy, where, count_parameters(flow)))
    for family in FAMILIES:
        pipeline = choice[family]["pipeline"]
        restorer = classical_restorer(pipeline)
        degraded = degrade_test_frames(clean, family)
        rows.append(
            row("classical", None, restorer, degraded, "cpu", None, family=family)
            | {"pipeline": pipeline}
        )
    return {"settings": settings | {"torch": torch.__version__}, "rows": rows}
