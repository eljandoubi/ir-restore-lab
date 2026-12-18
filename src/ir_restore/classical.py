"""Classical restoration filters, collected in a bank, and a per-family choice."""

import argparse
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from skimage.restoration import denoise_tv_chambolle

from ir_restore.data import cache_fingerprint, load_cache, select_indices, to_tensor
from ir_restore.degrade import FAMILIES, TEST_SEVERITY, degrade_test_frames
from ir_restore.metrics import Lpips, psnr, score_frames
from ir_restore.restore import restore_frames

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


def evaluate_classical(
    cache_path,
    out_dir,
    limit: int | None = None,
    lpips: Lpips | None = None,
    chunk: int = 100,
) -> dict:
    """Pick a pipeline per family on validation frames and score it on test frames."""
    cache = load_cache(cache_path, ["val_frames", "test_frames"])
    val = to_tensor(cache["val_frames"])
    test_frames = cache["test_frames"]
    positions = select_indices(len(test_frames), limit or len(test_frames))
    choice, rows, per_frame = {}, [], {}
    for family in FAMILIES:
        degraded_val = degrade_test_frames(val, family, stream="val")
        name, val_scores = select_pipeline(
            degraded_val[:, 0].numpy(), val[:, 0].numpy()
        )
        choice[family] = {
            "pipeline": name,
            "val_psnr": {key: round(value, 4) for key, value in val_scores.items()},
        }
        restorer = classical_restorer(name)
        parts = {"degraded": [], "classical": []}
        for start in range(0, len(positions), chunk):
            index = positions[start : start + chunk]
            clean = to_tensor(test_frames[index])
            degraded = degrade_test_frames(clean, family, indices=index)
            restored = restore_frames(restorer, degraded, [0] * len(index))
            parts["degraded"].append(score_frames(clean, degraded, lpips))
            parts["classical"].append(score_frames(clean, restored, lpips))
        for method, chunks in parts.items():
            scores = {m: np.concatenate([c[m] for c in chunks]) for m in chunks[0]}
            means = {m: round(float(v.mean()), 5) for m, v in scores.items()}
            rows.append(
                {"method": method, "K": None, "family": family}
                | {"n_frames": len(positions)}
                | means
            )
            if method == "classical":
                per_frame[family] = {
                    m: np.round(v, 4).tolist() for m, v in scores.items()
                }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selection = {
        "severity": TEST_SEVERITY,
        "validation_frames": len(val),
        "cache": cache_fingerprint(cache),
        "choice": choice,
    }
    (out / "classical_choice.json").write_text(json.dumps(selection, indent=1))
    table = {
        "n_frames": len(positions),
        "cache": selection["cache"],
        "rows": rows,
    }
    (out / "classical_rows.json").write_text(json.dumps(table, indent=1))
    frames = {
        "positions": positions.tolist(),
        "cache": selection["cache"],
        "frames": per_frame,
    }
    (out / "classical_frames.json").write_text(
        json.dumps(frames, separators=(",", ":"))
    )
    return {"choice": choice, "rows": rows}


def load_choice(path, cache_id: str) -> dict:
    """Pipeline of each family from classical_choice.json, made from this cache."""
    selection = json.loads(Path(path).read_text())
    if selection.get("cache") != cache_id:
        raise ValueError(
            f"{path} was made from another cache: run ir-restore-classical "
            "again on this cache"
        )
    return selection["choice"]


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-classical: choose the filter per family and score it."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-classical",
        description="Choose a classical filter per degradation family on validation "
        "frames and score it on test frames.",
    )
    parser.add_argument("--cache", default="data/llvip256.npz")
    parser.add_argument("--out", default="results")
    parser.add_argument(
        "--limit",
        "--limit-frames",
        dest="limit",
        type=int,
        help="score this many test frames",
    )
    parser.add_argument("--no-lpips", action="store_true", help="skip LPIPS")
    parser.add_argument("--device", default="cpu", help="device of the LPIPS network")
    args = parser.parse_args(argv)
    lpips = None if args.no_lpips else Lpips(device=args.device)
    try:
        result = evaluate_classical(args.cache, args.out, args.limit, lpips)
    except FileNotFoundError:
        print(f"error: no cache at {args.cache}, run ir-restore-prepare first")
        return 1
    except ValueError as error:
        print(f"error: {error}")
        return 1
    for family, entry in result["choice"].items():
        print(f"{family}: {entry['pipeline']}")
    print(
        f"wrote classical_choice.json, classical_rows.json and "
        f"classical_frames.json to {args.out}"
    )
    return 0
