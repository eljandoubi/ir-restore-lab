"""Score restorers on the test frames, one degradation family at a time."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ir_restore.classical import classical_restorer
from ir_restore.data import boxes_of, to_tensor
from ir_restore.degrade import FAMILIES, degrade_test_frames, item_seed
from ir_restore.detect import MeanAP50, detect
from ir_restore.metrics import paired_bootstrap, score_frames
from ir_restore.restore import CHUNK_FRAMES, identity_restorer, restore_frames
from ir_restore.stability import clip_flicker, flicker, static_mask

METRICS = ("psnr", "ssim", "lpips")
CONTRAST_METRICS = ("psnr", "lpips")
BOOTSTRAP_RESAMPLES = 1000


def method_label(method: str, k: int | None) -> str:
    """Name used in tables: `flow_8` for the flow model with K = 8, else the method."""
    return f"{method}_{k}" if method == "flow" else method


def score_family(
    restorers: dict,
    cache: dict,
    family: str,
    positions: np.ndarray,
    lpips=None,
    detector=None,
    detect_keys=(),
    device="cpu",
    chunk: int = CHUNK_FRAMES,
) -> tuple[dict, dict]:
    """Per-frame scores of each restorer on a family, and mAP@50 for `detect_keys`."""
    # restorers maps (method, K) to a restorer; all of them see the same degraded
    # frames, and the flow noise of a frame is seeded by its position in the test set
    test_frames = cache["test_frames"]
    parts = {key: [] for key in restorers}
    meters = {key: MeanAP50() for key in detect_keys} if detector is not None else {}
    for start in range(0, len(positions), chunk):
        index = positions[start : start + chunk]
        clean = to_tensor(test_frames[index])
        degraded = degrade_test_frames(clean, family, indices=index)
        seeds = [item_seed(family, int(j), "noise") for j in index]
        for key, restorer in restorers.items():
            restored = restore_frames(restorer, degraded, seeds)
            parts[key].append(score_frames(clean, restored, lpips))
            if key in meters:
                boxes = [boxes_of(cache, "test", int(j)) for j in index]
                meters[key].add(detect(detector, restored, device), boxes)
    scores = {
        key: {m: np.concatenate([p[m] for p in pieces]) for m in pieces[0]}
        for key, pieces in parts.items()
    }
    return scores, {key: meter.compute() for key, meter in meters.items()}


def score_rows(scores: dict, family: str) -> list[dict]:
    """Rows of mean scores, with the keys of the rows of ir-restore-classical."""
    return [
        {"method": method, "K": k, "family": family, "n_frames": len(per_frame["psnr"])}
        | {name: round(float(values.mean()), 5) for name, values in per_frame.items()}
        for (method, k), per_frame in scores.items()
    ]


def mean_over_families(rows: list[dict]) -> list[dict]:
    """Rows for the family "all": the mean of each metric over a method's families."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["K"]].append(row)
    return [
        {"method": method, "K": k, "family": "all", "n_frames": group[0]["n_frames"]}
        | {
            name: round(float(np.mean([row[name] for row in group])), 5)
            for name in METRICS
            if name in group[0]
        }
        for (method, k), group in groups.items()
    ]


def load_classical(results_dir, positions: np.ndarray) -> tuple[list[dict], dict]:
    """Rows and per-frame scores of ir-restore-classical for these test positions."""
    folder = Path(results_dir)
    rows = json.loads((folder / "classical_rows.json").read_text())["rows"]
    frames = json.loads((folder / "classical_frames.json").read_text())
    if frames["positions"] != positions.tolist():
        raise ValueError(
            "classical_frames.json was made for other test frames: run "
            "ir-restore-classical with the same --limit-frames"
        )
    per_frame = {
        family: {name: np.asarray(values) for name, values in scores.items()}
        for family, scores in frames["frames"].items()
    }
    return rows, per_frame


def contrast_rows(
    per_frame: dict, k: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0
) -> list[dict]:
    """Paired bootstrap of flow_K minus unet_l1 and of unet_l1 minus classical."""
    # per_frame[method, K][family][metric] holds per-frame scores; the family "all"
    # averages the five families of each frame before the frames are resampled
    flow, unet, classical = ("flow", k), ("unet_l1", None), ("classical", None)
    rows = []
    for first, second in ((flow, unet), (unet, classical)):
        name = f"{method_label(*first)} - {method_label(*second)}"
        for metric in CONTRAST_METRICS:
            groups = {
                family: (per_frame[first][family], per_frame[second][family])
                for family in FAMILIES
            }
            if any(metric not in a or metric not in b for a, b in groups.values()):
                continue
            pairs = {f: (a[metric], b[metric]) for f, (a, b) in groups.items()}
            pairs["all"] = tuple(
                np.mean([pairs[f][side] for f in FAMILIES], axis=0) for side in (0, 1)
            )
            for family, (a, b) in pairs.items():
                mean, low, high = paired_bootstrap(a, b, resamples, seed)
                rows.append(
                    {
                        "contrast": name,
                        "metric": metric,
                        "family": family,
                        "mean": round(mean, 5),
                        "low": round(low, 5),
                        "high": round(high, 5),
                    }
                )
    return rows


def detection_rows(detections: dict, family: str, n_frames: int) -> list[dict]:
    """Rows with the mAP@50 and recall of each restorer on one family."""
    return [
        {"method": method, "K": k, "family": family, "n_frames": n_frames} | scores
        for (method, k), scores in detections.items()
    ]


def stability_rows(
    clean_a: torch.Tensor,
    clean_b: torch.Tensor,
    family: str,
    restorers: dict,
    pipeline: str,
    k: int,
) -> list[dict]:
    """Flicker of the clean pair, degraded frames, classical, unet_l1 and flow_K."""
    unet, flow = restorers["unet_l1", None], restorers["flow", k]
    classical = classical_restorer(pipeline)
    values = [
        ("clean", None, flicker(clean_a, clean_b, static_mask(clean_a, clean_b))),
        ("degraded", None, clip_flicker(identity_restorer(), clean_a, clean_b, family)),
        ("classical", None, clip_flicker(classical, clean_a, clean_b, family)),
        ("unet_l1", None, clip_flicker(unet, clean_a, clean_b, family)),
        ("flow_independent", k, clip_flicker(flow, clean_a, clean_b, family)),
        (
            "flow_shared",
            k,
            clip_flicker(flow, clean_a, clean_b, family, same_noise=True),
        ),
    ]
    return [
        {"method": method, "K": steps, "family": family, "n_pairs": len(clean_a)}
        | {"flicker": round(value, 5)}
        for method, steps, value in values
    ]
