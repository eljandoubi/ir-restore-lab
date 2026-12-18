"""Score restorers on the test frames, one degradation family at a time."""

from collections import defaultdict

import numpy as np

from ir_restore.data import boxes_of, to_tensor
from ir_restore.degrade import degrade_test_frames, item_seed
from ir_restore.detect import MeanAP50, detect
from ir_restore.metrics import score_frames
from ir_restore.restore import CHUNK_FRAMES, restore_frames

METRICS = ("psnr", "ssim", "lpips")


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
