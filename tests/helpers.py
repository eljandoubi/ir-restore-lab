import json

import torch
from torch import nn

from ir_restore.degrade import FAMILIES


class BrightBox(nn.Module):
    """Stand-in detector: the bounding box of the bright pixels of each image."""

    def forward(self, images):
        assert not self.training
        found = []
        for image in images:
            assert image.shape[0] == 3
            ys, xs = torch.nonzero(image[0] > 0.5, as_tuple=True)
            if len(ys) == 0:
                found.append(pred([], []))
                continue
            corners = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            found.append(
                {
                    "boxes": torch.stack(corners).float()[None],
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([1]),
                }
            )
        return found


def pred(boxes, scores):
    """Detector output for one image with the given (m, 4) boxes and m scores."""
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "labels": torch.ones(len(scores), dtype=torch.int64),
    }


METHODS = [
    ("degraded", None),
    ("classical", None),
    ("unet_l1", None),
    ("flow", 1),
    ("flow", 8),
]
BASE_PSNR = dict(zip(METHODS, (20.0, 22.0, 24.0, 24.5, 23.0), strict=True))
DETECTED = {("unet_l1", None): 0.60, ("flow", 1): 0.55, ("flow", 8): 0.70}
STABILITY = {
    ("clean", None): 0.02,
    ("degraded", None): 0.09,
    ("classical", None): 0.05,
    ("unet_l1", None): 0.04,
    ("flow_independent", 8): 0.06,
    ("flow_shared", 8): 0.03,
}


def settings(n, seed):
    return {
        "n_train": n,
        "seed": seed,
        "steps": 3,
        "ks": [1, 8],
        "quick": False,
        "batch_size": 16,
        "crop": 128,
        "base": 32,
        "limit_frames": None,
    }


def image_rows(n, seed):
    rows = []
    for family in (*FAMILIES, "all"):
        for method, k in METHODS:
            # PSNR of N = 100 is 0.5 dB above N = 10, and each seed adds 1 dB
            psnr = BASE_PSNR[method, k] + (0.5 if n == 100 else 0.0) + seed
            rows.append(
                {"n_train": n, "seed": seed, "method": method, "K": k}
                | {"family": family, "n_frames": 8, "psnr": psnr}
                | {"ssim": 0.5 + 0.01 * seed}
            )
    return rows


def contrast_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "contrast": "flow_8 - unet_l1"}
        | {"metric": "psnr", "family": family, "scenes": 8, "mean": 1.0 + 0.1 * seed}
        | {"low": 0.5 + 0.1 * seed, "high": 1.5 + 0.1 * seed}
        for family in (*FAMILIES, "all")
    ]


def detection_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "method": method, "K": k, "family": family}
        | {"n_frames": 8, "map50": value + 0.02 * seed, "recall": 0.9}
        for family in FAMILIES
        for (method, k), value in DETECTED.items()
    ]


def stability_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "method": method, "K": k, "family": family}
        | {"n_pairs": 4, "static_share": 0.8, "flicker": value + 0.001 * seed}
        for family in FAMILIES
        for (method, k), value in STABILITY.items()
    ]


DETECTOR = {
    "clean": {"n_frames": 8, "map50": 0.9, "recall": 0.95},
    "rows": [
        {"method": method, "K": None, "family": family, "n_frames": 8}
        | {"map50": 0.895 if (method, family) == ("degraded", "stripe") else value}
        for family in FAMILIES
        for method, value in (("degraded", 0.5), ("classical", 0.6))
    ],
}
COST = {
    "settings": {"device": "cpu", "frame_size": 256, "batch": 16},
    "rows": [
        {"method": "unet_l1", "K": None, "device": "cuda"}
        | {"parameters": 2809537, "ms_per_frame": 3.25},
        {"method": "flow", "K": 8, "device": "cuda"}
        | {"parameters": 2809825, "ms_per_frame": 26.0},
        {"method": "classical", "K": None, "family": "noise", "pipeline": "tv_0.1"}
        | {"device": "cpu", "parameters": None, "ms_per_frame": 4.9},
    ],
}


def write_results(folder):
    """A results folder with hand-set numbers: N in 10 and 100, seeds 0, 1 and 2."""
    (folder / "runs").mkdir()
    for n in (10, 100):
        for seed in (0, 1, 2):
            run = {
                "settings": settings(n, seed),
                "rows": image_rows(n, seed),
                "contrasts": contrast_rows(n, seed),
                "detection": detection_rows(n, seed) if n == 100 else [],
                "stability": stability_rows(n, seed) if n == 100 else [],
            }
            (folder / "runs" / f"N{n}_s{seed}.json").write_text(json.dumps(run))
    (folder / "detector.json").write_text(json.dumps(DETECTOR))
    (folder / "cost.json").write_text(json.dumps(COST))
    return folder
