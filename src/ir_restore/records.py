"""Files that describe a run: weights with settings, loss summaries, code version."""

import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

LIBRARIES = (
    "torch",
    "torchvision",
    "torchmetrics",
    "lpips",
    "faster-coco-eval",
    "numpy",
    "scipy",
    "scikit-image",
    "pillow",
)


def environment() -> dict:
    """Python and library versions, and the GPU when there is one."""
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    found = {"python": platform.python_version(), "libraries": versions}
    if torch.cuda.is_available():
        found["gpu"] = torch.cuda.get_device_name(0)
        found["cuda"] = torch.version.cuda
    return found


def code_version(folder=None) -> str | None:
    """Commit hash of the source tree ("+dirty" if edited), or None without git."""
    forced = os.environ.get("IR_RESTORE_COMMIT")
    if forced:
        return forced
    folder = Path(__file__).resolve().parent if folder is None else folder

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=folder, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        edited = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("+dirty" if edited else "")


def loss_summary(losses: list[float]) -> dict[str, float]:
    """First loss, last loss and the mean of the last 100 losses of a training run."""
    return {
        "first": round(float(losses[0]), 5),
        "last": round(float(losses[-1]), 5),
        "mean_last_100": round(float(np.mean(losses[-100:])), 5),
    }


def _replace_atomically(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    write(partial)
    os.replace(partial, path)


def write_json(path, data) -> None:
    """Write a JSON file so that a stopped run never leaves a half-written one."""
    _replace_atomically(
        Path(path), lambda partial: partial.write_text(json.dumps(data, indent=1))
    )


def save_weights(model: torch.nn.Module, path, meta: dict) -> None:
    """Write the state dict of `model` and a dict of plain settings to one file."""
    payload = {"state_dict": model.state_dict(), "meta": meta}
    _replace_atomically(Path(path), lambda partial: torch.save(payload, partial))


def load_weights(path) -> tuple[dict, dict]:
    """State dict and settings from a `save_weights` file, tensors on the CPU."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload["state_dict"], payload["meta"]


def same_settings(old: dict, new: dict) -> bool:
    """Whether two settings agree on everything except the code version."""

    def plain(settings: dict) -> dict:
        return {
            key: value
            for key, value in json.loads(json.dumps(settings)).items()
            if key != "commit"
        }

    return plain(old) == plain(new)
