import json

import numpy as np
import pytest

from ir_restore.classical import evaluate_classical
from ir_restore.data import fingerprint


def synthetic_frames(n, size, rng):
    """Frames with a vertical ramp and one bright rectangle, and the box of each."""
    frames = np.empty((n, size, size), dtype=np.uint8)
    boxes = np.empty((n, 4), dtype=np.float32)
    ramp = np.linspace(40, 100, size)[:, None]
    for i in range(n):
        w = int(rng.integers(size // 5, size // 3 + 1))
        h = int(rng.integers(size // 3, size // 2 + 1))
        x, y = int(rng.integers(0, size - w)), int(rng.integers(0, size - h))
        frame = np.broadcast_to(ramp, (size, size)).copy()
        frame[y : y + h, x : x + w] = 200
        frames[i] = frame.astype(np.uint8)
        boxes[i] = [x, y, x + w, y + h]
    return frames, boxes


def make_cache_file(path, size=32, pool=12, val=4, test=8, clips=4, seed=0):
    """Write a tiny cache in the layout of `ir-restore-prepare`, one box per frame."""
    rng = np.random.default_rng(seed)
    arrays = {}
    # the names read like those of LLVIP: two scenes in each split, train scenes 1
    # and 2 and test scenes 19 and 20
    first_scene = {"pool": 1, "val": 1, "test": 19}
    for name, count in (("pool", pool), ("val", val), ("test", test)):
        frames, boxes = synthetic_frames(count, size, rng)
        arrays[f"{name}_frames"] = frames
        arrays[f"{name}_names"] = np.array(
            [f"{first_scene[name] + 2 * i // count:02d}{i:04d}" for i in range(count)]
        )
        if name != "val":
            arrays[f"{name}_boxes"] = boxes
            arrays[f"{name}_offsets"] = np.arange(count + 1, dtype=np.int64)
    first, _ = synthetic_frames(clips, size, rng)
    arrays["clip_a"] = first
    arrays["clip_b"] = np.roll(first, 1, axis=2)
    arrays["clip_names"] = np.array(
        [[f"19{i:04d}", f"19{i + 1:04d}"] for i in range(clips)]
    )
    meta = {
        "size": size,
        "settings": {},
        "counts": {"pool": pool, "test": test},
        "fingerprint": fingerprint(arrays),
    }
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    return path


@pytest.fixture
def cache_factory():
    return make_cache_file


@pytest.fixture(scope="session")
def cache_path(tmp_path_factory):
    return make_cache_file(tmp_path_factory.mktemp("cache") / "cache.npz")


@pytest.fixture(scope="session")
def classical_dir(cache_path, tmp_path_factory):
    """Output folder of `ir-restore-classical` on the tiny cache, without LPIPS."""
    out = tmp_path_factory.mktemp("classical")
    evaluate_classical(cache_path, out)
    return out
