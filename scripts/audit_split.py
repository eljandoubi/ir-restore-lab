"""Print the scenes of each split of an LLVIP archive and check a cache against them."""

import argparse
import hashlib
from collections import Counter
from collections.abc import Iterable

from ir_restore.data import Archive, find_frames, load_cache, parse_name


def scene_counts(stems: Iterable[str]) -> dict[str, int]:
    """Number of frames of each scene, by the two digit scene number."""
    parsed = (parse_name(str(stem)) for stem in stems)
    counts = Counter(f"{item[0]:02d}" for item in parsed if item)
    return dict(sorted(counts.items()))


def digests(frames) -> list[str]:
    """One SHA-256 digest per frame of an (n, H, W) array."""
    return [hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames]


def main(argv: list[str] | None = None) -> int:
    """Print the counts; the exit status is 1 when a split shares a scene or a frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="zip file or folder")
    parser.add_argument("--cache", required=True, help="npz file of ir-restore-prepare")
    args = parser.parse_args(argv)
    with Archive(args.source) as archive:
        frames = find_frames(archive.names)
    scenes = {split: scene_counts(frames[split]) for split in frames}
    for split, counts in scenes.items():
        size = f"{len(frames[split])} frames in {len(counts)} scenes"
        print(f"archive {split}: {size} {counts}")
    shared_scenes = sorted(set(scenes["train"]) & set(scenes["test"]))
    shared_names = sorted(set(frames["train"]) & set(frames["test"]))
    print(f"scenes in both splits: {shared_scenes}")
    print(f"names in both splits: {len(shared_names)}")
    cache = load_cache(args.cache)
    found = {key: digests(cache[f"{key}_frames"]) for key in ("pool", "val", "test")}
    clips = digests(cache["clip_a"]) + digests(cache["clip_b"])
    for key, values in found.items():
        print(f"cache {key}: {len(values)} frames, {len(set(values))} pixel sets")
        names = scene_counts(map(str, cache[f"{key}_names"]))
        print(f"cache {key} scenes: {names}")
    shared_pixels = 0
    for first, second in (("pool", "test"), ("val", "test"), ("pool", "val")):
        same = len(set(found[first]) & set(found[second]))
        shared_pixels += same
        print(f"cache {first} and {second}: {same} frames with the same pixels")
    for key in ("pool", "val"):
        same = len(set(found[key]) & set(clips))
        shared_pixels += same
        print(f"cache {key} and the clip frames: {same} frames with the same pixels")
    return int(bool(shared_scenes or shared_names or shared_pixels))


if __name__ == "__main__":
    raise SystemExit(main())
