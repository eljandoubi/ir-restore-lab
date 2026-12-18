"""LLVIP infrared frames and pedestrian boxes: name rules, readers and the cache."""

import argparse
import hashlib
import io
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SPLITS = ("train", "test")
_IMAGE = r"[^/]+\.(?:jpe?g|png|bmp)"
# original archive: infrared/<split>/<file>; prepared folder: <split>/thermal/<file>
_RAW_FRAME = re.compile(
    rf"(?:^|/)infrared/(?P<split>train|test)/(?P<file>{_IMAGE})$", re.I
)
_PREPARED_FRAME = re.compile(
    rf"(?:^|/)(?P<split>train|test)/thermal/(?P<file>{_IMAGE})$", re.I
)
_ANNOTATION = re.compile(
    r"(?:^|/)[^/]*annotation[^/]*/(?:[^/]+/)*(?P<stem>[^/]+)\.xml$", re.I
)
_FRAME_NAME = re.compile(r"(\d{2})(\d{4})")


def _is_junk(name: str) -> bool:
    return (
        name.startswith("__MACOSX/")
        or "/__MACOSX/" in name
        or posixpath.basename(name).startswith("._")
    )


def parse_name(stem: str) -> tuple[int, int] | None:
    """Scene (first two digits) and frame number (last four) of a six-digit name."""
    match = _FRAME_NAME.fullmatch(stem)
    return (int(match[1]), int(match[2])) if match else None


def scenes_of(names: Iterable[str]) -> list[int] | None:
    """Scene of each name, or None when a name does not have six digits."""
    parsed = [parse_name(str(name)) for name in names]
    return None if any(item is None for item in parsed) else [s for s, _ in parsed]


def clip_pairs(names: Iterable[str]) -> list[tuple[str, str]]:
    """Adjacent names of one scene whose frame numbers differ by exactly one."""
    ordered = sorted(name for name in names if parse_name(name) is not None)
    pairs = []
    for first, second in pairwise(ordered):
        (scene_a, frame_a), (scene_b, frame_b) = parse_name(first), parse_name(second)
        if scene_a == scene_b and frame_b - frame_a == 1:
            pairs.append((first, second))
    return pairs


def select_indices(n: int, count: int) -> np.ndarray:
    """`count` evenly spaced positions of range(n), or all of them if count >= n."""
    if count >= n:
        return np.arange(n)
    return np.round(np.linspace(0, n - 1, count)).astype(int)


def draw_training_frames(
    pool_frames: np.ndarray, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Positions and frames of `n` pool frames drawn without replacement by `seed`."""
    if n > len(pool_frames):
        raise ValueError(f"cannot draw {n} frames from a pool of {len(pool_frames)}")
    positions = np.random.default_rng(seed).choice(len(pool_frames), n, replace=False)
    return positions, pool_frames[positions]


def plan_splits(
    train: Iterable[str],
    test: Iterable[str],
    pool_stride: int = 6,
    val_modulus: int = 60,
    val_residue: int = 3,
    test_count: int = 1000,
    clip_count: int = 300,
) -> dict[str, list]:
    """Names of the pool, validation, test and clip sets, from sorted split names."""
    train, test = sorted(train), sorted(test)
    pool = train[::pool_stride]
    val = [name for i, name in enumerate(train) if i % val_modulus == val_residue]
    if set(pool) & set(val):
        raise ValueError("the pool and the validation frames must not overlap")
    pairs = clip_pairs(test)
    return {
        "pool": pool,
        "val": val,
        "test": [test[i] for i in select_indices(len(test), test_count)],
        "clips": [pairs[i] for i in select_indices(len(pairs), clip_count)],
    }


def find_frames(names: Iterable[str]) -> dict[str, dict[str, str]]:
    """Infrared frames per split as {stem: member name}; the original layout wins."""
    names = [name for name in names if not _is_junk(name)]
    found: dict[str, dict[str, str]] = {split: {} for split in SPLITS}
    for pattern in (_RAW_FRAME, _PREPARED_FRAME):
        for name in names:
            match = pattern.search(name)
            if match:
                stem = posixpath.splitext(match["file"])[0]
                found[match["split"].lower()].setdefault(stem, name)
    return found


def find_annotations(names: Iterable[str]) -> dict[str, list[str]]:
    """VOC files under any folder whose name contains "annotation", by frame stem."""
    found: dict[str, list[str]] = {}
    for name in names:
        match = None if _is_junk(name) else _ANNOTATION.search(name)
        if match:
            found.setdefault(match["stem"], []).append(name)
    return found


def choose_annotation(members: list[str], split: str) -> str:
    """The member under a folder of the split when there are several, else the first."""
    for member in sorted(members):
        if f"/{split}/" in f"/{member.lower()}":
            return member
    return sorted(members)[0]


def read_voc(data: bytes) -> tuple[np.ndarray, tuple[int, int]]:
    """Boxes (n, 4) as xmin, ymin, xmax, ymax and the (width, height) of a VOC file."""
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("a DTD is not expected in an annotation file")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise ValueError(f"not an XML file: {error}") from error

    def number(node: ET.Element | None, tag: str) -> float:
        text = None if node is None else node.findtext(tag)
        if text is None:
            raise ValueError(f"no <{tag}> element")
        return float(text)

    size = root.find("size")
    width, height = int(number(size, "width")), int(number(size, "height"))
    rows = []
    for node in root.iter("object"):
        box = node.find("bndbox")
        rows.append([number(box, tag) for tag in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(rows, dtype=np.float32).reshape(-1, 4), (width, height)


def scale_boxes(
    boxes: np.ndarray, source: tuple[int, int], size: int, min_side: float = 1.0
) -> np.ndarray:
    """Rescale boxes to size x size frames, clip them and drop thin ones."""
    width, height = source
    factor = np.array([size / width, size / height] * 2, dtype=np.float32)
    scaled = np.clip(boxes * factor, 0, size).astype(np.float32)
    keep = ((scaled[:, 2] - scaled[:, 0]) >= min_side) & (
        (scaled[:, 3] - scaled[:, 1]) >= min_side
    )
    return scaled[keep]


class Archive:
    """Read-only access to the members of a zip file or of a folder."""

    def __init__(self, path):
        self.path = Path(path)
        self._zip = None
        if self.path.is_dir():
            self.names = sorted(
                p.relative_to(self.path).as_posix()
                for p in self.path.rglob("*")
                if p.is_file()
            )
        elif self.path.is_file() and zipfile.is_zipfile(self.path):
            self._zip = zipfile.ZipFile(self.path)
            self.names = sorted(
                info.filename for info in self._zip.infolist() if not info.is_dir()
            )
        else:
            raise ValueError(f"{path} is neither a folder nor a zip file")

    def read(self, name: str) -> bytes:
        """Bytes of one member."""
        if self._zip is not None:
            return self._zip.read(name)
        return (self.path / name).read_bytes()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def __enter__(self) -> "Archive":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def read_frame(data: bytes, size: int = 256) -> np.ndarray:
    """Decode to grey, resize to size x size by area averaging, return uint8."""
    with Image.open(io.BytesIO(data)) as image:
        grey = np.asarray(image.convert("L"), dtype=np.float32)
    frame = torch.from_numpy(grey)[None, None]
    small = F.interpolate(frame, size=(size, size), mode="area")
    return small[0, 0].round().clamp(0, 255).to(torch.uint8).numpy()


def to_tensor(frames: np.ndarray) -> torch.Tensor:
    """uint8 frames (n, H, W) as a float32 batch (n, 1, H, W) in [0, 1]."""
    return torch.from_numpy(frames).float().div(255).unsqueeze(1)


def survey(archive: Archive, allow_missing: bool = False, **settings) -> dict:
    """What the archive holds, the planned sets and the problems that stop a build."""
    frames = find_frames(archive.names)
    annotations = find_annotations(archive.names)
    problems = [
        f"no infrared {split} frames: expected infrared/{split}/<name>.jpg "
        f"or {split}/thermal/<name>.jpg"
        for split in SPLITS
        if not frames[split]
    ]
    if not annotations:
        problems.append(
            "no annotation files: expected .xml files under a folder "
            "whose name contains 'annotation'"
        )
    shared = sorted(set(frames["train"]) & set(frames["test"]))
    if shared:
        problems.append(
            f"{len(shared)} frame names are in both train and test, "
            f"for example {shared[0]}"
        )
    info = {
        "frames": frames,
        "annotations": annotations,
        "counts": {
            "train": len(frames["train"]),
            "test": len(frames["test"]),
            "annotation_files": len(annotations),
        },
        "planned": {},
        "plan": None,
        "problems": problems,
        "warnings": [],
    }
    if problems:
        return info
    info["plan"] = plan_splits(frames["train"], frames["test"], **settings)
    info["planned"] = {name: len(names) for name, names in info["plan"].items()}
    scenes = {
        split: {scene for scene, _ in filter(None, map(parse_name, frames[split]))}
        for split in SPLITS
    }
    if scenes["train"] & scenes["test"]:
        both = ", ".join(f"{s:02d}" for s in sorted(scenes["train"] & scenes["test"]))
        info["warnings"].append(
            f"scenes {both} have frames in both train and test, "
            "so the test frames are not all from unseen scenes"
        )
    for name in ("pool", "test"):
        missing = [stem for stem in info["plan"][name] if stem not in annotations]
        if not missing:
            continue
        text = f"{len(missing)} {name} frames have no annotation file"
        if allow_missing:
            info["warnings"].append(text + " and get no boxes")
        else:
            info["problems"].append(
                text + "; --allow-missing-annotations treats them as frames "
                "without a pedestrian"
            )
    return info


def _read_frames(archive: Archive, members: list[str], size: int) -> np.ndarray:
    frames = np.empty((len(members), size, size), dtype=np.uint8)
    for i, member in enumerate(members):
        try:
            frames[i] = read_frame(archive.read(member), size)
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read {member}: {error}") from error
    return frames


def _read_boxes(
    archive: Archive,
    stems: list[str],
    split: str,
    annotations: dict[str, list[str]],
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    pieces = []
    for stem in stems:
        members = annotations.get(stem)
        if members:
            boxes, source = read_voc(archive.read(choose_annotation(members, split)))
            pieces.append(scale_boxes(boxes, source, size))
        else:
            pieces.append(np.zeros((0, 4), dtype=np.float32))
    offsets = np.cumsum([0] + [len(piece) for piece in pieces]).astype(np.int64)
    return np.concatenate(pieces or [np.zeros((0, 4), np.float32)]), offsets


def fingerprint(arrays: dict[str, np.ndarray]) -> str:
    """Short digest of the names, types, shapes and bytes of the arrays of a cache."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        if key != "meta_json":
            value = np.ascontiguousarray(arrays[key])
            digest.update(f"{key}|{value.dtype}|{value.shape}|".encode())
            digest.update(value.tobytes())
    return digest.hexdigest()[:16]


def cache_fingerprint(cache: dict) -> str:
    """Fingerprint stored in a loaded cache; an older cache has to be written again."""
    value = cache["meta"].get("fingerprint")
    if not value:
        raise ValueError(
            "the cache has no fingerprint: write it again with ir-restore-prepare"
        )
    return value


def _identical_to_test(arrays: dict[str, np.ndarray]) -> int:
    """Number of pool and validation frames equal pixel for pixel to a test frame."""

    def digest(frame: np.ndarray) -> bytes:
        return hashlib.sha256(frame.tobytes()).digest()

    # the clip frames are test frames too, and most of them are not in the test set
    test = {
        digest(frame)
        for key in ("test_frames", "clip_a", "clip_b")
        for frame in arrays[key]
    }
    return sum(
        digest(frame) in test
        for key in ("pool_frames", "val_frames")
        for frame in arrays[key]
    )


def build_cache(
    source,
    output,
    size: int = 256,
    dry_run: bool = False,
    allow_missing_annotations: bool = False,
    **settings,
) -> dict:
    """Write the npz cache of resized frames and boxes; returns the survey."""
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("the output file must end in .npz")
    with Archive(source) as archive:
        info = survey(archive, allow_missing_annotations, **settings)
        if dry_run or info["problems"]:
            return info
        frames, annotations, plan = info["frames"], info["annotations"], info["plan"]
        pool_stems, val_stems, test_stems = plan["pool"], plan["val"], plan["test"]
        arrays: dict[str, np.ndarray] = {}
        for name, stems, split in (
            ("pool", pool_stems, "train"),
            ("val", val_stems, "train"),
            ("test", test_stems, "test"),
        ):
            members = [frames[split][stem] for stem in stems]
            arrays[f"{name}_frames"] = _read_frames(archive, members, size)
            arrays[f"{name}_names"] = np.array(stems, dtype="U")
            if name != "val":
                boxes, offsets = _read_boxes(archive, stems, split, annotations, size)
                arrays[f"{name}_boxes"] = boxes
                arrays[f"{name}_offsets"] = offsets
        for side, index in (("a", 0), ("b", 1)):
            members = [frames["test"][pair[index]] for pair in plan["clips"]]
            arrays[f"clip_{side}"] = _read_frames(archive, members, size)
        arrays["clip_names"] = np.array(plan["clips"], dtype="U").reshape(-1, 2)
        identical = _identical_to_test(arrays)
        if identical:
            raise ValueError(
                f"{identical} pool or validation frames are pixel for pixel "
                "identical to a test frame"
            )
        meta = {
            "size": size,
            "settings": settings,
            "allow_missing_annotations": allow_missing_annotations,
            "counts": info["counts"],
            "planned": info["planned"],
            "fingerprint": fingerprint(arrays),
        }
        arrays["meta_json"] = np.array(json.dumps(meta))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return info


def load_cache(path, keys=None) -> dict:
    """Arrays of a cache file by name (all when keys is None), plus the decoded meta."""
    with np.load(path, allow_pickle=False) as stored:
        cache = {key: stored[key] for key in (stored.files if keys is None else keys)}
        cache["meta"] = json.loads(str(stored["meta_json"]))
        recorded = cache["meta"].get("fingerprint")
        if recorded:
            # the digest covers every array, so the ones that were not asked for
            # are read here and then dropped
            arrays = {
                key: cache[key] if key in cache else stored[key]
                for key in stored.files
                if key != "meta_json"
            }
            if fingerprint(arrays) != recorded:
                raise ValueError(
                    f"{path} does not match its fingerprint: "
                    "write it again with ir-restore-prepare"
                )
    return cache


def boxes_of(cache: dict, split: str, index: int) -> np.ndarray:
    """Boxes (k, 4) of frame `index` of the "pool" or "test" set."""
    offsets = cache[f"{split}_offsets"]
    return cache[f"{split}_boxes"][offsets[index] : offsets[index + 1]]


def _describe(info: dict) -> list[str]:
    counts = info["counts"]
    lines = [
        f"infrared frames: train {counts['train']}, test {counts['test']}",
        f"annotation files: {counts['annotation_files']}",
    ]
    if info["plan"] is not None:
        planned = ", ".join(f"{name} {size}" for name, size in info["planned"].items())
        lines.append(f"planned sets: {planned}")
    lines += [f"warning: {text}" for text in info["warnings"]]
    lines += [f"problem: {text}" for text in info["problems"]]
    return lines


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-prepare: write the cache or print counts with --dry-run."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-prepare",
        description="Write the npz cache of resized infrared frames and boxes.",
    )
    parser.add_argument("--source", required=True, help="zip file or folder")
    parser.add_argument("--output", default="data/llvip256.npz")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--pool-stride", type=int, default=6)
    parser.add_argument("--val-modulus", type=int, default=60)
    parser.add_argument("--val-residue", type=int, default=3)
    parser.add_argument("--test-count", type=int, default=1000)
    parser.add_argument("--clip-count", type=int, default=300)
    parser.add_argument(
        "--allow-missing-annotations",
        action="store_true",
        help="count a frame without an annotation file as a frame without boxes",
    )
    parser.add_argument("--dry-run", action="store_true", help="print counts only")
    args = parser.parse_args(argv)
    settings = {
        "pool_stride": args.pool_stride,
        "val_modulus": args.val_modulus,
        "val_residue": args.val_residue,
        "test_count": args.test_count,
        "clip_count": args.clip_count,
    }
    try:
        info = build_cache(
            args.source,
            args.output,
            args.size,
            dry_run=args.dry_run,
            allow_missing_annotations=args.allow_missing_annotations,
            **settings,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("\n".join(_describe(info)))
    if info["problems"]:
        return 1
    if args.dry_run:
        print("dry run: nothing written")
    else:
        megabytes = Path(args.output).stat().st_size / 1e6
        print(f"wrote {args.output} ({megabytes:.1f} MB)")
    return 0
