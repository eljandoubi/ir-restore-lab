"""LLVIP infrared frames and pedestrian boxes: name rules, readers and the cache."""

import posixpath
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable

import numpy as np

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
