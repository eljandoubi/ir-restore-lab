"""Write a small synthetic archive in the layout of LLVIP, for smoke runs and tests."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 128, 96
FIGURE_WIDTH, FIGURE_HEIGHT = 8, 22
# two bright upright figures per frame that walk sideways: (speed, start, top)
WALKERS = ((3, 10, 40), (-2, 90, 28))


def frame_and_boxes(scene: int, number: int) -> tuple[np.ndarray, list[tuple]]:
    """Grey image (HEIGHT, WIDTH) as uint8 and the boxes of its two figures."""
    ramp = np.linspace(30, 90, HEIGHT)[:, None]
    ripple = 10 * np.sin(np.linspace(0, 3 * np.pi, WIDTH) + scene)[None, :]
    image = ramp + ripple
    boxes = []
    for index, (speed, start, top) in enumerate(WALKERS, start=1):
        left = (start + speed * number + 13 * scene * index) % (WIDTH - FIGURE_WIDTH)
        top += 4 * (scene % 3)
        shade = 200 + 10 * np.linspace(-1, 1, FIGURE_HEIGHT)[:, None]
        image[top : top + FIGURE_HEIGHT, left : left + FIGURE_WIDTH] = shade
        boxes.append((left, top, left + FIGURE_WIDTH, top + FIGURE_HEIGHT))
    noise = np.random.default_rng(10_000 * scene + number).normal(0, 2.0, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), boxes


def voc_text(boxes: list[tuple]) -> str:
    """Pascal VOC annotation of one frame."""
    size = (
        f"<size><width>{WIDTH}</width><height>{HEIGHT}</height><depth>3</depth></size>"
    )
    objects = "".join(
        f"<object><name>person</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for a, b, c, d in boxes
    )
    return f"<annotation>{size}{objects}</annotation>"


def write_archive(
    path,
    train_scenes=(1, 2, 3),
    test_scenes=(19, 20),
    train_frames: int = 44,
    test_frames: int = 24,
) -> Path:
    """Write the zip file: infrared frames per split and one annotation per frame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits = (
        ("train", train_scenes, train_frames),
        ("test", test_scenes, test_frames),
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for split, scenes, count in splits:
            for scene in scenes:
                for number in range(1, count + 1):
                    name = f"{scene:02d}{number:04d}"
                    image, boxes = frame_and_boxes(scene, number)
                    buffer = io.BytesIO()
                    Image.fromarray(image).save(buffer, format="JPEG", quality=95)
                    archive.writestr(
                        f"LLVIP/infrared/{split}/{name}.jpg", buffer.getvalue()
                    )
                    archive.writestr(f"LLVIP/Annotations/{name}.xml", voc_text(boxes))
    return path


def main(argv: list[str] | None = None) -> int:
    """Write the archive named by --out and print its path."""
    parser = argparse.ArgumentParser(description="Write a synthetic LLVIP-like zip.")
    parser.add_argument("--out", default="data/smoke.zip")
    args = parser.parse_args(argv)
    print(write_archive(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
