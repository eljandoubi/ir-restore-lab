"""A small pedestrian detector, used as a measuring instrument for restored frames."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

from ir_restore.classical import classical_restorer
from ir_restore.data import (
    boxes_of,
    cache_fingerprint,
    draw_training_frames,
    load_cache,
    select_indices,
    to_tensor,
)
from ir_restore.degrade import FAMILIES, degrade_test_frames
from ir_restore.records import (
    code_version,
    load_weights,
    loss_summary,
    same_settings,
    save_weights,
    write_json,
)
from ir_restore.restore import CHUNK_FRAMES, restore_frames
from ir_restore.train import cosine_factor, default_device

SCORE_THRESHOLD = 0.05
MIN_SIZE = 384
PEDESTRIAN = 1
CACHE_KEYS = [
    "pool_frames",
    "pool_boxes",
    "pool_offsets",
    "test_frames",
    "test_boxes",
    "test_offsets",
]


def build_detector(
    pretrained_backbone: bool = False, min_size: int = MIN_SIZE
) -> nn.Module:
    """Faster R-CNN with a MobileNetV3-Large FPN backbone and one pedestrian class."""
    return fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone="IMAGENET1K_V1" if pretrained_backbone else None,
        num_classes=2,
        min_size=min_size,
        box_score_thresh=SCORE_THRESHOLD,
    )


def flip_boxes(boxes: np.ndarray, width: int) -> np.ndarray:
    """Mirror (m, 4) boxes of xmin, ymin, xmax, ymax in frames `width` pixels wide."""
    flipped = boxes.copy()
    flipped[:, 0] = width - boxes[:, 2]
    flipped[:, 2] = width - boxes[:, 0]
    return flipped


def to_target(boxes: np.ndarray) -> dict[str, torch.Tensor]:
    """Detector target of one frame: its (m, 4) boxes, all of the pedestrian class."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return {
        "boxes": torch.from_numpy(boxes),
        "labels": torch.full((len(boxes),), PEDESTRIAN, dtype=torch.int64),
    }


def detection_batch(
    frames: torch.Tensor, boxes: list[np.ndarray], batch_size: int, gen: torch.Generator
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Random uint8 frames as 3-channel images in [0, 1], half of them mirrored."""
    picks = torch.randperm(len(frames), generator=gen)[:batch_size].tolist()
    flips = (torch.rand(len(picks), generator=gen) < 0.5).tolist()
    images, targets = [], []
    for pick, flip in zip(picks, flips, strict=True):
        image = frames[pick].float() / 255
        frame_boxes = np.asarray(boxes[pick], dtype=np.float32).reshape(-1, 4)
        if flip:
            image = image.flip(-1)
            frame_boxes = flip_boxes(frame_boxes, image.shape[-1])
        images.append(image.repeat(3, 1, 1))
        targets.append(to_target(frame_boxes))
    return images, targets


def train_detector(
    frames,
    boxes: list[np.ndarray],
    iterations: int = 1500,
    batch_size: int = 16,
    seed: int = 0,
    device="cpu",
    lr: float = 0.02,
    min_size: int = MIN_SIZE,
    pretrained_backbone: bool = False,
) -> tuple[nn.Module, list[float]]:
    """Train on clean (n, H, W) uint8 frames and boxes; returns the model and losses."""
    device = torch.device(device)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_detector(pretrained_backbone, min_size).to(device)
    frames = torch.as_tensor(np.asarray(frames))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=4e-5)
    warmup = max(1, min(100, iterations // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / warmup) * cosine_factor(step, iterations, final=0.01)
        ),
    )
    losses = []
    model.train()
    for iteration in range(iterations):
        images, targets = detection_batch(frames, boxes, batch_size, gen)
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
        loss = sum(model(images, targets).values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at iteration {iteration}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    model.eval()
    return model, losses


@torch.no_grad()
def detect(
    detector: nn.Module, frames: torch.Tensor, device="cpu", batch_size: int = 16
) -> list[dict[str, torch.Tensor]]:
    """Predictions for (n, 1, H, W) frames in [0, 1], the channel repeated to three."""
    detector.eval()
    predictions = []
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size].to(device).repeat(1, 3, 1, 1)
        for found in detector(list(batch)):
            predictions.append({key: value.cpu() for key, value in found.items()})
    return predictions


class MeanAP50:
    """Mean average precision at IoU 0.5, and recall, over frames added in chunks."""

    def __init__(self):
        self.metric = MeanAveragePrecision(
            box_format="xyxy",
            iou_type="bbox",
            iou_thresholds=[0.5],
            backend="faster_coco_eval",
        )

    def add(self, predictions: list[dict[str, torch.Tensor]], boxes) -> None:
        """Add the predictions for some frames and the (m, 4) true boxes of each."""
        self.metric.update(predictions, [to_target(frame) for frame in boxes])

    def compute(self) -> dict[str, float | None]:
        """AP at IoU 0.5 and recall at IoU 0.5; None when there is no true box."""
        result = self.metric.compute()
        return {
            "map50": _defined(result["map_50"]),
            "recall": _defined(result["mar_100"]),
        }


def _defined(value: torch.Tensor) -> float | None:
    # torchmetrics reports -1 when there is nothing to score
    return None if value < 0 else round(float(value), 5)


def map50(
    detector: nn.Module,
    frames: torch.Tensor,
    boxes: list[np.ndarray],
    device="cpu",
    batch_size: int = 16,
) -> dict[str, float | None]:
    """mAP@50 and recall of `detector` on (n, 1, H, W) frames in [0, 1] with boxes."""
    meter = MeanAP50()
    meter.add(detect(detector, frames, device, batch_size), boxes)
    return meter.compute()


def save_detector(model: nn.Module, path, meta: dict) -> None:
    """Write the weights and the settings (`min_size` at least) of a detector."""
    save_weights(model, path, {"score_threshold": SCORE_THRESHOLD} | meta)


def load_detector(path, device="cpu") -> tuple[nn.Module, dict]:
    """Detector in eval mode on `device`, and the settings stored with its weights."""
    state, meta = load_weights(path)
    model = build_detector(pretrained_backbone=False, min_size=meta["min_size"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    # a backbone with frozen batch norm keeps no batch counters in its state
    absent = [key for key in missing if not key.endswith("num_batches_tracked")]
    if absent or unexpected:
        raise ValueError(
            f"{path} does not hold this detector: missing {absent[:3]}, "
            f"unexpected {list(unexpected)[:3]}"
        )
    return model.to(device).eval(), meta


def evaluate_conditions(
    detector: nn.Module,
    cache: dict,
    choice: dict,
    device="cpu",
    limit: int | None = None,
    chunk: int = CHUNK_FRAMES,
) -> dict:
    """mAP@50 on the test frames: clean, degraded per family, classical per family."""
    test_frames = cache["test_frames"]
    positions = select_indices(len(test_frames), limit or len(test_frames))
    restorers = {f: classical_restorer(choice[f]["pipeline"]) for f in FAMILIES}
    clean_meter = MeanAP50()
    meters = {(m, f): MeanAP50() for f in FAMILIES for m in ("degraded", "classical")}
    for start in range(0, len(positions), chunk):
        index = positions[start : start + chunk]
        boxes = [boxes_of(cache, "test", int(j)) for j in index]
        clean = to_tensor(test_frames[index])
        clean_meter.add(detect(detector, clean, device), boxes)
        for family in FAMILIES:
            degraded = degrade_test_frames(clean, family, indices=index)
            restored = restore_frames(restorers[family], degraded, [0] * len(index))
            meters["degraded", family].add(detect(detector, degraded, device), boxes)
            meters["classical", family].add(detect(detector, restored, device), boxes)
    count = {"n_frames": len(positions)}
    rows = [
        {"method": method, "K": None, "family": family}
        | count
        | meters[method, family].compute()
        for family in FAMILIES
        for method in ("degraded", "classical")
    ]
    return {"clean": count | clean_meter.compute(), "rows": rows}


def prepare_detector(
    cache: dict, settings: dict, path, device
) -> tuple[nn.Module, dict]:
    """The detector in `path` if it has these settings, else train it and save it."""
    path = Path(path)
    if path.exists():
        _, meta = load_weights(path)
        if same_settings({key: meta.get(key) for key in settings}, settings):
            print(f"reusing {path}, trained with the same settings")
            detector, meta = load_detector(path, device)
            return detector, {"loss": meta["loss"], "seconds": meta["seconds"]}
    positions, frames = draw_training_frames(
        cache["pool_frames"], settings["train_frames"], settings["seed"]
    )
    boxes = [boxes_of(cache, "pool", int(i)) for i in positions]
    print(f"training the detector for {settings['iterations']} iterations")
    start = time.perf_counter()
    model, losses = train_detector(
        frames,
        boxes,
        iterations=settings["iterations"],
        batch_size=settings["batch_size"],
        seed=settings["seed"],
        device=device,
        lr=settings["lr"],
        min_size=settings["min_size"],
        pretrained_backbone=settings["pretrained_backbone"],
    )
    info = {
        "loss": loss_summary(losses),
        "seconds": round(time.perf_counter() - start, 1),
    }
    save_detector(model, path, settings | info)
    print(f"trained in {info['seconds']} s, loss {info['loss']}")
    return model, info


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-detector: train the instrument and write detector.json."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-detector",
        description="Train the pedestrian detector on clean pool frames and score it "
        "on clean, degraded and classically restored test frames.",
    )
    parser.add_argument("--cache", default="data/llvip256.npz")
    parser.add_argument("--classical-choice", default="results/classical_choice.json")
    parser.add_argument("--out", default="results")
    parser.add_argument("--model", default="detector.pt", help="weights file")
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--train-frames", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-size", type=int, default=MIN_SIZE)
    parser.add_argument(
        "--no-pretrained", action="store_true", help="no ImageNet weights"
    )
    parser.add_argument("--limit-frames", type=int, help="score this many test frames")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    try:
        cache = load_cache(args.cache, CACHE_KEYS)
        selection = json.loads(Path(args.classical_choice).read_text())
        choice = selection["choice"]
        cache_id = cache_fingerprint(cache)
        if selection.get("cache") != cache_id:
            raise ValueError(
                f"{args.classical_choice} was made from another cache: "
                "run ir-restore-classical again"
            )
    except FileNotFoundError as error:
        print(
            f"error: {error.filename} not found: run ir-restore-prepare and "
            "ir-restore-classical first"
        )
        return 1
    except ValueError as error:
        print(f"error: {error}")
        return 1
    settings = {
        "train_frames": args.train_frames,
        "iterations": args.iterations,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "min_size": args.min_size,
        "pretrained_backbone": not args.no_pretrained,
        "pool_frames": len(cache["pool_frames"]),
        "frame_size": int(cache["pool_frames"].shape[-1]),
        "cache": cache_id,
    }
    print(f"device: {args.device}")
    try:
        detector, train_info = prepare_detector(
            cache, settings, args.model, args.device
        )
    except ValueError as error:
        print(f"error: {error}")
        return 1
    start = time.perf_counter()
    scored = evaluate_conditions(
        detector, cache, choice, args.device, args.limit_frames
    )
    print(f"scored the test frames in {time.perf_counter() - start:.1f} s")
    report = {
        "settings": settings
        | {"score_threshold": SCORE_THRESHOLD, "commit": code_version()},
        "train": train_info,
        "clean": scored["clean"],
        "rows": scored["rows"],
    }
    write_json(Path(args.out) / "detector.json", report)
    print(f"clean mAP@50 {scored['clean']['map50']}, wrote {args.out}/detector.json")
    return 0
