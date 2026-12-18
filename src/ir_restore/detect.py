"""A small pedestrian detector, used as a measuring instrument for restored frames."""

import numpy as np
import torch
from torch import nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

from ir_restore.records import load_weights, save_weights
from ir_restore.train import cosine_factor

SCORE_THRESHOLD = 0.05
MIN_SIZE = 384
PEDESTRIAN = 1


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
