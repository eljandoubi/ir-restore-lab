import numpy as np
import pytest
import torch
from torch import nn

from ir_restore import detect
from ir_restore.detect import (
    build_detector,
    detection_batch,
    flip_boxes,
    to_target,
    train_detector,
)


def rectangle_frames(n=16, size=64, seed=0):
    """Dark frames with one or two bright rectangles and their boxes."""
    rng = np.random.default_rng(seed)
    frames = np.full((n, size, size), 30, dtype=np.uint8)
    boxes = []
    for frame in frames:
        found = []
        for _ in range(int(rng.integers(1, 3))):
            w, h = int(rng.integers(10, 17)), int(rng.integers(20, 29))
            x, y = int(rng.integers(0, size - w)), int(rng.integers(0, size - h))
            frame[y : y + h, x : x + w] = 220
            found.append([x, y, x + w, y + h])
        boxes.append(np.array(found, dtype=np.float32))
    return frames, boxes


def test_flip_boxes_hand_values():
    boxes = np.array([[10, 5, 30, 25], [0, 0, 64, 10]], dtype=np.float32)
    flipped = flip_boxes(boxes, 64)
    assert flipped.tolist() == [[34, 5, 54, 25], [0, 0, 64, 10]]
    assert flip_boxes(flipped, 64).tolist() == boxes.tolist()
    assert boxes[0, 0] == 10


def test_flip_boxes_keeps_an_empty_set_empty():
    assert flip_boxes(np.zeros((0, 4), dtype=np.float32), 64).shape == (0, 4)


def test_target_of_a_frame_without_boxes_is_empty():
    target = to_target(np.zeros((0, 4)))
    assert target["boxes"].shape == (0, 4)
    assert target["labels"].shape == (0,)
    assert target["labels"].dtype == torch.int64


def test_target_labels_are_the_pedestrian_class():
    target = to_target(np.array([[1, 2, 3, 4], [5, 6, 7, 8]]))
    assert target["boxes"].dtype == torch.float32
    assert target["labels"].tolist() == [1, 1]


def test_mirrored_frames_come_with_mirrored_boxes():
    frame = np.zeros((8, 16), dtype=np.uint8)
    frame[1:5, 2:6] = 255
    frames = torch.from_numpy(np.stack([frame] * 40))
    boxes = [np.array([[2, 1, 6, 5]], dtype=np.float32)] * 40
    images, targets = detection_batch(
        frames, boxes, 40, torch.Generator().manual_seed(0)
    )
    seen = set()
    for image, target in zip(images, targets, strict=True):
        assert image.shape == (3, 8, 16)
        x0, y0, x1, y1 = (int(v) for v in target["boxes"][0])
        seen.add((x0, x1))
        # the bright block is the whole box, whether the frame was mirrored or not
        assert image[0, y0:y1, x0:x1].min() == 1.0
        assert image[0].sum() == (x1 - x0) * (y1 - y0)
    assert seen == {(2, 6), (10, 14)}


def test_a_batch_has_distinct_frames_and_the_asked_size():
    frames = torch.arange(10, dtype=torch.uint8).view(10, 1, 1).repeat(1, 4, 4)
    boxes = [np.array([[0, 0, 2, 2]], dtype=np.float32)] * 10
    images, _ = detection_batch(frames, boxes, 6, torch.Generator().manual_seed(1))
    values = [round(image[0, 0, 0].item() * 255) for image in images]
    assert len(images) == 6 and len(set(values)) == 6


def test_the_detector_has_one_pedestrian_class_and_the_stated_settings():
    model = build_detector(min_size=64)
    assert model.roi_heads.box_predictor.cls_score.out_features == 2
    assert model.roi_heads.score_thresh == 0.05
    assert model.transform.min_size == (64,)
    assert build_detector().transform.min_size == (384,)


def test_an_untrained_detector_returns_boxes_labels_and_scores():
    model = build_detector(min_size=64).eval()
    with torch.no_grad():
        out = model([torch.rand(3, 64, 64)])
    assert set(out[0]) == {"boxes", "labels", "scores"}


def test_training_lowers_the_loss_on_rectangles():
    frames, boxes = rectangle_frames()
    _, losses = train_detector(frames, boxes, iterations=25, batch_size=4, min_size=64)
    assert len(losses) == 25
    assert np.mean(losses[-5:]) < 0.85 * np.mean(losses[:5])


def test_the_trained_detector_is_in_eval_mode():
    frames, boxes = rectangle_frames(n=4)
    model, _ = train_detector(frames, boxes, iterations=1, batch_size=2, min_size=64)
    assert not model.training


def test_the_same_seed_gives_the_same_losses():
    frames, boxes = rectangle_frames(n=6)

    def run(seed):
        _, losses = train_detector(
            frames, boxes, iterations=3, batch_size=2, seed=seed, min_size=64
        )
        return losses

    assert run(0) == pytest.approx(run(0), rel=1e-3)
    assert run(0) != pytest.approx(run(1), rel=1e-3)


def test_a_loss_that_is_not_finite_stops_the_training(monkeypatch):
    class Diverging(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(self, images, targets=None):
            return {"loss": self.weight.sum() * float("nan")}

    monkeypatch.setattr(detect, "build_detector", lambda *args: Diverging())
    frames, boxes = rectangle_frames(n=4)
    with pytest.raises(RuntimeError, match="iteration 0"):
        train_detector(frames, boxes, iterations=3, batch_size=2)
