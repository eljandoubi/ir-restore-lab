import copy

import numpy as np
import pytest
import torch
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d

from ir_restore import detect
from ir_restore.detect import (
    MeanAP50,
    build_detector,
    detection_batch,
    flip_boxes,
    load_detector,
    map50,
    save_detector,
    to_target,
    train_detector,
)
from ir_restore.detect import detect as run_detector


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


class BrightBox(nn.Module):
    """Stand-in detector: the bounding box of the bright pixels of each image."""

    def forward(self, images):
        assert not self.training
        found = []
        for image in images:
            assert image.shape[0] == 3
            ys, xs = torch.nonzero(image[0] > 0.5, as_tuple=True)
            corners = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            found.append(
                {
                    "boxes": torch.stack(corners).float()[None],
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([1]),
                }
            )
        return found


def box_frames(n=4, size=64):
    frames = torch.full((n, 1, size, size), 0.1)
    boxes = []
    for i in range(n):
        x0, y0, x1, y1 = 2 + 3 * i, 4 + i, 12 + 3 * i, 20 + i
        frames[i, 0, y0:y1, x0:x1] = 0.9
        boxes.append(np.array([[x0, y0, x1, y1]], dtype=np.float32))
    return frames, boxes


def pred(boxes, scores):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "labels": torch.ones(len(scores), dtype=torch.int64),
    }


def test_a_perfect_detection_scores_one():
    meter = MeanAP50()
    meter.add([pred([[10, 10, 30, 30]], [0.9])], [np.array([[10, 10, 30, 30]])])
    assert meter.compute() == {"map50": 1.0, "recall": 1.0}


def test_finding_one_of_two_boxes_gives_the_interpolated_value():
    meter = MeanAP50()
    meter.add(
        [pred([[10, 10, 30, 30]], [0.9]), pred([], [])],
        [np.array([[10, 10, 30, 30], [40, 40, 60, 60]]), np.zeros((0, 4))],
    )
    scores = meter.compute()
    # recall stops at 0.5, so the 51 recall thresholds 0, 0.01, ..., 0.5 of the
    # 101 have precision 1 and the others 0
    assert scores["map50"] == pytest.approx(51 / 101, abs=1e-4)
    assert scores["recall"] == 0.5


def test_an_iou_below_one_half_is_a_miss_and_above_it_a_hit():
    truth = [np.array([[0, 0, 10, 10]])]
    miss, hit = MeanAP50(), MeanAP50()
    # intersection 50 over union 150 is 1/3, and 80 over 120 is 2/3
    miss.add([pred([[5, 0, 15, 10]], [0.9])], truth)
    hit.add([pred([[2, 0, 12, 10]], [0.9])], truth)
    assert miss.compute() == {"map50": 0.0, "recall": 0.0}
    assert hit.compute() == {"map50": 1.0, "recall": 1.0}


def test_a_false_positive_ranked_first_halves_the_average_precision():
    truth = [np.array([[0, 0, 10, 10]])]
    first, last = MeanAP50(), MeanAP50()
    first.add([pred([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.5])], truth)
    last.add([pred([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.5])], truth)
    assert first.compute()["map50"] == 0.5
    assert last.compute()["map50"] == 1.0


def test_without_a_true_box_nothing_is_defined():
    meter = MeanAP50()
    meter.add([pred([[0, 0, 5, 5]], [0.9])], [np.zeros((0, 4))])
    assert meter.compute() == {"map50": None, "recall": None}


def test_chunks_score_like_one_call():
    frame_a = (
        pred([[10, 10, 30, 30]], [0.9]),
        np.array([[10, 10, 30, 30], [40, 40, 60, 60]]),
    )
    frame_b = (pred([[0, 0, 10, 10]], [0.8]), np.array([[0, 0, 10, 10]]))
    one, two = MeanAP50(), MeanAP50()
    one.add([frame_a[0], frame_b[0]], [frame_a[1], frame_b[1]])
    two.add([frame_a[0]], [frame_a[1]])
    two.add([frame_b[0]], [frame_b[1]])
    # 2 of 3 boxes found with precision 1: the 67 thresholds up to 0.66 count
    assert one.compute() == two.compute()
    assert one.compute()["map50"] == pytest.approx(67 / 101, abs=1e-4)
    assert one.compute()["recall"] == pytest.approx(2 / 3, abs=1e-4)


def test_detect_puts_the_detector_in_eval_mode_and_feeds_three_channels():
    frames, boxes = box_frames()
    detector = BrightBox().train()
    predictions = run_detector(detector, frames, batch_size=3)
    assert not detector.training
    assert [p["boxes"][0].tolist() for p in predictions] == [
        b[0].tolist() for b in boxes
    ]


def test_detect_does_not_depend_on_the_batch_size():
    frames, _ = box_frames()
    one = run_detector(BrightBox(), frames, batch_size=1)
    four = run_detector(BrightBox(), frames, batch_size=4)
    assert [p["boxes"].tolist() for p in one] == [p["boxes"].tolist() for p in four]


def test_map50_of_a_detector_that_finds_every_box_is_one():
    frames, boxes = box_frames()
    assert map50(BrightBox(), frames, boxes) == {"map50": 1.0, "recall": 1.0}


def test_map50_of_the_untrained_detector_runs_and_stays_in_range():
    frames, boxes = box_frames()
    scores = map50(build_detector(min_size=64), frames, boxes)
    assert 0.0 <= scores["map50"] <= 1.0
    assert 0.0 <= scores["recall"] <= 1.0


def freeze_batch_norm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features)
            for key in ("weight", "bias", "running_mean", "running_var"):
                getattr(frozen, key).copy_(getattr(child, key).detach())
            setattr(module, name, frozen)
        else:
            freeze_batch_norm(child)


def test_a_saved_detector_predicts_the_same_boxes_after_loading(tmp_path):
    model = build_detector(min_size=64).eval()
    frames, _ = box_frames(n=2)
    save_detector(model, tmp_path / "models" / "d.pt", {"min_size": 64, "seed": 7})
    loaded, meta = load_detector(tmp_path / "models" / "d.pt")
    assert meta == {"score_threshold": 0.05, "min_size": 64, "seed": 7}
    assert not loaded.training
    for a, b in zip(
        run_detector(model, frames), run_detector(loaded, frames), strict=True
    ):
        assert torch.equal(a["boxes"], b["boxes"])
        assert torch.equal(a["scores"], b["scores"])


def test_weights_with_a_frozen_batch_norm_backbone_load_into_the_detector(tmp_path):
    torch.manual_seed(0)
    source = build_detector(min_size=64)
    for layer in source.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.weight.data.uniform_(0.5, 1.5)
            layer.bias.data.uniform_(-0.5, 0.5)
            layer.running_mean.uniform_(-1, 1)
            layer.running_var.uniform_(0.5, 2)
    frozen = copy.deepcopy(source)
    freeze_batch_norm(frozen)
    frozen.eval()
    assert not any(k.endswith("num_batches_tracked") for k in frozen.state_dict())
    save_detector(frozen, tmp_path / "frozen.pt", {"min_size": 64})
    loaded, _ = load_detector(tmp_path / "frozen.pt")
    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        expected, got = frozen.backbone(image), loaded.backbone(image)
    for key in expected:
        assert torch.allclose(got[key], expected[key], atol=1e-4)


@pytest.mark.parametrize("damage", ["missing", "unexpected"])
def test_a_file_that_is_not_this_detector_is_refused(tmp_path, damage):
    state = build_detector(min_size=64).state_dict()
    if damage == "missing":
        del state["roi_heads.box_predictor.cls_score.weight"]
    else:
        state["extra.weight"] = torch.zeros(1)
    torch.save({"state_dict": state, "meta": {"min_size": 64}}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="does not hold"):
        load_detector(tmp_path / "x.pt")
