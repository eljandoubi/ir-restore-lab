import numpy as np
import pytest
import torch
from helpers import BrightBox

from ir_restore.data import load_cache, to_tensor
from ir_restore.degrade import FAMILIES, degrade_test_frames, item_seed
from ir_restore.metrics import Lpips
from ir_restore.restore import identity_restorer
from ir_restore.run import mean_over_families, method_label, score_family, score_rows

FLOOR = ("degraded", None)


@pytest.fixture
def cache(cache_path):
    return load_cache(cache_path)


def test_labels_name_the_flow_steps():
    assert method_label("flow", 8) == "flow_8"
    assert method_label("unet_l1", None) == "unet_l1"
    assert method_label("classical", None) == "classical"


def test_the_floor_scores_the_noise_level_of_the_family(cache):
    scores, detections = score_family(
        {FLOOR: identity_restorer()}, cache, "noise", np.arange(8)
    )
    assert set(scores[FLOOR]) == {"psnr", "ssim"}
    assert scores[FLOOR]["psnr"].shape == (8,)
    # sigma 0.08 gives 10 * log10(1 / 0.08^2) = 21.94 dB, a little more where
    # clipping to [0, 1] cuts the noise
    assert scores[FLOOR]["psnr"].mean() == pytest.approx(21.94, abs=0.6)
    assert detections == {}


def test_every_restorer_sees_the_same_frames_and_flow_noise_follows_positions(cache):
    seen = {}

    def recorder(name):
        def restore(degraded, seeds):
            seen.setdefault(name, []).append((degraded.clone(), list(seeds)))
            return degraded

        return restore

    positions = np.array([0, 2, 5, 7])
    restorers = {("unet_l1", None): recorder("a"), ("flow", 8): recorder("b")}
    score_family(restorers, cache, "blur", positions, chunk=3)
    clean = to_tensor(cache["test_frames"][positions])
    expected = degrade_test_frames(clean, "blur", indices=positions)
    seeds = [item_seed("blur", int(j), "noise") for j in positions]
    for name in ("a", "b"):
        batches = seen[name]
        assert [len(s) for _, s in batches] == [3, 1]
        assert [s for _, batch in batches for s in batch] == seeds
        assert torch.equal(torch.cat([d for d, _ in batches]), expected)


def test_chunking_does_not_change_the_scores(cache):
    restorers = {FLOOR: identity_restorer()}
    small, _ = score_family(restorers, cache, "stripe", np.arange(8), chunk=3)
    large, _ = score_family(restorers, cache, "stripe", np.arange(8), chunk=100)
    for metric in small[FLOOR]:
        assert np.allclose(small[FLOOR][metric], large[FLOOR][metric], atol=1e-5)


def test_lpips_is_scored_when_a_metric_is_given(cache):
    lpips = Lpips(pretrained_backbone=False)
    scores, _ = score_family(
        {FLOOR: identity_restorer()}, cache, "noise", np.arange(4), lpips=lpips
    )
    assert scores[FLOOR]["lpips"].shape == (4,)


def test_detection_is_scored_for_the_asked_restorers_only(cache):
    clean = to_tensor(cache["test_frames"])
    restorers = {
        ("oracle", None): lambda degraded, seeds: clean,
        FLOOR: identity_restorer(),
    }
    _, detections = score_family(
        restorers,
        cache,
        "noise",
        np.arange(8),
        detector=BrightBox(),
        detect_keys=[("oracle", None)],
    )
    assert detections == {("oracle", None): {"map50": 1.0, "recall": 1.0}}


def test_rows_use_the_keys_of_the_classical_rows():
    scores = {
        ("unet_l1", None): {
            "psnr": np.array([20.0, 22.0]),
            "ssim": np.array([0.5, 0.7]),
        },
        ("flow", 4): {"psnr": np.array([30.0, 32.0]), "ssim": np.array([0.8, 0.9])},
    }
    assert score_rows(scores, "blur") == [
        {"method": "unet_l1", "K": None, "family": "blur", "n_frames": 2}
        | {"psnr": 21.0, "ssim": 0.6},
        {"method": "flow", "K": 4, "family": "blur", "n_frames": 2}
        | {"psnr": 31.0, "ssim": 0.85},
    ]


def test_the_family_all_is_the_mean_of_the_family_rows():
    rows = []
    for family, value in zip(FAMILIES, (20.0, 22.0, 24.0, 26.0, 28.0), strict=True):
        base = {"family": family, "n_frames": 8}
        rows.append(
            {"method": "unet_l1", "K": None} | base | {"psnr": value, "ssim": 0.5}
        )
        rows.append(
            {"method": "flow", "K": 8} | base | {"psnr": value + 1, "ssim": 0.4}
        )
    assert mean_over_families(rows) == [
        {"method": "unet_l1", "K": None, "family": "all", "n_frames": 8}
        | {"psnr": 24.0, "ssim": 0.5},
        {"method": "flow", "K": 8, "family": "all", "n_frames": 8}
        | {"psnr": 25.0, "ssim": 0.4},
    ]
