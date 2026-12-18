import numpy as np
import pytest
import torch
from helpers import BrightBox

from ir_restore.data import load_cache, to_tensor
from ir_restore.degrade import FAMILIES, degrade_test_frames, item_seed
from ir_restore.metrics import Lpips
from ir_restore.models import noise_from_seeds
from ir_restore.restore import identity_restorer
from ir_restore.run import (
    contrast_rows,
    detection_rows,
    load_classical,
    mean_over_families,
    method_label,
    score_family,
    score_rows,
    stability_rows,
)
from ir_restore.stability import static_mask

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


def test_the_classical_files_are_read_for_the_same_test_positions(
    classical_dir, cache_path
):
    rows, per_frame = load_classical(
        classical_dir, np.arange(8), load_cache(cache_path)["meta"]["fingerprint"]
    )
    assert len(rows) == 10
    assert set(per_frame) == set(FAMILIES)
    assert set(per_frame["noise"]) == {"psnr", "ssim"}
    assert per_frame["noise"]["psnr"].shape == (8,)


def test_classical_scores_for_other_test_frames_are_refused(classical_dir, cache_path):
    fingerprint = load_cache(cache_path)["meta"]["fingerprint"]
    with pytest.raises(ValueError, match="same --limit-frames"):
        load_classical(classical_dir, np.arange(4), fingerprint)


def test_classical_scores_made_from_another_cache_are_refused(classical_dir):
    with pytest.raises(ValueError, match="another cache"):
        load_classical(classical_dir, np.arange(8), "0123456789abcdef")


def test_missing_classical_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_classical(tmp_path, np.arange(8), "0123456789abcdef")


SHIFTS = dict(zip(FAMILIES, (1.0, 2.0, 3.0, 4.0, 5.0), strict=True))


def make_per_frame(n=6, k=8, lpips=True):
    rng = np.random.default_rng(0)
    unet, flow, classical = {}, {}, {}
    for family in FAMILIES:
        psnr = rng.uniform(20, 30, n)
        unet[family] = {"psnr": psnr}
        flow[family] = {"psnr": psnr + SHIFTS[family]}
        classical[family] = {"psnr": psnr - 2.0}
        if lpips:
            value = rng.uniform(0.1, 0.3, n)
            unet[family]["lpips"] = value
            flow[family]["lpips"] = value - 0.01
            classical[family]["lpips"] = value + 0.05
    return {("flow", k): flow, ("unet_l1", None): unet, ("classical", None): classical}


def test_constant_differences_give_hand_means_and_zero_width_intervals():
    rows = contrast_rows(make_per_frame(), k=8)
    table = {(r["contrast"], r["metric"], r["family"]): r for r in rows}
    assert len(rows) == 24
    for family, shift in SHIFTS.items():
        row = table["flow_8 - unet_l1", "psnr", family]
        assert (row["mean"], row["low"], row["high"]) == (shift, shift, shift)
    # the pooled difference averages the five families: (1 + 2 + 3 + 4 + 5) / 5
    assert table["flow_8 - unet_l1", "psnr", "all"]["mean"] == 3.0
    assert table["flow_8 - unet_l1", "lpips", "all"]["mean"] == -0.01
    assert table["unet_l1 - classical", "psnr", "noise"]["mean"] == 2.0
    assert table["unet_l1 - classical", "lpips", "all"]["mean"] == -0.05


def test_the_contrasts_resample_scenes_when_they_are_given():
    per_frame = make_per_frame(n=40)
    scenes = np.repeat([19, 20], 20)
    wobble = np.r_[np.full(20, 0.5), np.full(20, 1.5)]
    for family in FAMILIES:
        unet = per_frame["unet_l1", None][family]["psnr"]
        per_frame["flow", 8][family]["psnr"] = unet + wobble
    by_frame = contrast_rows(per_frame, k=8)
    by_scene = contrast_rows(per_frame, k=8, groups=scenes)
    assert {row["scenes"] for row in by_frame} == {None}
    assert {row["scenes"] for row in by_scene} == {2}
    pick = {"contrast": "flow_8 - unet_l1", "metric": "psnr", "family": "noise"}
    frame_row = next(r for r in by_frame if pick.items() <= r.items())
    scene_row = next(r for r in by_scene if pick.items() <= r.items())
    assert scene_row["mean"] == frame_row["mean"] == 1.0
    # with two scenes at 0.5 and 1.5 the interval spans both scenes
    assert (scene_row["low"], scene_row["high"]) == (0.5, 1.5)
    assert frame_row["high"] - frame_row["low"] < 0.5


def test_the_contrast_is_named_after_the_step_count_it_is_given():
    rows = contrast_rows(make_per_frame(k=2), k=2)
    assert {r["contrast"] for r in rows} == {"flow_2 - unet_l1", "unet_l1 - classical"}


def test_a_metric_that_one_side_lacks_is_left_out():
    rows = contrast_rows(make_per_frame(lpips=False), k=8)
    assert len(rows) == 12
    assert {r["metric"] for r in rows} == {"psnr"}


def test_the_interval_surrounds_the_mean_and_depends_on_the_seed_only():
    per_frame = make_per_frame(n=40)
    wobble = np.random.default_rng(5).normal(1.0, 1.0, 40)
    for family in FAMILIES:
        unet = per_frame["unet_l1", None][family]["psnr"]
        per_frame["flow", 8][family]["psnr"] = unet + wobble
    first = contrast_rows(per_frame, k=8)
    row = next(r for r in first if r["metric"] == "psnr" and r["family"] == "noise")
    assert row["mean"] == pytest.approx(wobble.mean(), abs=1e-5)
    # a mean of 40 differences with a spread near 1 has a standard error near 0.16,
    # so its 95 percent interval is about 0.6 wide
    assert row["low"] < row["mean"] < row["high"]
    assert 0.3 < row["high"] - row["low"] < 1.0
    assert contrast_rows(per_frame, k=8) == first
    assert contrast_rows(per_frame, k=8, seed=1) != first


def test_detection_rows_carry_the_scores_of_each_restorer():
    detections = {
        ("unet_l1", None): {"map50": 0.5, "recall": 0.7},
        ("flow", 8): {"map50": 0.6, "recall": None},
    }
    assert detection_rows(detections, "blur", 100) == [
        {"method": "unet_l1", "K": None, "family": "blur", "n_frames": 100}
        | {"map50": 0.5, "recall": 0.7},
        {"method": "flow", "K": 8, "family": "blur", "n_frames": 100}
        | {"map50": 0.6, "recall": None},
    ]


def constant_restorer(degraded, seeds):
    return torch.full_like(degraded, 0.5)


def noise_restorer(degraded, seeds):
    # ignores the degraded frame: 0.5 plus noise with a standard deviation of 0.1
    return 0.5 + 0.1 * noise_from_seeds(seeds, tuple(degraded.shape[1:]))


def test_stability_rows_for_identical_clean_frames_follow_hand_values():
    clean = torch.full((4, 1, 32, 32), 0.5)
    restorers = {("unet_l1", None): constant_restorer, ("flow", 8): noise_restorer}
    rows = stability_rows(clean, clean, "noise", restorers, "identity", 8)
    flicker = {row["method"]: row["flicker"] for row in rows}
    assert [(r["method"], r["K"]) for r in rows] == [
        ("clean", None),
        ("degraded", None),
        ("classical", None),
        ("unet_l1", None),
        ("flow_independent", 8),
        ("flow_shared", 8),
    ]
    assert {(r["family"], r["n_pairs"]) for r in rows} == {("noise", 4)}
    # the sensor itself does not change, and a constant output does not flicker
    assert flicker["clean"] == 0.0
    assert flicker["unet_l1"] == 0.0
    # two independent draws of noise with sigma s differ by 2 s / sqrt(pi) on average:
    # 0.0903 for the degradation with s = 0.08 (the identity filter passes it on)
    # and 0.1128 for the restorer noise with s = 0.1
    assert flicker["degraded"] == pytest.approx(0.0903, abs=0.004)
    assert flicker["classical"] == flicker["degraded"]
    assert flicker["flow_independent"] == pytest.approx(0.1128, abs=0.005)
    # the same noise on both frames gives the same output
    assert flicker["flow_shared"] == 0.0


def test_the_clean_row_is_the_difference_of_the_static_clean_frames():
    clean_a = torch.full((3, 1, 32, 32), 0.5)
    rows = stability_rows(
        clean_a,
        clean_a + 0.02,
        "blur",
        {("unet_l1", None): constant_restorer, ("flow", 2): constant_restorer},
        "identity",
        2,
    )
    assert rows[0]["flicker"] == pytest.approx(0.02, abs=1e-5)
    assert rows[-1]["K"] == 2


def test_the_flicker_rows_say_how_much_of_the_frame_is_static():
    restorers = {("unet_l1", None): constant_restorer, ("flow", 2): constant_restorer}
    same = torch.full((3, 1, 32, 32), 0.5)
    rows = stability_rows(same, same, "blur", restorers, "identity", 2)
    assert {row["static_share"] for row in rows} == {1.0}
    # the left half is the same in both frames, the right half is black then white
    clean_a, clean_b = same.clone(), same.clone()
    clean_a[..., 16:], clean_b[..., 16:] = 0.0, 1.0
    rows = stability_rows(clean_a, clean_b, "blur", restorers, "identity", 2)
    shares = {row["static_share"] for row in rows}
    assert len(shares) == 1
    share = shares.pop()
    assert share == pytest.approx(static_mask(clean_a, clean_b).float().mean().item())
    # the blur of sigma 2 reaches 6 px, so the static part is the first 10 to 13
    # columns of 32 and none of the right half
    assert 10 / 32 <= share <= 13 / 32
