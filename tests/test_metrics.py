import numpy as np
import pytest
import torch
from skimage.metrics import structural_similarity

from ir_restore.metrics import Lpips, paired_bootstrap, psnr, score_frames, ssim


def smooth_frames(n=2, size=48, seed=0):
    gen = torch.Generator().manual_seed(seed)
    small = torch.rand((n, 1, 6, 6), generator=gen)
    return torch.nn.functional.interpolate(small, size=(size, size), mode="bicubic")


def test_psnr_hand_values():
    target = torch.full((2, 1, 8, 8), 0.5)
    pred = target.clone()
    pred[0] += 0.1
    pred[1] += 0.01
    assert psnr(pred, target).tolist() == pytest.approx([20.0, 40.0], abs=1e-3)


def test_psnr_of_identical_frames_is_capped():
    frame = torch.rand(1, 1, 8, 8)
    assert psnr(frame, frame).item() == pytest.approx(100.0)


def test_ssim_of_identical_frames_is_one():
    frames = smooth_frames()
    assert ssim(frames, frames).tolist() == pytest.approx([1.0, 1.0], abs=1e-6)


def test_ssim_of_constant_frames_is_the_luminance_term():
    a = torch.full((1, 1, 16, 16), 0.2)
    b = torch.full((1, 1, 16, 16), 0.6)
    c1 = 0.01**2
    expected = (2 * 0.2 * 0.6 + c1) / (0.2**2 + 0.6**2 + c1)
    assert ssim(a, b).item() == pytest.approx(expected, abs=1e-4)


def test_ssim_is_symmetric():
    x, y = smooth_frames(n=1, seed=1), smooth_frames(n=1, seed=2)
    assert ssim(x, y).item() == pytest.approx(ssim(y, x).item(), abs=1e-6)


def test_ssim_agrees_with_scikit_image():
    x = smooth_frames(n=2, seed=3)
    y = (
        x + 0.05 * torch.randn(x.shape, generator=torch.Generator().manual_seed(4))
    ).clamp(0, 1)
    ours = ssim(x, y).tolist()
    for i, value in enumerate(ours):
        reference = structural_similarity(
            x[i, 0].numpy(),
            y[i, 0].numpy(),
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        assert value == pytest.approx(reference, abs=1e-4)


def test_ssim_falls_as_the_noise_grows():
    x = smooth_frames(n=1)
    gen = torch.Generator().manual_seed(5)
    noise = torch.randn(x.shape, generator=gen)
    mild = (x + 0.05 * noise).clamp(0, 1)
    strong = (x + 0.2 * noise).clamp(0, 1)
    assert ssim(x, strong).item() < ssim(x, mild).item() < 1.0


def test_lpips_is_built_on_first_use():
    metric = Lpips(pretrained_backbone=False)
    assert metric._net is None
    x = smooth_frames(n=2, size=64)
    metric(x, x)
    assert metric._net is not None


def test_lpips_shape_and_range():
    metric = Lpips(pretrained_backbone=False)
    x, y = smooth_frames(n=3, size=64, seed=1), smooth_frames(n=3, size=64, seed=2)
    distance = metric(x, y)
    assert distance.shape == (3,)
    assert (distance >= 0).all()
    assert (distance > 0).all()


def test_lpips_of_identical_frames_is_zero():
    metric = Lpips(pretrained_backbone=False)
    x = smooth_frames(n=2, size=64)
    assert metric(x, x).tolist() == [0.0, 0.0]


def test_lpips_loads_the_learned_linear_weights():
    metric = Lpips(pretrained_backbone=False)
    x = smooth_frames(n=1, size=64)
    metric(x, x)
    # the learned weights are non-negative, a random initialisation is not
    assert metric._net.lins[0].model[1].weight.min() >= 0


def test_score_frames_has_one_value_per_frame():
    clean = smooth_frames(n=5, size=48)
    restored = clean + 0.1
    scores = score_frames(clean, restored, batch_size=2)
    assert set(scores) == {"psnr", "ssim"}
    assert scores["psnr"] == pytest.approx(np.full(5, 20.0), abs=1e-3)
    assert (scores["ssim"] < 1.0).all()


def test_score_frames_adds_lpips_on_request():
    clean = smooth_frames(n=3, size=64)
    scores = score_frames(clean, clean, Lpips(pretrained_backbone=False))
    assert scores["lpips"].shape == (3,)
    assert scores["lpips"] == pytest.approx(np.zeros(3))


def test_bootstrap_of_a_constant_difference_has_zero_width():
    gen = np.random.default_rng(0)
    b = gen.normal(size=50)
    mean, low, high = paired_bootstrap(b + 0.3, b)
    assert (mean, low, high) == pytest.approx((0.3, 0.3, 0.3))


def test_bootstrap_interval_matches_the_standard_error():
    diff = np.tile([1.0, -1.0], 50)
    mean, low, high = paired_bootstrap(diff, np.zeros(100))
    assert mean == 0.0
    assert low < 0 < high
    # the standard error is 1 / sqrt(100) = 0.1, so 95 percent is about 0.39 wide
    assert high - low == pytest.approx(0.39, abs=0.06)


def test_bootstrap_is_seeded():
    a = np.arange(20.0)
    b = np.zeros(20)
    assert paired_bootstrap(a, b, seed=1) == paired_bootstrap(a, b, seed=1)
    assert paired_bootstrap(a, b, seed=1) != paired_bootstrap(a, b, seed=2)


def test_a_group_bootstrap_draws_whole_scenes():
    # two scenes with opposite effects: 40 frames look certain, 2 scenes do not
    a = np.r_[np.full(20, 1.0), np.full(20, -1.0)]
    groups = np.r_[np.zeros(20), np.ones(20)]
    mean, low, high = paired_bootstrap(a, np.zeros(40), groups=groups)
    assert (mean, low, high) == (0.0, -1.0, 1.0)
    _, frame_low, frame_high = paired_bootstrap(a, np.zeros(40))
    assert frame_high - frame_low < 0.7


def test_a_group_bootstrap_weights_each_scene_by_its_frames():
    a = np.array([1.0, 1.0, 1.0, 3.0])
    groups = np.array([5, 5, 5, 9])
    mean, low, high = paired_bootstrap(a, np.zeros(4), groups=groups)
    # both scenes: 1.5; scene 5 twice: 1.0; scene 9 twice: 3.0; the labels are free
    assert (mean, low, high) == (1.5, 1.0, 3.0)


def test_the_weights_of_the_scenes_move_the_median_of_the_resamples():
    # two scenes of one frame at 10 and one scene of eight frames at 0
    diff = np.array([10.0, 10.0, *[0.0] * 8])
    groups = np.array([0, 1, *[2] * 8])
    mean, low, high = paired_bootstrap(diff, np.zeros(10), groups=groups, level=0.0)
    assert mean == 2.0
    # with frame weights the median resample is about 2, a plain mean of scene
    # means would give 6.7
    assert low == high
    assert 1.5 < low < 2.5


def test_a_group_bootstrap_with_one_frame_per_group_is_the_frame_bootstrap():
    a = np.random.default_rng(0).normal(size=30)
    plain = paired_bootstrap(a, np.zeros(30), seed=3)
    grouped = paired_bootstrap(a, np.zeros(30), seed=3, groups=np.arange(30))
    assert grouped == pytest.approx(plain)


def test_a_group_bootstrap_needs_one_label_per_frame():
    with pytest.raises(ValueError, match="one label"):
        paired_bootstrap(np.zeros(4), np.zeros(4), groups=[0, 1])
