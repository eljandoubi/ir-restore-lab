import pytest
import torch

from ir_restore.degrade import (
    FAMILIES,
    LOWRES_FACTORS,
    TEST_SEVERITY,
    TRAIN_RANGE,
    apply_degradation,
    degrade_test_frames,
    degrade_training_batch,
    downsample_area,
    draw_family,
    gaussian_blur,
    item_seed,
    sample_params,
)


def random_frames(n=3, size=32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand((n, 1, size, size), generator=gen)


@pytest.mark.parametrize("family", FAMILIES)
def test_shape_dtype_and_range(family):
    frames = random_frames()
    out = degrade_test_frames(frames, family)
    assert out.shape == frames.shape
    assert out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("family", FAMILIES)
def test_same_index_same_degradation(family):
    frames = random_frames()
    first = degrade_test_frames(frames, family)
    again = degrade_test_frames(frames, family)
    assert torch.equal(first, again)
    shifted = degrade_test_frames(frames, family, indices=[10, 11, 12])
    assert not torch.equal(first, shifted)


def test_a_subset_gets_the_degradation_of_the_full_set():
    frames = random_frames(n=4)
    full = degrade_test_frames(frames, "mixed")
    part = degrade_test_frames(frames[2:3], "mixed", indices=[2])
    assert torch.equal(full[2:3], part)


def test_item_seed_values():
    assert item_seed("noise", 0) == 0
    assert item_seed("stripe", 5, "noise") == (1_000_003 + 5) * 8 + 1
    assert item_seed("mixed", 2, "clip_noise_b") == (4 * 1_000_003 + 2) * 8 + 5
    streams = (
        "degrade",
        "noise",
        "clip_a",
        "clip_b",
        "clip_noise_a",
        "clip_noise_b",
        "val",
    )
    seeds = {item_seed(f, i, s) for f in FAMILIES for i in range(3) for s in streams}
    assert len(seeds) == len(FAMILIES) * 3 * len(streams)


def test_noise_family_has_the_stated_spread():
    flat = torch.full((1, 1, 256, 256), 0.5)
    out = degrade_test_frames(flat, "noise")
    assert (out - 0.5).std().item() == pytest.approx(0.08, abs=0.002)


def test_stripe_offsets_are_constant_along_each_column():
    flat = torch.full((1, 8, 4096), 0.5)
    gen = torch.Generator().manual_seed(0)
    out = apply_degradation(flat, {"offset": 0.06}, gen)
    assert torch.equal(out, out[:, :1, :].expand_as(out))
    assert (out[0, 0] - 0.5).std().item() == pytest.approx(0.06, abs=0.004)


def test_blur_lowers_high_frequency_energy():
    noise = random_frames(n=1, size=32)

    def energy(x):
        return ((x[..., 1:] - x[..., :-1]) ** 2).mean().item()

    assert energy(gaussian_blur(noise, 2.0)) < 0.1 * energy(noise)


def test_blur_keeps_a_flat_frame():
    flat = torch.full((1, 1, 32, 32), 0.3)
    assert torch.allclose(gaussian_blur(flat, 2.0), flat, atol=1e-6)


def test_area_downsample_gives_block_means():
    ramp = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8) / 63
    low = downsample_area(ramp, 4)
    expected = torch.tensor([[13.5, 17.5], [45.5, 49.5]]) / 63
    assert torch.allclose(low[0, 0], expected, atol=1e-6)


def test_lowres_keeps_a_constant_frame():
    flat = torch.full((1, 32, 32), 0.5)
    gen = torch.Generator().manual_seed(0)
    assert torch.allclose(apply_degradation(flat, {"factor": 4}, gen), flat, atol=1e-5)


def test_lowres_averages_a_checkerboard_to_grey():
    rows = torch.arange(32).view(-1, 1)
    board = ((rows + torch.arange(32).view(1, -1)) % 2).float().unsqueeze(0)
    gen = torch.Generator().manual_seed(0)
    out = apply_degradation(board, {"factor": 4}, gen)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-5)


def test_blur_comes_before_the_column_offsets():
    # the offsets of the stripes are added to the blurred frame, so they are not blurred
    frame = random_frames(n=1, size=32)[0]
    params = {"blur": 1.5, "offset": 0.03}
    out = apply_degradation(frame, params, torch.Generator().manual_seed(1))
    offsets = torch.randn((1, 1, 1, 32), generator=torch.Generator().manual_seed(1))
    blurred = gaussian_blur(frame[None], 1.5)
    assert torch.allclose(out, (blurred + 0.03 * offsets)[0].clamp(0, 1), atol=1e-6)
    wrong = gaussian_blur(frame[None] + 0.03 * offsets, 1.5)[0].clamp(0, 1)
    assert not torch.allclose(out, wrong, atol=1e-4)


def test_noise_comes_after_the_blur_and_the_offsets():
    flat = torch.full((1, 32, 32), 0.5)
    out = apply_degradation(
        flat, {"blur": 1.5, "sigma": 0.06}, torch.Generator().manual_seed(2)
    )
    noise = torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(2))
    # a flat frame stays flat under the blur, and the noise is not blurred
    assert torch.allclose(out, (0.5 + 0.06 * noise)[0].clamp(0, 1), atol=1e-5)


def test_lowres_size_when_the_factor_does_not_divide():
    frame = random_frames(n=1, size=32)[0]
    gen = torch.Generator().manual_seed(0)
    assert apply_degradation(frame, {"factor": 3}, gen).shape == frame.shape


def test_test_severity_lies_inside_the_training_ranges():
    for family, params in TEST_SEVERITY.items():
        for key, value in params.items():
            if key in TRAIN_RANGE[family]:
                low, high = TRAIN_RANGE[family][key]
                assert low <= value <= high
    assert TEST_SEVERITY["lowres"]["factor"] in LOWRES_FACTORS


@pytest.mark.parametrize("family", FAMILIES)
def test_sampled_parameters_stay_in_range(family):
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        params = sample_params(family, gen)
        for key, (low, high) in TRAIN_RANGE[family].items():
            assert low <= params[key] <= high
        if family == "lowres":
            assert params["factor"] in LOWRES_FACTORS


def test_families_are_drawn_uniformly():
    gen = torch.Generator().manual_seed(0)
    draws = [draw_family(gen) for _ in range(1000)]
    for family in FAMILIES:
        assert 150 <= draws.count(family) <= 250


def test_training_batch_shape_range_and_seed():
    clean = random_frames(n=6, size=32)
    first = degrade_training_batch(clean, torch.Generator().manual_seed(3))
    again = degrade_training_batch(clean, torch.Generator().manual_seed(3))
    other = degrade_training_batch(clean, torch.Generator().manual_seed(4))
    assert first.shape == clean.shape
    assert first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
