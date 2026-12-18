import math

import pytest
import torch

from ir_restore.degrade import item_seed
from ir_restore.restore import identity_restorer
from ir_restore.stability import clip_flicker, flicker, static_mask


def flat(value, n=1, size=32):
    return torch.full((n, 1, size, size), value)


def test_identical_clean_frames_are_static_everywhere():
    a = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(0))
    assert static_mask(a, a).all()


def test_static_mask_threshold_hand_cases():
    # a flat frame stays flat under the blur, so the difference is exactly the offset
    assert static_mask(flat(0.5), flat(0.52)).all()
    assert not static_mask(flat(0.5), flat(0.56)).any()


def test_static_mask_excludes_a_bright_patch_but_keeps_the_far_corner():
    a = flat(0.2)
    b = a.clone()
    b[:, :, 10:22, 10:22] = 0.9
    mask = static_mask(a, b)
    # the centre of the patch differs by about 0.7, the far corner hardly at all
    assert not mask[0, 0, 16, 16]
    assert mask[0, 0, 0, 0]


def test_flicker_is_zero_for_identical_outputs():
    out = torch.rand(2, 1, 8, 8)
    assert flicker(out, out, torch.ones(2, 1, 8, 8, dtype=torch.bool)) == 0.0


def test_flicker_hand_value_for_a_shifted_pair():
    out_a = flat(0.3, size=8)
    assert flicker(
        out_a, out_a + 0.1, torch.ones_like(out_a, dtype=torch.bool)
    ) == pytest.approx(0.1)


def test_flicker_counts_static_pixels_only():
    out_a = flat(0.3, size=8)
    out_b = out_a + 0.5
    out_b[..., :4] = 0.4
    mask = torch.zeros_like(out_a, dtype=torch.bool)
    mask[..., :4] = True
    # the static left half differs by 0.1, the moving right half by 0.5
    assert flicker(out_a, out_b, mask) == pytest.approx(0.1)


def test_flicker_without_static_pixels_is_nan():
    out = flat(0.3, size=8)
    assert math.isnan(flicker(out, out, torch.zeros_like(out, dtype=torch.bool)))


def test_independent_noise_gives_the_flicker_of_two_noisy_frames():
    clean = flat(0.5, n=20)
    value = clip_flicker(identity_restorer(), clean, clean, "noise")
    # mean |difference| of two independent N(0, 0.08^2) draws: 2 * 0.08 / sqrt(pi)
    assert value == pytest.approx(0.0903, abs=0.003)


def test_a_restorer_that_ignores_its_input_does_not_flicker():
    def constant(degraded, seeds):
        return torch.full_like(degraded, 0.5)

    clean = flat(0.5, n=4)
    assert clip_flicker(constant, clean, clean, "mixed") == 0.0


@pytest.mark.parametrize("same_noise", [False, True])
def test_flow_noise_seeds_are_shared_only_when_asked(same_noise):
    seen = []

    def record(degraded, seeds):
        seen.append(list(seeds))
        return degraded

    clean = flat(0.5, n=3)
    clip_flicker(record, clean, clean, "blur", same_noise=same_noise, batch_size=3)
    first, second = seen
    assert first == [item_seed("blur", i, "clip_noise_a") for i in range(3)]
    assert (first == second) == same_noise
