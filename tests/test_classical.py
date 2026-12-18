import numpy as np
import pytest
import torch

from ir_restore.classical import (
    BANK,
    apply_pipeline,
    classical_restorer,
    destripe,
    select_pipeline,
    unsharp,
)

NAMES = [
    "identity",
    "gaussian_0.7",
    "gaussian_1.0",
    "gaussian_1.5",
    "median_3",
    "median_5",
    "tv_0.05",
    "tv_0.1",
    "tv_0.2",
    "destripe",
    "destripe_tv_0.1",
    "unsharp_0.5",
    "unsharp_1.0",
    "unsharp_1.5",
    "tv_0.05_unsharp_1.0",
]


def smooth_frames(n=4, size=64, seed=0):
    rng = np.random.default_rng(seed)
    small = torch.from_numpy(rng.random((n, 1, 6, 6)).astype(np.float32))
    big = torch.nn.functional.interpolate(small, size=(size, size), mode="bicubic")
    return big[:, 0].clamp(0, 1).numpy()


def test_bank_holds_the_named_pipelines_in_order():
    assert list(BANK) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_every_pipeline_keeps_shape_dtype_and_range(name):
    rng = np.random.default_rng(1)
    frames = rng.random((2, 32, 32)).astype(np.float32)
    out = apply_pipeline(BANK[name], frames)
    assert out.shape == frames.shape
    assert out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1


def test_identity_returns_the_input():
    frames = smooth_frames()
    assert np.array_equal(apply_pipeline(BANK["identity"], frames), frames)


def test_destripe_removes_alternating_column_offsets():
    offsets = 0.05 * (-1.0) ** np.arange(256)
    frame = np.full((8, 256), 0.5) + offsets[None, :]
    out = destripe(frame)
    # the smoothed profile is the same for all rows, so only columns matter
    assert np.abs(out - 0.5).max() < 0.003
    assert np.abs(out[:, 64:192] - 0.5).max() < 1e-5


def test_destripe_keeps_a_smooth_horizontal_ramp():
    ramp = np.tile(np.linspace(0.2, 0.8, 256), (8, 1))
    out = destripe(ramp)
    assert np.abs(out[:, 64:192] - ramp[:, 64:192]).max() < 1e-5


def test_median_removes_a_hot_pixel():
    frame = np.full((16, 16), 0.3, dtype=np.float32)
    frame[8, 8] = 1.0
    out = apply_pipeline(BANK["median_3"], frame[None])
    assert np.allclose(out, 0.3)


def test_total_variation_denoising_smooths_noise():
    rng = np.random.default_rng(2)
    noisy = (0.5 + 0.1 * rng.standard_normal((1, 32, 32))).astype(np.float32)
    out = apply_pipeline(BANK["tv_0.1"], noisy)

    def roughness(x):
        return np.abs(np.diff(x, axis=-1)).mean()

    assert roughness(out) < 0.5 * roughness(noisy)


def test_unsharp_keeps_a_flat_frame_and_steepens_an_edge():
    flat = np.full((16, 16), 0.4)
    assert np.allclose(unsharp(flat, 1.0), flat)
    edge = np.hstack([np.full((16, 8), 0.3), np.full((16, 8), 0.7)])
    sharp = unsharp(edge, 1.0)
    assert sharp[8, 8] > 0.7
    assert sharp[8, 7] < 0.3


def test_selection_picks_the_best_psnr():
    clean = np.full((4, 8, 8), 0.5, dtype=np.float32)
    degraded = clean + 0.03
    bank = {
        "keep": lambda x: x,
        "minus_0.01": lambda x: x - 0.01,
        "minus_0.02": lambda x: x - 0.02,
        "minus_0.05": lambda x: x - 0.05,
    }
    best, scores = select_pipeline(degraded, clean, bank)
    assert best == "minus_0.02"
    # errors of 0.03, 0.02, 0.01 and 0.02 give 10 * log10(1 / error^2)
    assert scores["keep"] == pytest.approx(30.4576, abs=1e-3)
    assert scores["minus_0.01"] == pytest.approx(33.9794, abs=1e-3)
    assert scores["minus_0.02"] == pytest.approx(40.0, abs=1e-3)
    assert scores["minus_0.05"] == pytest.approx(33.9794, abs=1e-3)


def test_selection_ties_go_to_the_first_pipeline():
    clean = np.full((2, 8, 8), 0.5, dtype=np.float32)
    bank = {"first": lambda x: x, "second": lambda x: x}
    assert select_pipeline(clean + 0.1, clean, bank)[0] == "first"


def test_selection_prefers_destriping_for_column_offsets():
    bands = (
        np.linspace(0.2, 0.8, 64)[None, :, None] + 0.02 * np.arange(6)[:, None, None]
    )
    clean = np.broadcast_to(bands, (6, 64, 64)).astype(np.float32)
    rng = np.random.default_rng(3)
    stripes = 0.06 * rng.standard_normal((6, 1, 64))
    degraded = np.clip(clean + stripes, 0, 1).astype(np.float32)
    best, _ = select_pipeline(degraded, clean)
    assert best in ("destripe", "destripe_tv_0.1")


def test_classical_restorer_returns_a_frame_batch_in_range():
    restore = classical_restorer("gaussian_1.0")
    degraded = torch.rand(3, 1, 32, 32)
    out = restore(degraded, [0, 1, 2])
    assert out.shape == degraded.shape
    assert out.min() >= 0 and out.max() <= 1
