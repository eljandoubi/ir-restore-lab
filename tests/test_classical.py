import json

import numpy as np
import pytest
import torch

from ir_restore.classical import (
    BANK,
    apply_pipeline,
    classical_restorer,
    destripe,
    evaluate_classical,
    main,
    select_pipeline,
    unsharp,
)
from ir_restore.data import fingerprint, load_cache
from ir_restore.degrade import FAMILIES
from ir_restore.metrics import Lpips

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


@pytest.fixture
def tiny_cache(tmp_path):
    path = tmp_path / "cache.npz"
    arrays = {
        "val_frames": np.full((6, 32, 32), 128, dtype=np.uint8),
        "test_frames": np.full((8, 32, 32), 128, dtype=np.uint8),
    }
    meta = json.dumps({"fingerprint": fingerprint(arrays)})
    np.savez_compressed(path, **arrays, meta_json=np.array(meta))
    return path


def test_evaluation_writes_the_choice_the_rows_and_the_frame_scores(
    tiny_cache, tmp_path
):
    out = tmp_path / "results"
    evaluate_classical(tiny_cache, out)
    choice = json.loads((out / "classical_choice.json").read_text())
    assert choice["validation_frames"] == 6
    assert choice["severity"]["noise"] == {"sigma": 0.08}
    for family in FAMILIES:
        entry = choice["choice"][family]
        assert entry["pipeline"] in BANK
        assert list(entry["val_psnr"]) == list(BANK)
        assert entry["val_psnr"][entry["pipeline"]] == max(entry["val_psnr"].values())
    rows = json.loads((out / "classical_rows.json").read_text())["rows"]
    assert [(r["method"], r["family"]) for r in rows] == [
        (method, family) for family in FAMILIES for method in ("degraded", "classical")
    ]
    assert all(r["K"] is None and r["n_frames"] == 8 for r in rows)
    assert all(set(r) >= {"psnr", "ssim"} and "lpips" not in r for r in rows)
    frames = json.loads((out / "classical_frames.json").read_text())
    assert frames["positions"] == list(range(8))
    assert set(frames["frames"]) == set(FAMILIES)
    assert len(frames["frames"]["noise"]["psnr"]) == 8
    # every file names the cache it was made from
    table = json.loads((out / "classical_rows.json").read_text())
    stored = load_cache(tiny_cache)["meta"]["fingerprint"]
    assert choice["cache"] == table["cache"] == frames["cache"] == stored


def test_noise_rows_match_the_stated_noise_level(tiny_cache, tmp_path):
    result = evaluate_classical(tiny_cache, tmp_path / "results")
    noise = {r["method"]: r["psnr"] for r in result["rows"] if r["family"] == "noise"}
    # sigma 0.08 on a flat frame gives 10 * log10(1 / 0.08^2) = 21.94 dB
    assert noise["degraded"] == pytest.approx(21.94, abs=0.3)
    assert noise["classical"] > noise["degraded"] + 5


def test_limit_scores_evenly_spaced_test_frames(tiny_cache, tmp_path):
    out = tmp_path / "results"
    evaluate_classical(tiny_cache, out, limit=4)
    frames = json.loads((out / "classical_frames.json").read_text())
    # np.linspace(0, 7, 4) rounded
    assert frames["positions"] == [0, 2, 5, 7]
    assert len(frames["frames"]["blur"]["psnr"]) == 4


def test_chunk_size_does_not_change_the_rows(tiny_cache, tmp_path):
    one = evaluate_classical(tiny_cache, tmp_path / "a", chunk=3)["rows"]
    two = evaluate_classical(tiny_cache, tmp_path / "b", chunk=100)["rows"]
    assert [r["psnr"] for r in one] == pytest.approx([r["psnr"] for r in two])


def test_lpips_is_added_when_a_metric_is_given(tiny_cache, tmp_path):
    lpips = Lpips(pretrained_backbone=False)
    result = evaluate_classical(tiny_cache, tmp_path / "results", lpips=lpips)
    assert all("lpips" in r for r in result["rows"])


def test_main_prints_the_choice_per_family(tiny_cache, tmp_path, capsys):
    out = tmp_path / "results"
    code = main(["--cache", str(tiny_cache), "--out", str(out), "--no-lpips"])
    text = capsys.readouterr().out
    assert code == 0
    for family in FAMILIES:
        assert f"{family}: " in text
    assert (out / "classical_rows.json").exists()


@pytest.mark.parametrize("option", ["--limit", "--limit-frames"])
def test_both_names_of_the_limit_option_score_fewer_frames(
    tiny_cache, tmp_path, option
):
    out = tmp_path / "results"
    args = ["--cache", str(tiny_cache), "--out", str(out), "--no-lpips", option, "4"]
    assert main(args) == 0
    frames = json.loads((out / "classical_frames.json").read_text())
    # np.linspace(0, 7, 4) rounded
    assert frames["positions"] == [0, 2, 5, 7]


def test_main_refuses_a_cache_that_does_not_match_its_fingerprint(
    tiny_cache, tmp_path, capsys
):
    with np.load(tiny_cache) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays["test_frames"] = arrays["test_frames"].copy()
    arrays["test_frames"][0, 0, 0] = 7
    edited = tmp_path / "edited.npz"
    np.savez_compressed(edited, **arrays)
    code = main(["--cache", str(edited), "--out", str(tmp_path / "r"), "--no-lpips"])
    assert code == 1
    assert "does not match its fingerprint" in capsys.readouterr().out


def test_main_without_a_cache_says_what_to_run(tmp_path, capsys):
    code = main(["--cache", str(tmp_path / "none.npz"), "--no-lpips"])
    assert code == 1
    assert "ir-restore-prepare" in capsys.readouterr().out
