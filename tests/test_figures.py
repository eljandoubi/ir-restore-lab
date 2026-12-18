import json
import shutil

import numpy as np
import pytest
from helpers import write_results
from PIL import Image

from ir_restore.data import load_cache, to_tensor
from ir_restore.degrade import degrade_test_frames
from ir_restore.figures import (
    FILE_LIMIT,
    TOTAL_LIMIT,
    assemble,
    build_grid,
    crop_window,
    flicker_figure,
    grid_figure,
    main,
    new_figure,
    pick_positions,
    save_png,
    step_figure,
)
from ir_restore.models import build_model
from ir_restore.records import load_weights, save_weights
from ir_restore.report import load_results
from ir_restore.run import weights_path


def test_the_crop_is_centred_on_the_box_and_kept_inside_the_frame():
    # centre (110, 70) and a window of 96 start at 110 - 48 = 62 and 70 - 48 = 22
    assert crop_window([100, 50, 120, 90], 96, 256) == (22, 62)
    assert crop_window([0, 0, 10, 10], 96, 256) == (0, 0)
    assert crop_window([250, 250, 256, 256], 96, 256) == (160, 160)


def test_positions_are_spread_over_the_set_and_avoid_its_ends():
    # np.linspace(0, 7, 5) rounds to 0, 2, 4, 5, 7 and the odd entries are kept
    assert pick_positions(2, 8).tolist() == [2, 5]
    assert pick_positions(2, 1000).tolist() == [250, 749]


def test_panels_are_placed_in_rows_and_columns_with_white_gaps():
    panels = [
        [np.full((2, 2), 0.1), np.full((2, 2), 0.2)],
        [np.full((2, 2), 0.3), np.full((2, 2), 0.4)],
    ]
    canvas = assemble(panels, gap=1)
    assert canvas.shape == (5, 5)
    assert (canvas[0:2, 0:2] == 0.1).all() and (canvas[0:2, 3:5] == 0.2).all()
    assert (canvas[3:5, 0:2] == 0.3).all() and (canvas[3:5, 3:5] == 0.4).all()
    assert (canvas[2, :] == 1).all() and (canvas[:, 2] == 1).all()


def noisy_figure():
    figure = new_figure(8, 6)
    axes = figure.add_axes([0, 0, 1, 1])
    axes.imshow(np.random.default_rng(0).random((600, 800)), cmap="gray")
    return figure


def test_a_noisy_figure_is_reduced_until_it_fits_the_limit(tmp_path):
    path = tmp_path / "noise.png"
    size = save_png(noisy_figure(), path)
    assert size == path.stat().st_size <= FILE_LIMIT
    with Image.open(path) as image:
        assert image.format == "PNG"


def test_a_limit_that_cannot_be_met_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="stays above"):
        save_png(noisy_figure(), tmp_path / "x.png", limit=100)


@pytest.fixture
def tiny_models():
    return {
        "regression": build_model("regression", 8),
        "flow": build_model("flow", 8),
    }


@pytest.fixture
def choice(classical_dir):
    text = (classical_dir / "classical_choice.json").read_text()
    return json.loads(text)["choice"]


def test_the_grid_holds_one_row_per_family_and_frame(cache_path, choice, tiny_models):
    cache = load_cache(cache_path)
    positions = [1, 4]
    rows = build_grid(
        cache, choice, tiny_models, positions, ["stripe", "blur"], 16, ks=(1, 2)
    )
    assert len(rows) == 4
    for row in rows:
        # degraded, classical, unet_l1, flow_1, flow_2, clean
        assert len(row) == 6
        assert all(panel.shape == (16, 16) for panel in row)
    first = rows[0]
    box = cache["test_boxes"][cache["test_offsets"][1]]
    top, left = crop_window(box, 16, 32)
    clean = cache["test_frames"][1][top : top + 16, left : left + 16] / 255
    assert np.allclose(first[5], clean, atol=1e-6)
    degraded = degrade_test_frames(to_tensor(cache["test_frames"][[1]]), "stripe", [1])
    assert np.allclose(first[0], degraded[0, 0, top : top + 16, left : left + 16])
    # an untrained residual U-Net has a zero output layer and passes its input on
    assert np.allclose(first[2], first[0], atol=1e-5)


def test_the_grid_figure_is_written_under_the_size_limit(tmp_path):
    rng = np.random.default_rng(1)
    panels = [[rng.random((96, 96)) for _ in range(6)] for _ in range(4)]
    labels = [f"row {i}" for i in range(4)]
    columns = ["a", "b", "c", "d", "e", "f"]
    size = grid_figure(panels, labels, columns, tmp_path / "grid.png")
    assert 0 < size <= FILE_LIMIT


def test_the_step_and_flicker_figures_are_written_under_the_size_limit(tmp_path):
    runs = load_results(write_results(tmp_path))["runs"]
    assert 0 < step_figure(runs, tmp_path / "steps.png") <= FILE_LIMIT
    assert 0 < flicker_figure(runs, 100, tmp_path / "flicker.png") <= FILE_LIMIT


@pytest.fixture
def workspace(cache_path, classical_dir, tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    shutil.copy(classical_dir / "classical_choice.json", out)
    models = tmp_path / "models"
    fingerprint = load_cache(cache_path)["meta"]["fingerprint"]
    for kind in ("regression", "flow"):
        meta = {"kind": kind, "base": 8, "cache": fingerprint}
        meta |= {"n_train": 100, "seed": 0}
        save_weights(build_model(kind, 8), weights_path(models, 100, 0, kind), meta)
    return out, models


def figures(cache_path, out, models, *extra):
    return main(
        ["--cache", str(cache_path), "--out", str(out), "--models", str(models)]
        + ["--ks", "1", "2", "--crop", "16", "--device", "cpu", *extra]
    )


def test_the_command_writes_the_three_figures_under_the_limits(
    cache_path, workspace, capsys
):
    out, models = workspace
    write_results(out)
    assert figures(cache_path, out, models) == 0
    names = ["restoration_grid.png", "metrics_vs_steps.png", "flicker.png"]
    sizes = [(out / name).stat().st_size for name in names]
    assert all(0 < size <= FILE_LIMIT for size in sizes)
    assert sum(sizes) <= TOTAL_LIMIT
    assert capsys.readouterr().out.count("wrote ") == 3


def test_without_weights_the_grid_is_skipped_and_the_other_figures_are_drawn(
    cache_path, workspace, tmp_path, capsys
):
    out, _ = workspace
    write_results(out)
    assert figures(cache_path, out, tmp_path / "none") == 0
    assert not (out / "restoration_grid.png").exists()
    assert (out / "metrics_vs_steps.png").exists()
    assert "restoration grid: not run" in capsys.readouterr().out


def test_without_chunk_files_only_the_grid_is_drawn(cache_path, workspace, capsys):
    out, models = workspace
    assert figures(cache_path, out, models) == 0
    assert (out / "restoration_grid.png").exists()
    assert not (out / "metrics_vs_steps.png").exists()
    assert "not run, no chunk files" in capsys.readouterr().out


def test_the_step_figure_labels_the_unet_lines_too(tmp_path, monkeypatch):
    seen = []

    def keep(figure, path, limit=FILE_LIMIT):
        seen.append(figure)
        return 1

    monkeypatch.setattr("ir_restore.figures.save_png", keep)
    step_figure(load_results(write_results(tmp_path))["runs"], tmp_path / "steps.png")
    texts = seen[0].axes[0].get_legend().get_texts()
    assert {text.get_text() for text in texts} == {
        "flow, N = 10",
        "flow, N = 100",
        "unet_l1, N = 10",
        "unet_l1, N = 100",
    }


def test_a_classical_choice_made_from_another_cache_is_refused(
    cache_path, workspace, capsys
):
    out, models = workspace
    choice = json.loads((out / "classical_choice.json").read_text())
    choice["cache"] = "0123456789abcdef"
    (out / "classical_choice.json").write_text(json.dumps(choice))
    assert figures(cache_path, out, models) == 1
    assert "classical_choice.json was made from another cache" in (
        capsys.readouterr().out
    )
    assert not (out / "restoration_grid.png").exists()


@pytest.mark.parametrize(
    "change",
    [{"cache": "0123456789abcdef"}, {"seed": 1}, {"n_train": 10}],
)
def test_weights_made_for_another_cache_size_or_seed_are_refused(
    cache_path, workspace, capsys, change
):
    out, models = workspace
    path = weights_path(models, 100, 0, "flow")
    _, meta = load_weights(path)
    save_weights(build_model("flow", 8), path, meta | change)
    assert figures(cache_path, out, models) == 1
    text = capsys.readouterr().out
    assert "was trained for another cache, size or seed" in text
    assert str(path) in text
    assert not (out / "restoration_grid.png").exists()
