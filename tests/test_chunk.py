import json
import shutil

import numpy as np
import pytest
from helpers import BrightBox

from ir_restore import cost, run
from ir_restore.classical import evaluate_classical
from ir_restore.data import cache_fingerprint, draw_training_frames, load_cache
from ir_restore.degrade import FAMILIES
from ir_restore.detect import build_detector, save_detector
from ir_restore.metrics import Lpips
from ir_restore.records import load_weights
from ir_restore.run import main, run_chunk, weights_path

SMALL = {"steps": 3, "ks": (1, 2), "quick": True}


@pytest.fixture(scope="module", autouse=True)
def short_timing():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cost, "REPEATS", 2)
        patch.setattr(cost, "WARMUP", 0)
        yield


@pytest.fixture
def cache(cache_path):
    return load_cache(cache_path)


@pytest.fixture
def results(classical_dir, tmp_path):
    folder = tmp_path / "results"
    shutil.copytree(classical_dir, folder)
    return folder


def chunk(cache, results, models, n=4, seed=0, **kwargs):
    options = SMALL | {"out_dir": results, "model_dir": models}
    return run_chunk(cache, n, seed, **(options | kwargs))


def detector_info(cache):
    return {"iterations": 2, "cache": cache_fingerprint(cache)}


@pytest.fixture(scope="module")
def full_chunk(cache_path, classical_dir, tmp_path_factory):
    base = tmp_path_factory.mktemp("chunk")
    folder = base / "results"
    shutil.copytree(classical_dir, folder)
    result = chunk(
        load_cache(cache_path),
        folder,
        base / "models",
        detector=BrightBox(),
        stability=True,
        detector_info=detector_info(load_cache(cache_path)),
    )
    return result, folder


def test_the_chunk_file_holds_the_settings_the_timings_and_the_losses(full_chunk):
    result, folder = full_chunk
    assert json.loads((folder / "runs" / "N4_s0.json").read_text()) == result
    assert set(result) == {
        "settings",
        "device",
        "rows",
        "contrasts",
        "detection",
        "stability",
        "loss",
        "seconds",
        "trained_commit",
        "environment",
    }
    settings = result["settings"]
    assert (settings["n_train"], settings["seed"], settings["steps"]) == (4, 0, 3)
    assert (settings["base"], settings["batch_size"], settings["crop"]) == (8, 4, 32)
    assert settings["ks"] == [1, 2]
    assert settings["quick"] is True
    assert settings["detector"] == {"iterations": 2, "cache": settings["cache"]}
    # the test cache has two scenes, 19 and 20, and the bootstrap draws whole scenes
    assert {row["scenes"] for row in result["contrasts"]} == {2}
    assert all(0 < row["static_share"] <= 1 for row in result["stability"])
    assert "commit" in settings
    assert set(result["loss"]) == {"regression", "flow"}
    assert set(result["seconds"]) == {"train_regression", "train_flow", "evaluate"}


def test_rows_cover_every_method_and_family_with_the_classical_keys(full_chunk):
    result, _ = full_chunk
    rows = result["rows"]
    methods = {(r["method"], r["K"]) for r in rows}
    assert methods == {
        ("degraded", None),
        ("classical", None),
        ("unet_l1", None),
        ("flow", 1),
        ("flow", 2),
    }
    assert len(rows) == 5 * 6
    assert {r["family"] for r in rows} == set(FAMILIES) | {"all"}
    assert all(
        r["n_train"] == 4 and r["seed"] == 0 and r["n_frames"] == 8 for r in rows
    )
    assert all(
        set(r)
        == {"n_train", "seed", "method", "K", "family", "n_frames", "psnr", "ssim"}
        for r in rows
    )


def test_degraded_and_classical_rows_are_copied_from_the_classical_file(full_chunk):
    result, folder = full_chunk
    copied = json.loads((folder / "classical_rows.json").read_text())["rows"]
    ours = [r for r in result["rows"] if r["method"] in ("degraded", "classical")]
    ours = [r for r in ours if r["family"] != "all"]
    assert [(r["method"], r["family"], r["psnr"]) for r in ours] == [
        (r["method"], r["family"], r["psnr"]) for r in copied
    ]


def test_contrasts_name_the_largest_step_count(full_chunk):
    result, _ = full_chunk
    assert {r["contrast"] for r in result["contrasts"]} == {
        "flow_2 - unet_l1",
        "unet_l1 - classical",
    }
    assert {r["metric"] for r in result["contrasts"]} == {"psnr"}
    assert len(result["contrasts"]) == 2 * 6


def test_detection_covers_the_regressor_and_the_smallest_and_largest_flow(full_chunk):
    result, _ = full_chunk
    rows = result["detection"]
    assert {(r["method"], r["K"]) for r in rows} == {
        ("unet_l1", None),
        ("flow", 1),
        ("flow", 2),
    }
    assert len(rows) == 3 * 5
    assert all({"map50", "recall"} <= set(r) for r in rows)


def test_stability_has_six_variants_per_family(full_chunk):
    result, _ = full_chunk
    rows = result["stability"]
    assert len(rows) == 6 * 5
    assert {r["method"] for r in rows} == {
        "clean",
        "degraded",
        "classical",
        "unet_l1",
        "flow_independent",
        "flow_shared",
    }
    assert {r["n_pairs"] for r in rows} == {4}


def test_without_a_detector_or_stability_those_rows_are_empty(cache, results, tmp_path):
    result = chunk(cache, results, tmp_path / "models")
    assert result["detection"] == [] and result["stability"] == []
    assert result["settings"]["detector"] is None


def test_a_finished_chunk_is_skipped(cache, results, tmp_path, monkeypatch, capsys):
    first = chunk(cache, results, tmp_path / "models")

    def refuse(*args, **kwargs):
        raise AssertionError("the chunk was run again")

    monkeypatch.setattr(run, "score_family", refuse)
    monkeypatch.setattr(run, "train", refuse)
    again = chunk(cache, results, tmp_path / "models")
    assert again == first
    assert "skipped" in capsys.readouterr().out


def test_a_chunk_made_with_other_settings_is_run_again(
    cache, results, tmp_path, capsys
):
    models = tmp_path / "models"
    chunk(cache, results, models)
    again = chunk(cache, results, models, steps=4)
    assert again["settings"]["steps"] == 4
    assert "other settings" in capsys.readouterr().out
    _, meta = load_weights(weights_path(models, 4, 0, "flow"))
    assert meta["steps"] == 4


def test_trained_weights_are_reused_when_only_the_evaluation_changes(
    cache, results, tmp_path, monkeypatch, capsys
):
    models = tmp_path / "models"
    chunk(cache, results, models)

    def refuse(*args, **kwargs):
        raise AssertionError("the model was trained again")

    monkeypatch.setattr(run, "train", refuse)
    again = chunk(cache, results, models, ks=(1,))
    assert again["settings"]["ks"] == [1]
    assert capsys.readouterr().out.count("reusing") == 2


def test_both_models_get_the_same_frames_seed_and_steps(
    cache, results, tmp_path, monkeypatch
):
    calls = []
    real = run.train

    def spy(kind, frames, **kwargs):
        calls.append((kind, np.array(frames), kwargs))
        return real(kind, frames, **kwargs)

    monkeypatch.setattr(run, "train", spy)
    chunk(cache, results, tmp_path / "models", n=5, seed=2)
    (first, frames_a, args_a), (second, frames_b, args_b) = calls
    assert (first, second) == ("regression", "flow")
    _, expected = draw_training_frames(cache["pool_frames"], 5, 2)
    assert np.array_equal(frames_a, expected) and np.array_equal(frames_b, expected)
    for key in ("steps", "batch_size", "crop", "lr", "seed"):
        assert args_a[key] == args_b[key]
    assert args_a["seed"] == 2


def test_a_limit_must_match_the_classical_files(cache, cache_path, results, tmp_path):
    with pytest.raises(ValueError, match="same --limit-frames"):
        chunk(cache, results, tmp_path / "models", limit=2)
    limited = tmp_path / "limited"
    evaluate_classical(cache_path, limited, limit=2)
    result = chunk(cache, limited, tmp_path / "models", limit=2, stability=True)
    assert {r["n_frames"] for r in result["rows"]} == {2}
    assert {r["n_pairs"] for r in result["stability"]} == {2}


def test_lpips_scores_and_contrasts_appear_when_a_metric_is_given(
    cache, cache_path, tmp_path
):
    lpips = Lpips(pretrained_backbone=False)
    folder = tmp_path / "results"
    evaluate_classical(cache_path, folder, lpips=lpips)
    result = chunk(cache, folder, tmp_path / "models", lpips=lpips)
    assert all("lpips" in r for r in result["rows"])
    assert {r["metric"] for r in result["contrasts"]} == {"psnr", "lpips"}
    assert result["settings"]["lpips"] is True


def test_lpips_is_refused_when_the_classical_files_have_none(cache, results, tmp_path):
    with pytest.raises(ValueError, match="no LPIPS scores"):
        chunk(
            cache, results, tmp_path / "models", lpips=Lpips(pretrained_backbone=False)
        )
    assert not (results / "runs").exists()


def test_the_cost_file_is_written_once_for_the_same_settings(cache, results, tmp_path):
    models = tmp_path / "models"
    chunk(cache, results, models)
    stored = json.loads((results / "cost.json").read_text())
    assert stored["settings"]["base"] == 8 and stored["settings"]["device"] == "cpu"
    assert [(r["method"], r["K"]) for r in stored["rows"][:3]] == [
        ("unet_l1", None),
        ("flow", 1),
        ("flow", 2),
    ]
    stamp = (results / "cost.json").stat().st_mtime_ns
    chunk(cache, results, models, seed=1)
    assert (results / "cost.json").stat().st_mtime_ns == stamp
    chunk(cache, results, models, seed=2, quick=False, steps=1)
    rewritten = json.loads((results / "cost.json").read_text())
    assert rewritten["settings"]["base"] == 32


def test_the_crop_never_exceeds_the_frames(cache, results, tmp_path):
    result = chunk(cache, results, tmp_path / "models", quick=False, steps=1, ks=(1,))
    assert result["settings"]["crop"] == 32
    assert result["settings"]["base"] == 32


def run_command(cache_path, results, models, *extra):
    return main(
        ["--cache", str(cache_path), "--out", str(results), "--model-dir", str(models)]
        + ["--steps", "2", "--ks", "1", "2", "--quick", "--no-lpips", *extra]
    )


def test_the_command_runs_every_listed_chunk_and_prints_the_device(
    cache_path, results, tmp_path, capsys
):
    code = run_command(
        cache_path, results, tmp_path / "m", "--ns", "4", "6", "--seeds", "0"
    )
    text = capsys.readouterr().out
    assert code == 0
    assert text.startswith("device: ")
    for name in ("N4_s0.json", "N6_s0.json"):
        assert (results / "runs" / name).exists()
    assert "N=6 seed=0: evaluated in" in text
    run_command(cache_path, results, tmp_path / "m", "--ns", "4", "6", "--seeds", "0")
    assert capsys.readouterr().out.count("skipped") == 2


def test_detection_and_stability_run_only_for_their_own_n(cache_path, tmp_path):
    results = tmp_path / "limited"
    evaluate_classical(cache_path, results, limit=2)
    detector = tmp_path / "detector.pt"
    save_detector(
        build_detector(min_size=64),
        detector,
        {"min_size": 64, "cache": load_cache(cache_path)["meta"]["fingerprint"]},
    )
    code = run_command(
        cache_path,
        results,
        tmp_path / "m",
        *["--ns", "4", "6", "--seeds", "0", "--detector", str(detector)],
        *["--detect-n", "6", "--stability-n", "4", "--limit-frames", "2"],
    )
    assert code == 0
    four = json.loads((results / "runs" / "N4_s0.json").read_text())
    six = json.loads((results / "runs" / "N6_s0.json").read_text())
    assert four["detection"] == [] and len(four["stability"]) == 30
    assert six["stability"] == [] and len(six["detection"]) == 15
    assert six["settings"]["detector"]["min_size"] == 64


def test_a_detector_trained_on_another_cache_is_refused(cache, results, tmp_path):
    with pytest.raises(ValueError, match="detector was trained on another cache"):
        chunk(
            cache,
            results,
            tmp_path / "models",
            detector=BrightBox(),
            detector_info={"iterations": 2, "cache": "0123456789abcdef"},
        )
    assert not (results / "runs").exists()


def test_another_cache_gets_its_own_chunk_and_its_own_weights(
    cache, cache_factory, results, tmp_path, capsys
):
    models = tmp_path / "models"
    first = chunk(cache, results, models)
    other_path = cache_factory(tmp_path / "other.npz", seed=5)
    other = load_cache(other_path)
    assert cache_fingerprint(other) != cache_fingerprint(cache)
    # the classical files of the first cache are refused for the second one
    with pytest.raises(ValueError, match="another cache"):
        chunk(other, results, models)
    evaluate_classical(other_path, results)
    capsys.readouterr()
    second = chunk(other, results, models)
    text = capsys.readouterr().out
    # the chunk file and the weights of the first cache are not used again
    assert "has other settings, running the chunk again" in text
    assert "reusing" not in text and "skipped" not in text
    assert second["settings"]["cache"] == cache_fingerprint(other)
    assert first["settings"]["cache"] == cache_fingerprint(cache)
    _, meta = load_weights(weights_path(models, 4, 0, "regression"))
    assert meta["cache"] == cache_fingerprint(other)


def test_reused_weights_keep_the_commit_that_trained_them(
    cache, results, tmp_path, monkeypatch
):
    models = tmp_path / "models"
    monkeypatch.setenv("IR_RESTORE_COMMIT", "aaaa111")
    first = chunk(cache, results, models)
    assert first["trained_commit"] == {"regression": "aaaa111", "flow": "aaaa111"}
    assert first["settings"]["commit"] == "aaaa111"
    monkeypatch.setenv("IR_RESTORE_COMMIT", "bbbb222")
    again = chunk(cache, results, models, ks=(1,))
    # the evaluation is new, the weights are not
    assert again["settings"]["commit"] == "bbbb222"
    assert again["trained_commit"] == {"regression": "aaaa111", "flow": "aaaa111"}
    assert load_weights(weights_path(models, 4, 0, "flow"))[1]["commit"] == "aaaa111"


def test_the_chunk_records_the_environment(full_chunk):
    environment = full_chunk[0]["environment"]
    assert environment["python"].count(".") == 2
    assert environment["libraries"]["torch"] and environment["libraries"]["numpy"]
    assert set(environment["libraries"]) >= {"scipy", "torchvision", "lpips"}


def test_a_classical_choice_from_another_cache_is_refused(cache, results, tmp_path):
    path = results / "classical_choice.json"
    choice = json.loads(path.read_text())
    choice["cache"] = "0123456789abcdef"
    path.write_text(json.dumps(choice))
    with pytest.raises(ValueError, match="classical_choice.json was made from"):
        chunk(cache, results, tmp_path / "models")
    assert not (results / "runs").exists()


def test_the_cost_file_follows_the_pipelines_and_the_cache(cache, results, tmp_path):
    models = tmp_path / "models"
    chunk(cache, results, models)
    first = json.loads((results / "cost.json").read_text())
    assert first["settings"]["cache"] == cache_fingerprint(cache)
    assert set(first["settings"]["pipelines"]) == set(FAMILIES)
    # a new choice for one family means new classical rows, so the file is made again
    path = results / "classical_choice.json"
    choice = json.loads(path.read_text())
    choice["choice"]["noise"]["pipeline"] = "identity"
    path.write_text(json.dumps(choice))
    chunk(cache, results, models, seed=1)
    second = json.loads((results / "cost.json").read_text())
    noise = next(r for r in second["rows"] if r.get("family") == "noise")
    assert noise["pipeline"] == "identity"
    assert second["settings"]["pipelines"]["noise"] == "identity"


def test_the_command_says_what_to_run_when_the_classical_files_are_missing(
    cache_path, tmp_path, capsys
):
    code = run_command(cache_path, tmp_path / "none", tmp_path / "m", "--ns", "4")
    assert code == 1
    assert "ir-restore-classical" in capsys.readouterr().out


def test_the_command_refuses_more_frames_than_the_pool_holds(
    cache_path, results, tmp_path, capsys
):
    code = run_command(
        cache_path, results, tmp_path / "m", "--ns", "500", "--seeds", "0"
    )
    assert code == 1
    assert "pool of 12" in capsys.readouterr().out
