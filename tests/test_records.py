import json
import subprocess

import pytest
import torch

from ir_restore.models import UNet
from ir_restore.records import (
    code_version,
    environment,
    load_weights,
    loss_summary,
    same_settings,
    save_weights,
    write_json,
)


def test_loss_summary_hand_values():
    losses = [float(step) for step in range(1, 201)]
    # the last 100 losses are 101 to 200, whose mean is 150.5
    assert loss_summary(losses) == {"first": 1.0, "last": 200.0, "mean_last_100": 150.5}


def test_loss_summary_of_a_short_run_averages_every_loss():
    assert loss_summary([2.0, 4.0]) == {"first": 2.0, "last": 4.0, "mean_last_100": 3.0}


def test_weights_come_back_with_their_settings(tmp_path):
    torch.manual_seed(0)
    model = UNet(in_channels=1, base=8)
    meta = {"kind": "regression", "ks": [1, 2], "note": None, "nested": {"base": 8}}
    path = tmp_path / "models" / "weights.pt"
    save_weights(model, path, meta)
    state, loaded = load_weights(path)
    assert loaded == meta
    assert state.keys() == model.state_dict().keys()
    assert all(
        torch.equal(state[key], value) for key, value in model.state_dict().items()
    )
    assert list(path.parent.iterdir()) == [path]


def test_a_weights_file_that_needs_pickle_is_refused(tmp_path):
    torch.save({"state_dict": {}, "meta": {"callable": print}}, tmp_path / "bad.pt")
    with pytest.raises(Exception, match="weights_only|Unsupported"):
        load_weights(tmp_path / "bad.pt")


def test_write_json_replaces_the_file_in_one_step(tmp_path):
    path = tmp_path / "a" / "b.json"
    write_json(path, {"x": [1, 2]})
    write_json(path, {"x": [3]})
    assert json.loads(path.read_text()) == {"x": [3]}
    assert list(path.parent.iterdir()) == [path]


def test_same_settings_ignores_the_commit_and_the_tuple_or_list_form():
    old = {"steps": 3, "ks": [1, 2], "commit": "abc"}
    assert same_settings(old, {"steps": 3, "ks": (1, 2), "commit": "def"})
    assert not same_settings(old, {"steps": 4, "ks": (1, 2), "commit": "abc"})
    assert not same_settings(old, {"steps": 3, "ks": (1, 2, 4)})


def run_git(folder, *args):
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_code_version_is_the_commit_and_marks_edited_files(tmp_path, monkeypatch):
    monkeypatch.delenv("IR_RESTORE_COMMIT", raising=False)
    run_git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one")
    run_git(tmp_path, "add", "a.txt")
    run_git(tmp_path, "commit", "-q", "-m", "first")
    commit = run_git(tmp_path, "rev-parse", "HEAD")
    assert code_version(tmp_path) == commit
    (tmp_path / "a.txt").write_text("two")
    assert code_version(tmp_path) == commit + "+dirty"


def test_code_version_without_a_repository_is_none(tmp_path, monkeypatch):
    monkeypatch.delenv("IR_RESTORE_COMMIT", raising=False)
    assert code_version(tmp_path) is None


def test_the_environment_can_name_the_commit(monkeypatch, tmp_path):
    monkeypatch.setenv("IR_RESTORE_COMMIT", "0123abc")
    assert code_version(tmp_path) == "0123abc"


def test_the_environment_names_python_the_libraries_and_the_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    found = environment()
    assert found["python"].count(".") == 2
    assert set(found["libraries"]) == {
        "torch",
        "torchvision",
        "torchmetrics",
        "lpips",
        "faster-coco-eval",
        "numpy",
        "scipy",
        "scikit-image",
        "pillow",
    }
    recorded = found["libraries"]["torch"].split("+")[0]
    assert recorded == torch.__version__.split("+")[0]
    assert "gpu" not in found
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"card {index}")
    assert environment()["gpu"] == "card 0"


def test_the_environment_leaves_a_missing_library_as_none(monkeypatch):
    from importlib import metadata

    real = metadata.version

    def version(name):
        if name == "lpips":
            raise metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(metadata, "version", version)
    assert environment()["libraries"]["lpips"] is None
