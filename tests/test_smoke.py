import json

from smoke_data import write_archive

from ir_restore.classical import main as classical
from ir_restore.data import main as prepare
from ir_restore.detect import main as detector
from ir_restore.figures import main as figures
from ir_restore.report import main as report
from ir_restore.run import main as run


def test_the_whole_chain_runs_on_a_tiny_archive(tmp_path):
    archive = write_archive(tmp_path / "smoke.zip")
    cache, out, models = tmp_path / "cache.npz", tmp_path / "results", tmp_path / "m"
    weights = models / "detector.pt"
    steps = [
        (
            prepare,
            ["--source", str(archive), "--output", str(cache), "--size", "64"]
            + ["--test-count", "12", "--clip-count", "6"],
        ),
        (classical, ["--cache", str(cache), "--out", str(out), "--no-lpips"]),
        (
            detector,
            ["--cache", str(cache), "--out", str(out), "--model", str(weights)]
            + ["--classical-choice", str(out / "classical_choice.json")]
            + ["--no-pretrained", "--min-size", "64", "--train-frames", "8"]
            + ["--iterations", "2", "--batch-size", "2"],
        ),
        (
            run,
            ["--cache", str(cache), "--out", str(out), "--model-dir", str(models)]
            + ["--ns", "2", "--seeds", "0", "--steps", "3", "--ks", "1", "2"]
            + ["--detector", str(weights), "--detect-n", "2", "--stability-n", "2"]
            + ["--no-lpips", "--quick"],
        ),
        (report, ["--results", str(out), "--detail-n", "2"]),
        (
            figures,
            ["--cache", str(cache), "--models", str(models), "--out", str(out)]
            + ["--n", "2", "--ks", "1", "2", "--crop", "32"],
        ),
    ]
    for command, args in steps:
        assert command(args) == 0, command.__module__

    assert json.loads((out / "detector.json").read_text())["clean"]["n_frames"] == 12
    chunk = json.loads((out / "runs" / "N2_s0.json").read_text())
    assert len(chunk["rows"]) == 5 * 6
    assert len(chunk["detection"]) == 3 * 5
    assert len(chunk["stability"]) == 6 * 5
    assert (out / "cost.json").exists()
    tables = (out / "tables.md").read_text()
    assert "| 2 | unet_l1 | 1 |" in tables
    assert "## 4. Detection, N = 2" in tables
    for name in ("restoration_grid.png", "metrics_vs_steps.png", "flicker.png"):
        assert (out / name).stat().st_size > 0
