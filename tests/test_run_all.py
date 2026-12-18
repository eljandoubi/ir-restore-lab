import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_all.sh"
COMMANDS = [
    "ir-restore-prepare",
    "ir-restore-classical",
    "ir-restore-detector",
    "ir-restore-run",
    "ir-restore-report",
    "ir-restore-figures",
]


@pytest.fixture
def stubs(tmp_path):
    """Stand-ins for the console scripts that only log their arguments."""
    folder, log = tmp_path / "bin", tmp_path / "calls.log"
    folder.mkdir()
    for name in COMMANDS:
        path = folder / name
        path.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\n')
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return folder, log


def run_script(stubs_folder, *args):
    # the folder of the running interpreter comes second, so python3 has numpy and PIL
    path = os.pathsep.join(
        [str(stubs_folder), str(Path(sys.executable).parent), os.environ["PATH"]]
    )
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=os.environ | {"PATH": path},
    )


def calls(log):
    return log.read_text().splitlines()


def test_the_script_is_valid_bash():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_help_describes_the_modes(stubs):
    done = run_script(stubs[0], "--help")
    assert done.returncode == 0
    assert "--quick" in done.stdout and "--source" in done.stdout


def test_an_unknown_option_is_refused(stubs):
    done = run_script(stubs[0], "--bogus")
    assert done.returncode == 2
    assert "unknown option: --bogus" in done.stderr


def test_a_full_run_needs_a_source(stubs):
    done = run_script(stubs[0])
    assert done.returncode == 2
    assert "--source is required" in done.stderr


def test_the_full_run_uses_the_settings_of_the_study(stubs, tmp_path):
    folder, log = stubs
    done = run_script(
        folder,
        *["--source", "LLVIP.zip", "--out", "R", "--data", "D", "--models", "M"],
    )
    assert done.returncode == 0, done.stderr
    assert calls(log) == [
        "ir-restore-prepare --source LLVIP.zip --output D/llvip256.npz",
        "ir-restore-classical --cache D/llvip256.npz --out R",
        "ir-restore-detector --cache D/llvip256.npz "
        "--classical-choice R/classical_choice.json --out R "
        "--model M/detector.pt --iterations 1500",
        "ir-restore-run --cache D/llvip256.npz --out R --detector M/detector.pt "
        "--model-dir M --ns 10 100 1000 --seeds 0 1 2 --steps 3000 --ks 1 2 4 8",
        "ir-restore-report --results R",
        "ir-restore-figures --cache D/llvip256.npz --models M --out R",
    ]


def test_the_quick_run_makes_its_archive_and_uses_tiny_settings(stubs, tmp_path):
    folder, log = stubs
    data = tmp_path / "data"
    done = run_script(folder, "--quick", "--data", str(data))
    assert done.returncode == 0, done.stderr
    assert (data / "smoke.zip").exists()
    lines = calls(log)
    cache = f"{data}/smoke64.npz"
    assert lines[0] == (
        f"ir-restore-prepare --source {data}/smoke.zip --output {cache} "
        "--size 64 --test-count 12 --clip-count 6"
    )
    assert (
        lines[1]
        == f"ir-restore-classical --cache {cache} --out results_quick --no-lpips"
    )
    assert lines[2].endswith(
        "--model models_quick/detector.pt --iterations 3 --train-frames 12 "
        "--batch-size 2 --min-size 64 --no-pretrained"
    )
    assert lines[3].endswith(
        "--ns 4 --seeds 0 1 --steps 6 --ks 1 2 --detect-n 4 --stability-n 4 "
        "--no-lpips --quick"
    )
    assert lines[4] == "ir-restore-report --results results_quick --detail-n 4"
    assert lines[5].endswith("--n 4 --ks 1 2 --crop 32")


def test_a_failing_step_stops_the_sequence(stubs):
    folder, log = stubs
    (folder / "ir-restore-classical").write_text(
        f'#!/bin/sh\necho "ir-restore-classical" >> "{log}"\nexit 3\n'
    )
    done = run_script(folder, "--source", "LLVIP.zip")
    assert done.returncode == 3
    assert [line.split()[0] for line in calls(log)] == [
        "ir-restore-prepare",
        "ir-restore-classical",
    ]


def test_missing_commands_are_named(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    done = subprocess.run(
        ["bash", str(SCRIPT), "--source", "x.zip"],
        capture_output=True,
        text=True,
        env=os.environ | {"PATH": f"{empty}:/usr/bin:/bin"},
    )
    assert done.returncode == 1
    assert "ir-restore-prepare not found" in done.stderr
