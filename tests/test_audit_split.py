import shutil
import zipfile

from audit_split import main, scene_counts
from smoke_data import write_archive

from ir_restore.data import build_cache


def test_scene_counts_read_the_first_two_digits_and_skip_other_names():
    assert scene_counts(["010001", "010002", "190001", "frame1"]) == {
        "01": 2,
        "19": 1,
    }


def test_a_clean_archive_and_its_cache_pass(tmp_path, capsys):
    archive = write_archive(tmp_path / "clean.zip")
    cache = tmp_path / "cache.npz"
    build_cache(archive, cache, size=32, test_count=16, clip_count=10)
    assert main(["--source", str(archive), "--cache", str(cache)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("archive train: 132 frames in 3 scenes {'01': 44")
    assert lines[1].startswith(
        "archive test: 48 frames in 2 scenes {'19': 24, '20': 24}"
    )
    assert "scenes in both splits: []" in lines
    assert "names in both splits: 0" in lines
    assert "cache pool: 22 frames, 22 pixel sets" in lines
    assert "cache pool and test: 0 frames with the same pixels" in lines
    assert "cache pool and the clip frames: 0 frames with the same pixels" in lines


def test_a_shared_scene_gives_exit_status_one(tmp_path, capsys):
    clean = write_archive(tmp_path / "clean.zip")
    cache = tmp_path / "cache.npz"
    build_cache(clean, cache, size=32, test_count=16, clip_count=10)
    shared = tmp_path / "shared.zip"
    shutil.copy(clean, shared)
    with zipfile.ZipFile(shared) as source, zipfile.ZipFile(shared, "a") as archive:
        # a test frame of scene 3, which also has training frames
        archive.writestr(
            "LLVIP/infrared/test/030099.jpg",
            source.read("LLVIP/infrared/test/190001.jpg"),
        )
    assert main(["--source", str(shared), "--cache", str(cache)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "scenes in both splits: ['03']" in lines
    assert "names in both splits: 0" in lines
