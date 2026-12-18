import io
import zipfile

import numpy as np
import pytest
from PIL import Image
from smoke_data import HEIGHT, WIDTH, frame_and_boxes, main, voc_text, write_archive

from ir_restore.data import Archive, find_annotations, find_frames, read_voc
from ir_restore.data import main as prepare


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    return write_archive(tmp_path_factory.mktemp("smoke") / "smoke.zip")


def test_the_archive_has_the_layout_of_the_real_one(archive):
    with Archive(archive) as opened:
        frames = find_frames(opened.names)
        annotations = find_annotations(opened.names)
    assert (len(frames["train"]), len(frames["test"])) == (132, 48)
    assert len(annotations) == 180
    assert "010001" in frames["train"] and "200024" in frames["test"]


def test_frames_are_jpeg_files_of_the_stated_size(archive):
    with zipfile.ZipFile(archive) as opened:
        data = opened.read("LLVIP/infrared/train/010001.jpg")
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "JPEG"
        assert image.size == (WIDTH, HEIGHT)
        assert image.mode == "L"


def test_the_boxes_surround_the_bright_figures():
    # the first figure of scene 1, frame 5 starts at 10 + 3 * 5 + 13 = 38
    image, boxes = frame_and_boxes(1, 5)
    assert boxes[0][:2] == (38, 44)
    left, top, right, bottom = boxes[0]
    inside = image[top:bottom, left:right].mean()
    beside = image[top:bottom, left - 12 : right - 12].mean()
    assert inside > 190 and beside < 120


def test_every_box_lies_inside_the_frame():
    for scene in (1, 2, 3, 19, 20):
        for number in range(1, 45):
            for left, top, right, bottom in frame_and_boxes(scene, number)[1]:
                assert 0 <= left < right <= WIDTH and 0 <= top < bottom <= HEIGHT


def test_the_annotation_text_is_read_back_by_the_voc_parser():
    boxes = [(38, 44, 46, 66), (60, 30, 68, 52)]
    parsed, size = read_voc(voc_text(boxes).encode())
    assert size == (WIDTH, HEIGHT)
    assert parsed.tolist() == [list(box) for box in boxes]


def test_the_same_scene_and_number_always_give_the_same_frame():
    first, _ = frame_and_boxes(2, 7)
    second, _ = frame_and_boxes(2, 7)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, frame_and_boxes(2, 8)[0])


def test_writing_twice_gives_the_same_bytes(tmp_path):
    one = write_archive(tmp_path / "a.zip", train_frames=3, test_frames=3)
    two = write_archive(tmp_path / "b.zip", train_frames=3, test_frames=3)
    assert one.read_bytes() == two.read_bytes()


def test_the_prepare_command_plans_the_expected_sets(archive, capsys):
    assert prepare(["--source", str(archive), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "infrared frames: train 132, test 48" in text
    assert "planned sets: pool 22, val 3, test 48, clips 46" in text


def test_the_command_prints_the_path_it_wrote(tmp_path, capsys):
    target = tmp_path / "out" / "tiny.zip"
    assert main(["--out", str(target)]) == 0
    assert capsys.readouterr().out.strip() == str(target)
    assert target.exists()
