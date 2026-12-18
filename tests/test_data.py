import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from ir_restore.data import (
    Archive,
    choose_annotation,
    find_annotations,
    find_frames,
    parse_name,
    read_frame,
    read_voc,
    scale_boxes,
)

VOC = b"""<annotation>
  <size><width>1280</width><height>1024</height><depth>3</depth></size>
  <object><name>person</name>
    <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>40</ymax></bndbox>
  </object>
  <object><name>person</name>
    <bndbox><xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax></bndbox>
  </object>
</annotation>"""


def test_parse_name_splits_scene_and_frame():
    assert parse_name("010001") == (1, 1)
    assert parse_name("190123") == (19, 123)


@pytest.mark.parametrize("stem", ["abc", "10001", "0100012", "01000a", ""])
def test_parse_name_refuses_other_names(stem):
    assert parse_name(stem) is None


def test_find_frames_in_the_original_layout():
    names = [
        "LLVIP/infrared/train/010001.jpg",
        "LLVIP/infrared/train/010002.jpg",
        "LLVIP/infrared/test/190001.jpg",
        "LLVIP/visible/train/010001.jpg",
        "LLVIP/Annotations/010001.xml",
        "__MACOSX/LLVIP/infrared/train/._010001.jpg",
        "LLVIP/infrared/train/._010003.jpg",
        "LLVIP/infrared/train/readme.txt",
    ]
    found = find_frames(names)
    assert found["train"] == {
        "010001": "LLVIP/infrared/train/010001.jpg",
        "010002": "LLVIP/infrared/train/010002.jpg",
    }
    assert found["test"] == {"190001": "LLVIP/infrared/test/190001.jpg"}


def test_find_frames_in_a_prepared_folder():
    names = [
        "train/thermal/010001.png",
        "train/rgb/010001.png",
        "test/thermal/190001.png",
    ]
    found = find_frames(names)
    assert list(found["train"]) == ["010001"]
    assert list(found["test"]) == ["190001"]


def test_folder_names_are_matched_without_regard_to_case():
    found = find_frames(["data/Infrared/Train/010001.JPG"])
    assert list(found["train"]) == ["010001"]


def test_the_original_layout_wins_when_both_are_present():
    names = ["train/thermal/010001.png", "x/infrared/train/010001.jpg"]
    assert find_frames(names)["train"]["010001"] == "x/infrared/train/010001.jpg"


def test_find_annotations_under_folders_named_annotation():
    names = [
        "LLVIP/Annotations/010001.xml",
        "root/test/annotations/190001.xml",
        "stuff/My_annotation_files/sub/190002.xml",
        "labels/010002.xml",
        "LLVIP/Annotations/._010003.xml",
        "LLVIP/Annotations/notes.txt",
    ]
    assert sorted(find_annotations(names)) == ["010001", "190001", "190002"]


def test_choose_annotation_prefers_the_folder_of_the_split():
    members = ["a/annotations/010001.xml", "b/train/annotations/010001.xml"]
    assert choose_annotation(members, "train") == "b/train/annotations/010001.xml"
    assert choose_annotation(members, "test") == "a/annotations/010001.xml"


def test_read_voc_hand_example():
    boxes, size = read_voc(VOC)
    assert size == (1280, 1024)
    assert boxes.tolist() == [[10, 20, 30, 40], [1, 2, 3, 4]]
    assert boxes.dtype == np.float32


def test_read_voc_without_objects_gives_no_boxes():
    boxes, size = read_voc(
        b"<annotation><size><width>8</width><height>4</height></size></annotation>"
    )
    assert boxes.shape == (0, 4)
    assert size == (8, 4)


@pytest.mark.parametrize(
    "data",
    [
        b"<!DOCTYPE annotation [<!ENTITY x 'y'>]><annotation/>",
        b"<annotation><object/></annotation>",
        b"<annotation><size><width>8</width></size></annotation>",
        b"not xml at all",
    ],
)
def test_read_voc_refuses_bad_files(data):
    with pytest.raises(ValueError):
        read_voc(data)


def test_scale_boxes_hand_values():
    boxes = np.array(
        [[640, 512, 1280, 1024], [1200, 900, 1300, 1100], [0, 0, 2, 100]],
        dtype=np.float32,
    )
    scaled = scale_boxes(boxes, (1280, 1024), 256)
    # factors are 256 / 1280 = 0.2 and 256 / 1024 = 0.25; the second box is clipped
    # to the frame and the third is 0.4 pixels wide, so it is dropped
    assert scaled.tolist() == [[128, 128, 256, 256], [240, 225, 256, 256]]


def test_scale_boxes_keeps_an_empty_set_empty():
    assert scale_boxes(np.zeros((0, 4), np.float32), (64, 48), 32).shape == (0, 4)


def png_bytes(array, mode=None):
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, format="PNG")
    return buffer.getvalue()


def test_zip_and_folder_sources_list_the_same_members(tmp_path):
    files = {"a/one.txt": b"1", "a/b/two.txt": b"22", "three.txt": b"333"}
    folder = tmp_path / "folder"
    with zipfile.ZipFile(tmp_path / "files.zip", "w") as archive:
        for name, content in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(content)
            archive.writestr(name, content)
        archive.writestr("a/empty_folder/", b"")
    with Archive(tmp_path / "files.zip") as zipped, Archive(folder) as plain:
        assert zipped.names == plain.names == sorted(files)
        for name, content in files.items():
            assert zipped.read(name) == plain.read(name) == content


def test_an_archive_must_be_a_folder_or_a_zip_file(tmp_path):
    (tmp_path / "notes.txt").write_text("not an archive")
    with pytest.raises(ValueError, match="neither"):
        Archive(tmp_path / "notes.txt")
    with pytest.raises(ValueError, match="neither"):
        Archive(tmp_path / "missing")


def test_read_frame_averages_cells_of_the_image():
    # 3 * row + column, so the means of the four 4 x 4 cells are 6, 10, 18 and 22
    ramp = (3 * np.arange(8)[:, None] + np.arange(8)[None, :]).astype(np.uint8)
    assert read_frame(png_bytes(ramp), size=2).tolist() == [[6, 10], [18, 22]]


def test_read_frame_turns_colour_into_grey():
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[..., 0] = 255
    # luma = 0.299 * 255 = 76.2
    assert read_frame(png_bytes(red), size=2).tolist() == [[76, 76], [76, 76]]


def test_read_frame_resizes_a_wide_image_to_a_square():
    wide = np.full((48, 64), 90, dtype=np.uint8)
    frame = read_frame(png_bytes(wide), size=32)
    assert frame.shape == (32, 32)
    assert frame.dtype == np.uint8
    assert np.unique(frame).tolist() == [90]
