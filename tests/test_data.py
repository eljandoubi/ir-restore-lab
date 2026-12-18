import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from ir_restore.data import (
    Archive,
    choose_annotation,
    clip_pairs,
    find_annotations,
    find_frames,
    parse_name,
    plan_splits,
    read_frame,
    read_voc,
    scale_boxes,
    select_indices,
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


def names_of(*scenes):
    return [f"{scene:02d}{frame:04d}" for scene, frames in scenes for frame in frames]


def test_clip_pairs_keep_consecutive_frames_of_one_scene():
    names = ["010001", "010002", "010004", "020001", "020002"]
    # 010002 and 010004 have a gap, 010004 and 020001 are in different scenes
    assert clip_pairs(names) == [("010001", "010002"), ("020001", "020002")]


def test_clip_pairs_refuse_a_scene_change_with_consecutive_numbers():
    assert clip_pairs(["010009", "020010"]) == []


def test_clip_pairs_sort_the_names_and_skip_other_files():
    names = ["020002", "010001", "readme", "010002", "020001", "1234"]
    assert clip_pairs(names) == [("010001", "010002"), ("020001", "020002")]


def test_clip_pairs_overlap_along_a_run():
    pairs = clip_pairs(["190001", "190002", "190003"])
    assert pairs == [("190001", "190002"), ("190002", "190003")]


def test_select_indices_hand_values():
    assert select_indices(10, 4).tolist() == [0, 3, 6, 9]
    assert select_indices(10, 1).tolist() == [0]
    assert select_indices(10, 0).tolist() == []
    assert select_indices(5, 10).tolist() == [0, 1, 2, 3, 4]


def test_select_indices_stay_distinct_when_nearly_all_are_kept():
    picks = select_indices(1001, 1000)
    assert len(set(picks.tolist())) == 1000
    assert picks[0] == 0 and picks[-1] == 1000


def small_splits():
    train = names_of((1, range(1, 51)), (2, range(1, 51)), (3, range(1, 31)))
    test = names_of((19, range(1, 21)), (20, range(1, 11)), (20, range(12, 22)))
    return train, test


def test_plan_splits_follow_the_rules_of_the_brief():
    train, test = small_splits()
    plan = plan_splits(train, test, test_count=16, clip_count=10)
    # 130 train frames: positions 0, 6, ..., 126 make 22 pool frames
    assert plan["pool"] == train[::6]
    assert len(plan["pool"]) == 22
    # positions 3, 63 and 123 are the ones with i % 60 == 3
    assert plan["val"] == [train[3], train[63], train[123]]
    assert not set(plan["pool"]) & set(plan["val"])
    assert len(plan["test"]) == 16
    assert plan["test"][0] == test[0] and plan["test"][-1] == test[-1]
    assert plan["test"] == sorted(plan["test"])
    # 19 pairs in scene 19 and 9 + 9 in scene 20 (frame 11 is missing) give 37 pairs
    assert len(clip_pairs(test)) == 37
    assert len(plan["clips"]) == 10
    assert plan["clips"][0] == clip_pairs(test)[0]
    assert plan["clips"][-1] == clip_pairs(test)[-1]


def test_plan_splits_refuse_an_overlap_of_pool_and_validation():
    train, test = small_splits()
    with pytest.raises(ValueError, match="overlap"):
        plan_splits(train, test, pool_stride=3)


def test_default_split_sizes_for_twelve_thousand_train_frames():
    train = names_of(*[(s, range(1, 669)) for s in range(1, 18)], (18, range(1, 670)))
    test = names_of(*[(s, range(1, 434)) for s in range(19, 26)], (26, range(1, 433)))
    assert (len(train), len(test)) == (12025, 3463)
    plan = plan_splits(train, test)
    # ceil(12025 / 6) pool frames, 3 + 60 k <= 12024 gives k = 0..200 validation frames
    assert len(plan["pool"]) == 2005
    assert len(plan["val"]) == 201
    assert len(plan["test"]) == 1000
    assert len(plan["clips"]) == 300
