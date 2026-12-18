import io
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from ir_restore.data import (
    Archive,
    boxes_of,
    build_cache,
    cache_fingerprint,
    choose_annotation,
    clip_pairs,
    draw_training_frames,
    find_annotations,
    find_frames,
    fingerprint,
    load_cache,
    main,
    parse_name,
    plan_splits,
    read_frame,
    read_voc,
    scale_boxes,
    scenes_of,
    select_indices,
    to_tensor,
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


def test_the_training_draw_follows_the_stated_numpy_call():
    pool = np.arange(50, dtype=np.uint8).reshape(50, 1, 1)
    positions, frames = draw_training_frames(pool, 10, seed=3)
    expected = np.random.default_rng(3).choice(50, 10, replace=False)
    assert positions.tolist() == expected.tolist()
    assert frames[:, 0, 0].tolist() == expected.tolist()


def test_the_training_draw_has_no_repeats_and_a_full_draw_is_a_permutation():
    pool = np.zeros((40, 2, 2), dtype=np.uint8)
    positions, frames = draw_training_frames(pool, 40, seed=0)
    assert sorted(positions.tolist()) == list(range(40))
    assert frames.shape == (40, 2, 2)
    assert len(set(draw_training_frames(pool, 25, seed=1)[0].tolist())) == 25


def test_the_training_draw_depends_on_the_seed_only():
    pool = np.zeros((100, 1, 1), dtype=np.uint8)
    first = draw_training_frames(pool, 10, seed=0)[0]
    assert draw_training_frames(pool, 10, seed=0)[0].tolist() == first.tolist()
    assert draw_training_frames(pool, 10, seed=1)[0].tolist() != first.tolist()


def test_the_training_draw_refuses_more_frames_than_the_pool_holds():
    with pytest.raises(ValueError, match="pool of 5"):
        draw_training_frames(np.zeros((5, 1, 1), dtype=np.uint8), 6, seed=0)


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


SETTINGS = {"test_count": 16, "clip_count": 10}


def voc_bytes(frame):
    boxes = [(8, 6, 24, 30)] + ([(40, 12, 56, 36)] if frame % 3 == 0 else [])
    objects = "".join(
        f"<object><name>person</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for a, b, c, d in boxes
    )
    size = "<size><width>64</width><height>48</height></size>"
    return f"<annotation>{size}{objects}</annotation>".encode()


def tiny_members(layout, train, test, annotated=True):
    """Archive members; the grey level of a frame is 10 + frame + 40 * (scene % 5)."""
    members = {}
    for split, names in (("train", train), ("test", test)):
        for name in names:
            scene, frame = parse_name(name)
            image = png_bytes(
                np.full((48, 64), 10 + frame + 40 * (scene % 5), np.uint8)
            )
            if layout == "raw":
                members[f"LLVIP/infrared/{split}/{name}.png"] = image
                members[f"LLVIP/visible/{split}/{name}.png"] = image
                annotation = f"LLVIP/Annotations/{name}.xml"
            else:
                members[f"llvip/{split}/thermal/{name}.png"] = image
                members[f"llvip/{split}/rgb/{name}.png"] = image
                annotation = f"llvip/{split}/annotations/{name}.xml"
            if annotated:
                members[annotation] = voc_bytes(frame)
    return members


def write_zip(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def write_folder(path, members):
    for name, content in members.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(content)
    return path


@pytest.fixture
def raw_zip(tmp_path):
    train, test = small_splits()
    return write_zip(tmp_path / "llvip.zip", tiny_members("raw", train, test))


def test_cache_holds_the_planned_sets(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    cache = load_cache(out)
    train, test = small_splits()
    assert cache["pool_frames"].shape == (22, 32, 32)
    assert cache["val_frames"].shape == (3, 32, 32)
    assert cache["test_frames"].shape == (16, 32, 32)
    assert cache["clip_a"].shape == cache["clip_b"].shape == (10, 32, 32)
    assert all(cache[k].dtype == np.uint8 for k in cache if k.endswith("frames"))
    assert cache["pool_names"].tolist() == train[::6]
    assert cache["val_names"].tolist() == [train[3], train[63], train[123]]
    assert not set(cache["pool_names"]) & set(cache["val_names"])
    # scene 1 frame 1 is 10 + 1 + 40 and scene 1 frame 7 is 10 + 7 + 40
    assert np.unique(cache["pool_frames"][0]).tolist() == [51]
    assert np.unique(cache["pool_frames"][1]).tolist() == [57]
    assert cache["meta"]["size"] == 32
    assert cache["meta"]["planned"]["pool"] == 22
    assert cache["meta"]["counts"]["test"] == 40


def test_cache_holds_no_pickled_objects(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    with np.load(out, allow_pickle=False) as stored:
        assert all(stored[key].dtype != object for key in stored.files)


def test_boxes_are_rescaled_and_indexed_by_offsets(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    cache = load_cache(out)
    for split in ("pool", "test"):
        offsets = cache[f"{split}_offsets"]
        assert offsets[0] == 0 and offsets[-1] == len(cache[f"{split}_boxes"])
        assert offsets.tolist() == sorted(offsets.tolist())
        for i, name in enumerate(cache[f"{split}_names"]):
            # sizes 64 x 48 -> 32 x 32 scale x by 1/2 and y by 2/3
            expected = [[4, 4, 12, 20]]
            if parse_name(name)[1] % 3 == 0:
                expected.append([20, 8, 28, 24])
            assert boxes_of(cache, split, i).tolist() == expected


def test_clip_pairs_in_the_cache_are_consecutive_frames_of_one_scene(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    cache = load_cache(out)
    assert cache["clip_names"].shape == (10, 2)
    for (first, second), a, b in zip(
        cache["clip_names"], cache["clip_a"], cache["clip_b"], strict=True
    ):
        (scene_a, frame_a), (scene_b, frame_b) = parse_name(first), parse_name(second)
        assert scene_a == scene_b and frame_b == frame_a + 1
        # the grey level of these frames grows by one with the frame number
        assert int(b[0, 0]) == int(a[0, 0]) + 1


def test_a_prepared_folder_gives_the_same_cache(raw_zip, tmp_path):
    train, test = small_splits()
    folder = write_folder(tmp_path / "prepared", tiny_members("prepared", train, test))
    build_cache(raw_zip, tmp_path / "raw.npz", size=32, **SETTINGS)
    build_cache(folder, tmp_path / "prepared.npz", size=32, **SETTINGS)
    raw, prepared = (
        load_cache(tmp_path / "raw.npz"),
        load_cache(tmp_path / "prepared.npz"),
    )
    assert raw.keys() == prepared.keys()
    for key in raw:
        if key != "meta":
            assert np.array_equal(raw[key], prepared[key]), key


def test_dry_run_writes_nothing_and_prints_the_counts(raw_zip, tmp_path, capsys):
    out = tmp_path / "cache.npz"
    code = main(["--source", str(raw_zip), "--output", str(out), "--dry-run"])
    text = capsys.readouterr().out
    assert code == 0
    assert not out.exists()
    assert "train 130, test 40" in text
    assert "annotation files: 170" in text
    assert "pool 22, val 3, test 40, clips 37" in text
    assert "dry run" in text


def test_dry_run_keeps_the_archive_test_count_apart_from_the_planned_one(
    raw_zip, tmp_path, capsys
):
    out = tmp_path / "cache.npz"
    argv = ["--source", str(raw_zip), "--output", str(out), "--dry-run"]
    assert main([*argv, "--test-count", "16"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "infrared frames: train 130, test 40" in lines
    planned = next(line for line in lines if line.startswith("planned sets:"))
    assert "test 16" in planned and "test 40" not in planned


def test_missing_infrared_frames_are_reported_with_counts(tmp_path, capsys):
    members = {
        k: v for k, v in tiny_members("raw", *small_splits()).items() if "visible" in k
    }
    zipped = write_zip(tmp_path / "wrong.zip", members)
    code = main(["--source", str(zipped), "--output", str(tmp_path / "x.npz")])
    text = capsys.readouterr().out
    assert code == 1
    assert "infrared frames: train 0, test 0" in text
    assert "problem: no infrared train frames" in text
    assert not (tmp_path / "x.npz").exists()


def test_a_source_without_annotation_files_is_a_problem(tmp_path, capsys):
    members = tiny_members("raw", *small_splits(), annotated=False)
    code = main(["--source", str(write_zip(tmp_path / "a.zip", members))])
    assert code == 1
    assert "problem: no annotation files" in capsys.readouterr().out


def test_frames_without_an_annotation_are_a_problem_unless_allowed(tmp_path, capsys):
    train, test = small_splits()
    members = tiny_members("raw", train, test)
    del members[f"LLVIP/Annotations/{train[6]}.xml"]
    source = write_zip(tmp_path / "gap.zip", members)
    out = tmp_path / "cache.npz"
    argv = ["--source", str(source), "--output", str(out), "--size", "32"]
    argv += ["--test-count", "16", "--clip-count", "10"]
    assert main(argv) == 1
    text = capsys.readouterr().out
    assert "problem: 1 pool frames have no annotation file" in text
    assert "--allow-missing-annotations" in text
    assert not out.exists()
    assert main([*argv, "--allow-missing-annotations"]) == 0
    assert "warning: 1 pool frames have no annotation file and get no boxes" in (
        capsys.readouterr().out
    )
    assert load_cache(out)["meta"]["allow_missing_annotations"] is True


def test_frames_without_an_annotation_get_no_boxes_and_a_warning(tmp_path):
    train, test = small_splits()
    members = tiny_members("raw", train, test)
    del members[f"LLVIP/Annotations/{train[6]}.xml"]
    source = write_zip(tmp_path / "gap.zip", members)
    info = build_cache(
        source,
        tmp_path / "cache.npz",
        size=32,
        allow_missing_annotations=True,
        **SETTINGS,
    )
    assert info["warnings"] == [
        "1 pool frames have no annotation file and get no boxes"
    ]
    cache = load_cache(tmp_path / "cache.npz")
    assert boxes_of(cache, "pool", 1).shape == (0, 4)
    assert boxes_of(cache, "pool", 0).shape == (1, 4)


def test_a_name_in_both_splits_is_a_problem(tmp_path, capsys):
    train, test = small_splits()
    members = tiny_members("raw", train, sorted([*test, train[0]]))
    source = write_zip(tmp_path / "dup.zip", members)
    code = main(["--source", str(source), "--output", str(tmp_path / "x.npz")])
    assert code == 1
    text = capsys.readouterr().out
    assert (
        f"problem: 1 frame names are in both train and test, for example {train[0]}"
        in text
    )
    assert not (tmp_path / "x.npz").exists()


def test_a_scene_in_both_splits_is_reported_but_does_not_stop_the_build(
    tmp_path, capsys
):
    train, test = small_splits()
    members = tiny_members("raw", train, test + names_of((3, range(40, 43))))
    source = write_zip(tmp_path / "scenes.zip", members)
    code = main(["--source", str(source), "--dry-run"])
    assert code == 0
    text = capsys.readouterr().out
    assert "warning: scenes 03 have frames in both train and test" in text
    clean = write_zip(tmp_path / "clean.zip", tiny_members("raw", train, test))
    assert main(["--source", str(clean), "--dry-run"]) == 0
    assert "scenes" not in capsys.readouterr().out


def test_a_pool_frame_equal_to_a_test_frame_is_refused(tmp_path):
    train, test = small_splits()
    members = tiny_members("raw", train, test)
    # the first pool frame and the first test frame now have the same pixels
    members[f"LLVIP/infrared/test/{test[0]}.png"] = members[
        f"LLVIP/infrared/train/{train[0]}.png"
    ]
    source = write_zip(tmp_path / "leak.zip", members)
    with pytest.raises(ValueError, match="1 pool or validation frames are pixel"):
        build_cache(source, tmp_path / "cache.npz", size=32, **SETTINGS)
    assert not (tmp_path / "cache.npz").exists()


def test_a_pool_frame_equal_to_a_clip_only_frame_is_refused(tmp_path):
    train, test = small_splits()
    plan = plan_splits(train, test, **SETTINGS)
    # the clip pairs come from all the test names, most of them outside the test set
    clip_only = sorted(
        {name for pair in plan["clips"] for name in pair} - set(plan["test"])
    )
    assert clip_only
    members = tiny_members("raw", train, test)
    members[f"LLVIP/infrared/test/{clip_only[0]}.png"] = members[
        f"LLVIP/infrared/train/{train[0]}.png"
    ]
    source = write_zip(tmp_path / "leak.zip", members)
    with pytest.raises(ValueError, match="pixel for pixel"):
        build_cache(source, tmp_path / "cache.npz", size=32, **SETTINGS)


def test_the_cache_records_a_fingerprint_of_its_content(raw_zip, tmp_path):
    build_cache(raw_zip, tmp_path / "a.npz", size=32, **SETTINGS)
    build_cache(raw_zip, tmp_path / "b.npz", size=32, **SETTINGS)
    first, second = load_cache(tmp_path / "a.npz"), load_cache(tmp_path / "b.npz")
    stored = cache_fingerprint(first)
    assert len(stored) == 16 and stored == cache_fingerprint(second)
    arrays = {key: value for key, value in first.items() if key != "meta"}
    assert fingerprint(arrays) == stored


def test_the_fingerprint_follows_pixels_order_and_names(raw_zip, tmp_path):
    build_cache(raw_zip, tmp_path / "a.npz", size=32, **SETTINGS)
    cache = load_cache(tmp_path / "a.npz")
    arrays = {key: value for key, value in cache.items() if key != "meta"}
    base = fingerprint(arrays)
    pixel = {**arrays, "test_frames": arrays["test_frames"].copy()}
    pixel["test_frames"][3, 0, 0] ^= 1
    swapped = {**arrays, "pool_frames": arrays["pool_frames"][::-1].copy()}
    renamed = {**arrays, "test_names": arrays["test_names"][::-1].copy()}
    assert (
        len({base, fingerprint(pixel), fingerprint(swapped), fingerprint(renamed)}) == 4
    )


def test_a_cache_whose_arrays_changed_is_refused(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    with np.load(out) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays["test_frames"] = arrays["test_frames"].copy()
    arrays["test_frames"][0, 0, 0] ^= 1
    edited = tmp_path / "edited.npz"
    np.savez_compressed(edited, **arrays)
    with pytest.raises(ValueError, match="does not match its fingerprint"):
        load_cache(edited)
    # the check also covers the arrays that were not asked for
    with pytest.raises(ValueError, match="does not match its fingerprint"):
        load_cache(edited, ["val_frames"])
    assert load_cache(out, ["val_frames"])["val_frames"].shape == (3, 32, 32)


def test_an_old_cache_without_a_fingerprint_is_refused():
    with pytest.raises(ValueError, match="fingerprint"):
        cache_fingerprint({"meta": {}})


def test_scenes_of_reads_the_first_two_digits_or_gives_none():
    assert scenes_of(["010001", "190004", np.str_("190005")]) == [1, 19, 19]
    assert scenes_of(["010001", "test0001"]) is None


def test_the_output_file_must_end_in_npz(raw_zip, tmp_path):
    with pytest.raises(ValueError, match="npz"):
        build_cache(raw_zip, tmp_path / "cache.bin", size=32)


def test_main_writes_the_cache(raw_zip, tmp_path, capsys):
    out = tmp_path / "out" / "cache.npz"
    code = main(
        ["--source", str(raw_zip), "--output", str(out), "--size", "32"]
        + ["--test-count", "16", "--clip-count", "10"]
    )
    assert code == 0
    assert out.exists()
    assert f"wrote {out}" in capsys.readouterr().out


def test_to_tensor_gives_a_float_batch_in_the_unit_range():
    frames = np.array([[[0, 51], [102, 255]]], dtype=np.uint8)
    batch = to_tensor(frames)
    assert batch.shape == (1, 1, 2, 2)
    assert batch.dtype == torch.float32
    assert batch[0, 0].flatten().tolist() == pytest.approx([0.0, 0.2, 0.4, 1.0])


def test_load_cache_can_read_selected_arrays_only(raw_zip, tmp_path):
    out = tmp_path / "cache.npz"
    build_cache(raw_zip, out, size=32, **SETTINGS)
    cache = load_cache(out, keys=["val_frames"])
    assert sorted(cache) == ["meta", "val_frames"]
