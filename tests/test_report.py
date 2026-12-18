import json

import pytest
from helpers import write_results

from ir_restore.degrade import FAMILIES
from ir_restore.report import (
    average,
    build_tables,
    load_results,
    main,
    mean_sd,
    share,
    span,
)


@pytest.fixture
def folder(tmp_path):
    return write_results(tmp_path)


def tables(folder, detail_n=100):
    return build_tables(load_results(folder), detail_n)


def test_the_number_formats_follow_the_stated_rules():
    assert mean_sd([24.0, 25.0, 26.0], 2) == "25.00 ± 1.00"
    assert mean_sd([24.0], 2) == "24.00"
    assert mean_sd([], 2) == "not run"
    assert span([0.5, 0.6, 0.7], 3) == "0.500 to 0.700"
    assert span([0.5, 0.5], 3) == "0.500"
    assert span([0.5004, 0.5], 3) == "0.500"
    assert average([1.0, None, 3.0]) == 2.0
    assert average([None]) is None


def test_the_share_follows_the_gap_rule():
    assert share(0.6, 0.5, 0.9) == pytest.approx(0.25)
    # a gap of 0.019 is below the 0.02 rule, a gap of 0.02 is not
    assert share(0.6, 0.5, 0.519) is None
    assert share(0.5, 0.5, 0.52) == 0.0
    assert share(None, 0.5, 0.9) is None
    # 0.12 - 0.10 is 0.01999999999999999 in floating point, and still a gap of 0.02
    assert share(0.13, 0.10, 0.12) == pytest.approx(1.5)


def test_table_1_gives_mean_and_sd_over_seeds_per_size_and_method(folder):
    text = tables(folder)
    # PSNR of unet_l1: 24 + 0.5 + {0, 1, 2} has mean 25.5 and sd 1; SSIM 0.5 + 0.01 s
    assert "| 100 | unet_l1 | 3 | 25.50 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    assert "| 10 | degraded | 3 | 21.00 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    lines = [line for line in text.splitlines() if line.startswith("| 100 | ")]
    labels = [line.split(" | ")[1] for line in lines[:5]]
    assert labels == ["degraded", "classical", "unet_l1", "flow_1", "flow_8"]


def test_table_2_lists_every_family_at_the_chosen_size(folder):
    text = tables(folder)
    assert "| stripe | flow_8 | 24.50 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    assert "| mixed | degraded | 21.50 ± 1.00 |" in text
    other = tables(folder, detail_n=10)
    assert "| noise | classical | 23.00 ± 1.00 |" in other


def test_table_3_gives_the_mean_difference_and_the_range_of_the_interval_ends(folder):
    text = tables(folder)
    expected = "| 100 | flow_8 - unet_l1 | psnr | all | 3 | 8 | 1.100 "
    expected += "| 0.500 to 0.700 | 1.500 to 1.700 |"
    assert expected in text
    assert "| 10 | flow_8 - unet_l1 | psnr | all | 3 | 8 | 1.100 |" in text
    assert (
        "| 100 | flow_8 - unet_l1 | psnr | blur | 3 | 8 | 1.100 |"
        in text.split("3b.")[1]
    )
    assert "draws whole test scenes" in text


def test_table_3_says_so_when_a_chunk_recorded_no_scenes(folder):
    for path in (folder / "runs").glob("N*.json"):
        run = json.loads(path.read_text())
        for row in run["contrasts"]:
            del row["scenes"]
        path.write_text(json.dumps(run))
    assert "| 100 | flow_8 - unet_l1 | psnr | all | 3 | not recorded |" in tables(
        folder
    )


def test_table_4_shows_the_map_and_the_recovered_share(folder):
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    # unet_l1 map 0.60 + 0.02 s over seeds 0, 1, 2 has mean 0.62 and sd 0.02
    expected = "| noise | 0.900 | 0.500 | 0.600 "
    expected += "| 0.620 ± 0.020 | 0.570 ± 0.020 | 0.720 ± 0.020 |"
    assert expected in text
    # classical (0.6 - 0.5) / (0.9 - 0.5) = 0.25; unet_l1 shares 0.25, 0.30, 0.35
    assert "| noise | 0.250 | 0.300 ± 0.050 |" in text
    # the stripe degraded map is 0.895, so the gap to 0.9 is below 0.02
    assert "| stripe | not defined | not defined | not defined | not defined |" in text


def test_table_4_all_row_averages_the_families_before_the_rule(folder):
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    # degraded mean (0.5 + 0.895 + 0.5 + 0.5 + 0.5) / 5 = 0.579
    assert "| all | 0.900 | 0.579 | 0.600 |" in text
    # classical share (0.600 - 0.579) / (0.900 - 0.579) = 0.0654
    assert "| all | 0.065 |" in text


def test_table_5_gives_flicker_over_families_then_seeds(folder):
    text = tables(folder).split("## 5.")[1].split("## 6.")[0]
    assert "| clean frames (floor) | 0.0210 ± 0.0010 |" in text
    assert "| flow_8, independent noise | 0.0610 ± 0.0010 |" in text
    assert "| flow_8, shared noise | 0.0310 ± 0.0010 |" in text


def test_table_6_lists_parameters_and_milliseconds(folder):
    text = tables(folder).split("## 6.")[1]
    assert "| unet_l1 | cuda | 2,809,537 | 3.25 |" in text
    assert "| classical (tv_0.1), noise | cpu | none | 4.90 |" in text


def test_missing_pieces_print_as_not_run_and_never_as_zeros(tmp_path):
    (tmp_path / "runs").mkdir()
    text = build_tables(load_results(tmp_path), 100)
    assert text.count("not run") == 7
    assert "0.00" not in text


def test_the_baselines_of_the_classical_command_show_when_no_chunk_exists(tmp_path):
    rows = [
        {"method": method, "K": None, "family": family, "n_frames": 8, "psnr": value}
        | {"ssim": 0.5}
        for family in FAMILIES
        for method, value in (("degraded", 20.0), ("classical", 22.0))
    ]
    (tmp_path / "classical_rows.json").write_text(json.dumps({"rows": rows}))
    text = build_tables(load_results(tmp_path), 100)
    assert "Learned methods: not run." in text
    assert "| degraded | 20.00 | 0.5000 | not run |" in text
    assert "| classical | 22.00 | 0.5000 | not run |" in text


def test_a_run_without_detection_rows_leaves_the_learned_columns_not_run(folder):
    for path in (folder / "runs").glob("N100_*.json"):
        run = json.loads(path.read_text())
        run["detection"] = []
        path.write_text(json.dumps(run))
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    assert "| noise | 0.900 | 0.500 | 0.600 | not run | not run | not run |" in text


def test_a_missing_detector_file_is_not_run(folder):
    (folder / "detector.json").unlink()
    assert "not run" in tables(folder).split("## 4.")[1].split("## 5.")[0]


def test_notes_warn_about_quick_runs_and_mixed_settings(folder):
    path = folder / "runs" / "N10_s0.json"
    run = json.loads(path.read_text())
    run["settings"]["quick"] = True
    run["settings"]["steps"] = 99
    path.write_text(json.dumps(run))
    text = tables(folder)
    assert "Note: some chunks were run in quick mode" in text
    assert "Note: chunks differ in steps, quick." in text


def test_the_command_writes_the_file_and_prints_the_same_text(folder, capsys):
    assert main(["--results", str(folder)]) == 0
    written = (folder / "tables.md").read_text()
    assert capsys.readouterr().out == written + "\n"
    assert written.startswith("# Results tables")


def test_the_command_refuses_a_folder_that_does_not_exist(tmp_path, capsys):
    assert main(["--results", str(tmp_path / "none")]) == 1
    assert "no folder" in capsys.readouterr().out


def stamp(folder, cache="aaaa", commit="1111111", detector_cache=None):
    """Write a cache fingerprint and a commit into every chunk and into the detector."""
    for path in (folder / "runs").glob("N*.json"):
        run = json.loads(path.read_text())
        run["settings"] |= {"cache": cache, "commit": commit}
        path.write_text(json.dumps(run))
    detector = json.loads((folder / "detector.json").read_text())
    detector["settings"] = {"cache": detector_cache or cache}
    (folder / "detector.json").write_text(json.dumps(detector))


def test_chunks_from_one_cache_and_one_version_give_no_note(folder):
    stamp(folder)
    assert "Note:" not in tables(folder)


def test_a_note_names_the_code_versions_when_chunks_come_from_several(folder):
    stamp(folder)
    path = folder / "runs" / "N10_s0.json"
    run = json.loads(path.read_text())
    run["settings"]["commit"] = "2222222222"
    path.write_text(json.dumps(run))
    text = tables(folder)
    assert (
        "Note: the chunks, the weights and the detector come from 2 code "
        "versions: 1111111, 2222222."
    ) in text


def test_reused_weights_and_the_detector_add_their_own_commits_to_the_note(folder):
    stamp(folder)
    path = folder / "runs" / "N100_s2.json"
    run = json.loads(path.read_text())
    run["trained_commit"] = {"regression": "3333333333", "flow": "1111111"}
    path.write_text(json.dumps(run))
    detector = json.loads((folder / "detector.json").read_text())
    detector["train"] = {"commit": "4444444444"}
    (folder / "detector.json").write_text(json.dumps(detector))
    assert "come from 3 code versions: 1111111, 3333333, 4444444." in tables(folder)


def test_a_note_says_when_the_sizes_have_different_numbers_of_seeds(folder):
    (folder / "runs" / "N10_s1.json").unlink()
    (folder / "runs" / "N10_s2.json").unlink()
    text = tables(folder)
    assert "Note: the training sizes have different numbers of seeds" in text
    assert "(N=10: 1, N=100: 3)" in text
    assert "| 10 | unet_l1 | 1 |" in text


def test_a_note_says_when_the_detector_comes_from_another_cache(folder):
    stamp(folder, detector_cache="bbbb")
    assert "were not all made from one cache" in tables(folder)


def test_a_note_says_when_chunks_come_from_two_caches(folder):
    stamp(folder)
    path = folder / "runs" / "N100_s1.json"
    run = json.loads(path.read_text())
    run["settings"]["cache"] = "cccc"
    path.write_text(json.dumps(run))
    text = tables(folder)
    assert "were not all made from one cache" in text
    assert "chunks differ in cache." in text


def test_table_4_is_not_built_from_baselines_that_scored_other_frames(folder):
    detector = json.loads((folder / "detector.json").read_text())
    detector["clean"]["n_frames"] = 500
    for row in detector["rows"]:
        row["n_frames"] = 500
    (folder / "detector.json").write_text(json.dumps(detector))
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    assert "not compared: detector.json scored [500] test frames" in text
    assert "and the chunks scored [8]" in text
    assert "0.620" not in text


def test_table_4_is_not_built_from_another_detector(folder):
    info = {"loss": {"last": 0.8}, "seconds": 300.0}
    for path in (folder / "runs").glob("N100_*.json"):
        run = json.loads(path.read_text())
        run["settings"]["detector"] = info
        path.write_text(json.dumps(run))
    detector = json.loads((folder / "detector.json").read_text())
    detector["train"] = {"loss": {"last": 0.9}, "seconds": 300.0}
    (folder / "detector.json").write_text(json.dumps(detector))
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    assert "not compared: detector.json describes another detector" in text
    detector["train"] = info
    (folder / "detector.json").write_text(json.dumps(detector))
    assert "0.620 ± 0.020" in tables(folder).split("## 4.")[1].split("## 5.")[0]


def test_table_5_says_how_much_of_the_frame_is_static_and_what_the_floor_is(folder):
    text = tables(folder).split("## 5.")[1].split("## 6.")[0]
    assert "The static pixels are 80% of each frame." in text
    assert "The clean pair sets the floor of the sensor itself." in text
    assert "a constant output has no flicker at all" in text
    for path in (folder / "runs").glob("N100_*.json"):
        run = json.loads(path.read_text())
        for row in run["stability"]:
            del row["static_share"]
        path.write_text(json.dumps(run))
    assert "static pixels are" not in tables(folder).split("## 5.")[1]


def test_table_5_says_so_when_only_one_seed_has_flicker_rows(folder):
    text = tables(folder).split("## 5.")[1].split("## 6.")[0]
    assert "Mean ± sd over seeds, with n - 1 in the sd." in text
    assert "no spread" not in text
    for seed in (1, 2):
        path = folder / "runs" / f"N100_s{seed}.json"
        run = json.loads(path.read_text())
        run["stability"] = []
        path.write_text(json.dumps(run))
    text = tables(folder).split("## 5.")[1].split("## 6.")[0]
    assert "over seeds" not in text
    assert "One seed has flicker rows, so there is no spread." in text
    assert "| clean frames (floor) | 0.0200 |" in text
    path = folder / "runs" / "N100_s0.json"
    run = json.loads(path.read_text())
    run["stability"] = []
    path.write_text(json.dumps(run))
    text = tables(folder).split("## 5.")[1].split("## 6.")[0]
    assert "spread" not in text and "over seeds" not in text


def test_the_cost_caption_follows_the_frame_size_the_file_records(folder):
    text = tables(folder).split("## 6.")[1]
    assert "milliseconds per 256 x 256 frame" in text
    assert "median duration of a call on a batch of 16 frames, divided by 16" in text
    cost = json.loads((folder / "cost.json").read_text())
    cost["settings"] |= {"frame_size": 64, "batch": 12}
    (folder / "cost.json").write_text(json.dumps(cost))
    text = tables(folder).split("## 6.")[1]
    assert "milliseconds per 64 x 64 frame" in text and "256 x 256" not in text
    del cost["settings"]["frame_size"], cost["settings"]["batch"]
    (folder / "cost.json").write_text(json.dumps(cost))
    assert "Parameters and milliseconds per frame," in tables(folder)


def test_a_note_keeps_dirty_commits_and_reads_the_detector_commit(folder):
    stamp(folder)
    path = folder / "runs" / "N100_s0.json"
    run = json.loads(path.read_text())
    run["settings"]["commit"] = "1111111aaaa+dirty"
    path.write_text(json.dumps(run))
    detector = json.loads((folder / "detector.json").read_text())
    detector["settings"]["commit"] = "deadbeef0000"
    (folder / "detector.json").write_text(json.dumps(detector))
    text = tables(folder)
    assert "come from 3 code versions: 1111111, 1111111+dirty, deadbee." in text
    assert "Note: some files were made from uncommitted edits: 1111111+dirty." in text


def test_every_flow_step_count_of_the_rows_is_a_row_of_tables_1_and_2(folder):
    for path in (folder / "runs").glob("N100_*.json"):
        run = json.loads(path.read_text())
        extra = [dict(row, K=16) for row in run["rows"] if row["K"] == 8]
        run["rows"] += extra
        path.write_text(json.dumps(run))
    text = tables(folder)
    assert "| 100 | flow_16 | 3 |" in text
    assert "| stripe | flow_16 |" in text.split("## 2.")[1].split("## 3.")[0]
    assert "| 10 | flow_16 |" not in text


def test_table_3_warns_that_few_scenes_give_a_narrow_interval(folder):
    assert "tends to be too narrow" in tables(folder).split("## 3.")[1].split("\n\n")[1]
