import json

import pytest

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

METHODS = [
    ("degraded", None),
    ("classical", None),
    ("unet_l1", None),
    ("flow", 1),
    ("flow", 8),
]
BASE_PSNR = dict(zip(METHODS, (20.0, 22.0, 24.0, 24.5, 23.0), strict=True))
DETECTED = {("unet_l1", None): 0.60, ("flow", 1): 0.55, ("flow", 8): 0.70}
STABILITY = {
    ("clean", None): 0.02,
    ("degraded", None): 0.09,
    ("classical", None): 0.05,
    ("unet_l1", None): 0.04,
    ("flow_independent", 8): 0.06,
    ("flow_shared", 8): 0.03,
}


def settings(n, seed, **more):
    base = {"n_train": n, "seed": seed, "steps": 3, "ks": [1, 8], "quick": False}
    return (
        base | {"batch_size": 16, "crop": 128, "base": 32, "limit_frames": None} | more
    )


def image_rows(n, seed):
    rows = []
    for family in (*FAMILIES, "all"):
        for method, k in METHODS:
            # PSNR of N = 100 is 0.5 dB above N = 10, and each seed adds 1 dB
            psnr = BASE_PSNR[method, k] + (0.5 if n == 100 else 0.0) + seed
            rows.append(
                {"n_train": n, "seed": seed, "method": method, "K": k}
                | {"family": family, "n_frames": 8, "psnr": psnr}
                | {"ssim": 0.5 + 0.01 * seed}
            )
    return rows


def contrast_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "contrast": "flow_8 - unet_l1", "metric": "psnr"}
        | {"family": family, "mean": 1.0 + 0.1 * seed}
        | {"low": 0.5 + 0.1 * seed, "high": 1.5 + 0.1 * seed}
        for family in (*FAMILIES, "all")
    ]


def detection_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "method": method, "K": k, "family": family}
        | {"n_frames": 8, "map50": value + 0.02 * seed, "recall": 0.9}
        for family in FAMILIES
        for (method, k), value in DETECTED.items()
    ]


def stability_rows(n, seed):
    return [
        {"n_train": n, "seed": seed, "method": method, "K": k, "family": family}
        | {"n_pairs": 4, "flicker": value + 0.001 * seed}
        for family in FAMILIES
        for (method, k), value in STABILITY.items()
    ]


DETECTOR = {
    "clean": {"n_frames": 8, "map50": 0.9, "recall": 0.95},
    "rows": [
        {"method": method, "K": None, "family": family, "n_frames": 8}
        | {"map50": 0.895 if (method, family) == ("degraded", "stripe") else value}
        for family in FAMILIES
        for method, value in (("degraded", 0.5), ("classical", 0.6))
    ],
}
COST = {
    "settings": {"device": "cpu"},
    "rows": [
        {"method": "unet_l1", "K": None, "device": "cuda", "parameters": 2809537}
        | {"ms_per_frame": 3.25},
        {"method": "flow", "K": 8, "device": "cuda", "parameters": 2809825}
        | {"ms_per_frame": 26.0},
        {"method": "classical", "K": None, "family": "noise", "pipeline": "tv_0.1"}
        | {"device": "cpu", "parameters": None, "ms_per_frame": 4.9},
    ],
}


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "runs").mkdir()
    for n in (10, 100):
        for seed in (0, 1, 2):
            run = {
                "settings": settings(n, seed),
                "rows": image_rows(n, seed),
                "contrasts": contrast_rows(n, seed),
                "detection": detection_rows(n, seed) if n == 100 else [],
                "stability": stability_rows(n, seed) if n == 100 else [],
            }
            (tmp_path / "runs" / f"N{n}_s{seed}.json").write_text(json.dumps(run))
    (tmp_path / "detector.json").write_text(json.dumps(DETECTOR))
    (tmp_path / "cost.json").write_text(json.dumps(COST))
    return tmp_path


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


def test_table_1_gives_mean_and_sd_over_seeds_per_size_and_method(folder):
    text = tables(folder)
    # PSNR of unet_l1: 24 + 0.5 + {0, 1, 2} has mean 25.5 and sd 1; SSIM 0.5 + 0.01 s
    assert "| 100 | unet_l1 | 3 | 25.50 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    assert "| 10 | degraded | 3 | 21.00 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    lines = [line for line in text.splitlines() if line.startswith("| 100 | ")]
    first_table = lines[:5]
    labels = [line.split(" | ")[1] for line in first_table]
    assert labels == ["degraded", "classical", "unet_l1", "flow_1", "flow_8"]


def test_table_2_lists_every_family_at_the_chosen_size(folder):
    text = tables(folder)
    assert "| stripe | flow_8 | 24.50 ± 1.00 | 0.5100 ± 0.0100 | not run |" in text
    assert "| mixed | degraded | 21.50 ± 1.00 |" in text
    other = tables(folder, detail_n=10)
    assert "| noise | classical | 23.00 ± 1.00 |" in other


def test_table_3_gives_the_mean_difference_and_the_range_of_the_interval_ends(folder):
    text = tables(folder)
    expected = "| 100 | flow_8 - unet_l1 | psnr | all | 3 | 1.100 "
    expected += "| 0.500 to 0.700 | 1.500 to 1.700 |"
    assert expected in text
    assert "| 10 | flow_8 - unet_l1 | psnr | all | 3 | 1.100 |" in text
    assert (
        "| 100 | flow_8 - unet_l1 | psnr | blur | 3 | 1.100 |" in text.split("3b.")[1]
    )


def test_table_4_shows_the_map_and_the_recovered_share(folder):
    text = tables(folder).split("## 4.")[1].split("## 5.")[0]
    # unet_l1 map 0.60 + 0.02 s over seeds 0, 1, 2 has mean 0.62 and sd 0.02
    assert (
        "| noise | 0.900 | 0.500 | 0.600 "
        "| 0.620 ± 0.020 | 0.570 ± 0.020 | 0.720 ± 0.020 |" in text
    )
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
