"""Markdown tables of the study, built from the JSON files that the commands write."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ir_restore.degrade import FAMILIES
from ir_restore.run import mean_over_families, method_label

NOT_RUN = "not run"
NOT_DEFINED = "not defined"
NOT_RECORDED = "not recorded"
MIN_GAP = 0.02
BASELINES = (("degraded", None), ("classical", None))
DIGITS = {"psnr": 2, "ssim": 4, "lpips": 4}
TITLES = {"psnr": "PSNR (dB)", "ssim": "SSIM", "lpips": "LPIPS"}
SETTING_KEYS = (
    "steps",
    "batch_size",
    "crop",
    "base",
    "ks",
    "limit_frames",
    "quick",
    "lpips",
    "cache",
)


def load_results(folder) -> dict:
    """The files of a results folder as parsed JSON; a missing file is None."""
    folder = Path(folder)

    def read(name):
        path = folder / name
        return json.loads(path.read_text()) if path.exists() else None

    runs = [json.loads(p.read_text()) for p in (folder / "runs").glob("N*_s*.json")]
    runs.sort(key=lambda r: (r["settings"]["n_train"], r["settings"]["seed"]))
    return {
        "runs": runs,
        "classical": read("classical_rows.json"),
        "detector": read("detector.json"),
        "cost": read("cost.json"),
    }


def table(headers: list[str], rows: list[list[str]]) -> str:
    """A pipe table in markdown."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def mean_sd(values: list[float], digits: int) -> str:
    """`mean ± sd` over seeds, the mean alone for one value, `not run` for none."""
    if not values:
        return NOT_RUN
    mean = f"{np.mean(values):.{digits}f}"
    if len(values) < 2:
        return mean
    return f"{mean} ± {np.std(values, ddof=1):.{digits}f}"


def span(values: list[float], digits: int) -> str:
    """`low to high` over seeds; one number when both ends round alike."""
    if not values:
        return NOT_RUN
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low} to {high}"


def average(values: Iterable[float | None]) -> float | None:
    """Mean of the values that are not None, or None when there are none."""
    kept = [value for value in values if value is not None]
    return float(np.mean(kept)) if kept else None


def learned_methods(runs: list[dict]) -> tuple:
    """unet_l1 and every flow step count that the rows hold, in order."""
    steps = sorted(
        {row["K"] for run in runs for row in run["rows"] if row["method"] == "flow"}
    )
    return (("unet_l1", None), *(("flow", k) for k in steps))


def pick(runs, section: str, field: str, n=None, **match) -> list[float]:
    """Values of `field` in the matching rows of `section`, over the runs of size n."""
    return [
        row[field]
        for run in runs
        for row in run[section]
        if (n is None or row["n_train"] == n)
        and all(row.get(key) == value for key, value in match.items())
        and row.get(field) is not None
    ]


def per_run_mean(runs, section: str, field: str, n: int, **match) -> list[float]:
    """For each run of size n, the mean of `field` over the rows that match."""
    means = (average(pick([run], section, field, n, **match)) for run in runs)
    return [value for value in means if value is not None]


def short_commit(commit) -> str:
    """Seven characters of a commit hash, with +dirty kept when it is there."""
    text = str(commit)
    return text[:7] + ("+dirty" if text.endswith("+dirty") else "")


def settings_note(results: dict) -> str:
    """Warnings about chunks made in quick mode, or by other settings or inputs."""
    runs = results["runs"]
    notes = []
    if any(run["settings"].get("quick") for run in runs):
        notes.append("some chunks were run in quick mode with a tiny U-Net (smoke run)")
    seen = {
        key: {json.dumps(run["settings"].get(key)) for run in runs}
        for key in SETTING_KEYS
    }
    differing = [key for key, values in seen.items() if len(values) > 1]
    if differing:
        notes.append("chunks differ in " + ", ".join(differing))
    commits = {short_commit(run["settings"].get("commit")) for run in runs}
    for run in runs:
        trained = (run.get("trained_commit") or {}).values()
        commits |= {short_commit(commit) for commit in trained if commit}
    detector = results.get("detector") or {}
    for place in (detector.get("train"), detector.get("settings")):
        if (place or {}).get("commit"):
            commits.add(short_commit(place["commit"]))
    dirty = sorted(commit for commit in commits if commit.endswith("+dirty"))
    if dirty:
        notes.append("some files were made from uncommitted edits: " + ", ".join(dirty))
    if len(commits) > 1:
        notes.append(
            f"the chunks, the weights and the detector come from {len(commits)} "
            "code versions: " + ", ".join(sorted(commits))
        )
    seeds: dict[int, set] = {}
    for run in runs:
        seeds.setdefault(run["settings"]["n_train"], set()).add(run["settings"]["seed"])
    if len({len(found) for found in seeds.values()}) > 1:
        notes.append(
            "the training sizes have different numbers of seeds ("
            + ", ".join(f"N={n}: {len(found)}" for n, found in sorted(seeds.items()))
            + ")"
        )
    caches = {run["settings"].get("cache") for run in runs}
    if results.get("classical") is not None:
        caches.add(results["classical"].get("cache"))
    if results.get("detector") is not None:
        caches.add(results["detector"].get("settings", {}).get("cache"))
    if len(caches) > 1:
        notes.append(
            "the chunks, the classical rows and the detector were not all made "
            "from one cache, or one of them records no cache fingerprint"
        )
    return "\n".join(f"Note: {note}." for note in notes)


def metric_cells(runs, section: str, n=None, **match) -> list[str]:
    """PSNR, SSIM and LPIPS of the matching rows as `mean ± sd`."""
    return [
        mean_sd(pick(runs, section, name, n, **match), digits)
        for name, digits in DIGITS.items()
    ]


def baselines_table(classical: dict | None) -> str:
    """Table 1 without any chunk: the two baselines of ir-restore-classical, if any."""
    if classical is None:
        return NOT_RUN
    rows = [
        [method_label(r["method"], r["K"])]
        + [
            f"{r[name]:.{digits}f}" if name in r else NOT_RUN
            for name, digits in DIGITS.items()
        ]
        for r in mean_over_families(classical["rows"])
    ]
    note = "Learned methods: not run. Baselines from ir-restore-classical:"
    return note + "\n\n" + table(["method", *TITLES.values()], rows)


def image_table(runs: list[dict], classical: dict | None) -> str:
    """Table 1: PSNR, SSIM and LPIPS by training size and method."""
    if not runs:
        return baselines_table(classical)
    rows = []
    for n in sorted({run["settings"]["n_train"] for run in runs}):
        for method, k in BASELINES + learned_methods(runs):
            where = {"method": method, "K": k, "family": "all"}
            seeds = len(pick(runs, "rows", "psnr", n, **where))
            if seeds:
                cells = metric_cells(runs, "rows", n, **where)
                rows.append([str(n), method_label(method, k), str(seeds), *cells])
    return table(["N", "method", "seeds", *TITLES.values()], rows)


def family_table(runs: list[dict], n: int) -> str:
    """Table 2: the metrics of every method on each family, for one training size."""
    rows = []
    for family in FAMILIES:
        for method, k in BASELINES + learned_methods(runs):
            where = {"method": method, "K": k, "family": family}
            if pick(runs, "rows", "psnr", n, **where):
                cells = metric_cells(runs, "rows", n, **where)
                rows.append([family, method_label(method, k), *cells])
    return table(["family", "method", *TITLES.values()], rows) if rows else NOT_RUN


def contrast_table(runs: list[dict], families: tuple, only_n: int | None = None) -> str:
    """Table 3: paired bootstrap contrasts, as the mean difference and interval ends."""
    sizes = {run["settings"]["n_train"] for run in runs}
    names = sorted({row["contrast"] for run in runs for row in run["contrasts"]})
    rows = []
    for n in sorted(sizes if only_n is None else sizes & {only_n}):
        for name in names:
            for metric, digits in (("psnr", 3), ("lpips", 4)):
                for family in families:
                    where = {"contrast": name, "metric": metric, "family": family}
                    means = pick(runs, "contrasts", "mean", n, **where)
                    if not means:
                        continue
                    lows = pick(runs, "contrasts", "low", n, **where)
                    highs = pick(runs, "contrasts", "high", n, **where)
                    scenes = pick(runs, "contrasts", "scenes", n, **where)
                    rows.append(
                        [str(n), name, metric, family, str(len(means))]
                        + [span(scenes, 0) if scenes else NOT_RECORDED]
                        + [f"{np.mean(means):.{digits}f}"]
                        + [span(lows, digits), span(highs, digits)]
                    )
    headers = ["N", "contrast", "metric", "family", "seeds", "scenes"]
    headers += ["mean difference", "low end over seeds", "high end over seeds"]
    return table(headers, rows) if rows else NOT_RUN


def share(restored, degraded, clean) -> float | None:
    """Share of the lost mAP that a method recovers; None when it is not defined."""
    if restored is None or degraded is None or clean is None:
        return None
    if round(clean - degraded, 6) < MIN_GAP:
        return None
    return (restored - degraded) / (clean - degraded)


def format_share(shares: list[float | None]) -> str:
    """`mean ± sd` of shares over seeds, or `not defined` if any gap is too small."""
    if any(value is None for value in shares):
        return NOT_DEFINED
    return mean_sd(shares, 3)


def number(value: float | None) -> str:
    """An mAP with three decimals, or `not run`."""
    return NOT_RUN if value is None else f"{value:.3f}"


def detector_mismatch(detector: dict, runs: list[dict], n: int) -> str | None:
    """Why the baseline rows of detector.json cannot sit beside the chunks, or None."""
    scored = {r["n_frames"] for r in detector["rows"]}
    scored.add(detector["clean"].get("n_frames"))
    scored.discard(None)
    used = {
        r["n_frames"] for run in runs for r in run["detection"] if r["n_train"] == n
    }
    if used and scored != used:
        return (
            f"not compared: detector.json scored {sorted(scored)} test frames "
            f"and the chunks scored {sorted(used)}"
        )
    trained = detector.get("train") or {}
    for run in runs:
        info = run["settings"].get("detector")
        if run["detection"] and run["settings"]["n_train"] == n and info and trained:
            if any(info.get(key) != trained.get(key) for key in ("loss", "seconds")):
                return (
                    "not compared: detector.json describes another detector "
                    "than the one the chunks used"
                )
    return None


def detection_tables(runs: list[dict], detector: dict | None, n: int) -> str:
    """Table 4: mAP@50 per family, then the share of the lost mAP each one recovers."""
    if detector is None:
        return NOT_RUN
    mismatch = detector_mismatch(detector, runs, n)
    if mismatch:
        return mismatch
    clean = detector["clean"]["map50"]
    found = {(r["method"], r["family"]): r["map50"] for r in detector["rows"]}
    steps = {
        r["K"]
        for run in runs
        for r in run["detection"]
        if r["method"] == "flow" and r["n_train"] == n
    }
    learned = [("unet_l1", None)] + [("flow", k) for k in sorted(steps or {1, 8})]
    score_rows, share_rows = [], []
    for family in (*FAMILIES, "all"):
        scope = FAMILIES if family == "all" else (family,)
        degraded = average(found["degraded", f] for f in scope)
        classical = average(found["classical", f] for f in scope)
        values = {}
        for method, k in learned:
            where = {"method": method, "K": k}
            if family == "all":
                values[method, k] = per_run_mean(runs, "detection", "map50", n, **where)
            else:
                values[method, k] = pick(
                    runs, "detection", "map50", n, family=family, **where
                )
        score_rows.append(
            [family, number(clean), number(degraded), number(classical)]
            + [mean_sd(values[key], 3) for key in learned]
        )
        share_rows.append(
            [family, format_share([share(classical, degraded, clean)])]
            + [
                format_share([share(v, degraded, clean) for v in values[key]])
                if values[key]
                else NOT_RUN
                for key in learned
            ]
        )
    labels = [method_label(method, k) for method, k in learned]
    scores = table(["family", "clean", "degraded", "classical", *labels], score_rows)
    shares = table(["family", "classical", *labels], share_rows)
    return scores + "\n\nShare of the lost mAP recovered:\n\n" + shares


def flicker_table(runs: list[dict], n: int) -> str:
    """Table 5: flicker of each method, over the families and then over the seeds."""
    variants = [
        ("clean", None, "clean frames (floor)"),
        ("degraded", None, "degraded"),
        ("classical", None, "classical"),
        ("unet_l1", None, "unet_l1"),
    ]
    for k in sorted({r["K"] for run in runs for r in run["stability"] if r["K"]}):
        variants.append(("flow_independent", k, f"flow_{k}, independent noise"))
        variants.append(("flow_shared", k, f"flow_{k}, shared noise"))
    rows = []
    for method, k, label in variants:
        where = {"method": method, "K": k}
        pooled = per_run_mean(runs, "stability", "flicker", n, **where)
        if pooled:
            by_family = [
                mean_sd(pick(runs, "stability", "flicker", n, family=f, **where), 4)
                for f in FAMILIES
            ]
            rows.append([label, mean_sd(pooled, 4), *by_family])
    headers = ["method", "mean over families", *FAMILIES]
    return table(headers, rows) if rows else NOT_RUN


def cost_table(cost: dict | None) -> str:
    """Table 6: parameters and milliseconds per frame."""
    if cost is None:
        return NOT_RUN
    rows = []
    for row in cost["rows"]:
        label = method_label(row["method"], row["K"])
        if row["method"] == "classical":
            label += f" ({row['pipeline']}), {row['family']}"
        parameters = "none" if row["parameters"] is None else f"{row['parameters']:,}"
        rows.append([label, row["device"], parameters, f"{row['ms_per_frame']:.2f}"])
    return table(["method", "device", "parameters", "ms per frame"], rows)


def static_note(runs: list[dict], n: int) -> str:
    """The share of static pixels of the clip pairs, as a sentence, or an empty text."""
    share = average(pick(runs, "stability", "static_share", n, method="clean"))
    if share is None:
        return ""
    return f" The static pixels are {share:.0%} of each frame."


def flicker_spread(runs: list[dict], n: int) -> str:
    """The spread sentence of table 5, which depends on how many seeds have rows."""
    seeds = sum(
        bool(run["stability"]) for run in runs if run["settings"]["n_train"] == n
    )
    if seeds > 1:
        return " Mean ± sd over seeds, with n - 1 in the sd."
    return " One seed has flicker rows, so there is no spread." if seeds else ""


def cost_caption(cost: dict | None) -> str:
    """What a cost row measures, with the frame size and batch the file records."""
    settings = (cost or {}).get("settings", {})
    size, batch = settings.get("frame_size"), settings.get("batch")
    frame = f"{size} x {size} frame" if size else "frame"
    text = f"Parameters and milliseconds per {frame}, on the device of each row."
    if batch:
        text += (
            f" Each time is the median duration of a call on a batch of {batch} "
            f"frames, divided by {batch}."
        )
    return text


def build_tables(results: dict, detail_n: int) -> str:
    """All the tables of the study as one markdown text."""
    runs = results["runs"]
    spread = "Mean ± sd over seeds, with n - 1 in the sd."
    contrasts = (
        "First method minus second, over test frames. A positive PSNR difference or "
        "a negative LPIPS difference favours the first method. The interval ends are "
        "the range over seeds of the 95 percent bootstrap interval, which draws whole "
        "test scenes with replacement. The scenes column counts the scenes drawn "
        "from. With so few scenes a percentile interval tends to be too narrow, so "
        "read it as a rough guide."
    )
    detection = (
        "mAP@50 of the detector, mean ± sd over seeds for the learned methods. The "
        "share is (restored - degraded) / (clean - degraded) and is not defined when "
        "clean minus degraded is below 0.02."
    )
    sections = [
        (
            "1. Image metrics by training size",
            "Mean over the five families, then mean ± sd over seeds, with n - 1 in "
            "the sd.",
            image_table(runs, results["classical"]),
        ),
        (
            f"2. Image metrics per family, N = {detail_n}",
            spread,
            family_table(runs, detail_n),
        ),
        ("3. Paired bootstrap contrasts", contrasts, contrast_table(runs, ("all",))),
        (
            f"3b. Paired bootstrap contrasts per family, N = {detail_n}",
            "As table 3.",
            contrast_table(runs, FAMILIES, detail_n),
        ),
        (
            f"4. Detection, N = {detail_n}",
            detection,
            detection_tables(runs, results["detector"], detail_n),
        ),
        (
            f"5. Flicker on static pixels, N = {detail_n}",
            "Mean absolute difference between the outputs for two consecutive frames."
            + static_note(runs, detail_n)
            + " The clean pair sets the floor of the sensor itself. A method below it "
            "removes changes that are really there, and a constant output has no "
            "flicker at all, so read this table next to table 1."
            + flicker_spread(runs, detail_n),
            flicker_table(runs, detail_n),
        ),
        (
            "6. Cost",
            cost_caption(results["cost"]),
            cost_table(results["cost"]),
        ),
    ]
    parts = ["# Results tables"]
    note = settings_note(results)
    if note:
        parts.append(note)
    parts += [f"## {title}\n\n{caption}\n\n{body}" for title, caption, body in sections]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-report: write results/tables.md and print it."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-report", description="Write the tables of the study."
    )
    parser.add_argument("--results", default="results")
    parser.add_argument("--detail-n", type=int, default=100, help="N of tables 2 to 5")
    args = parser.parse_args(argv)
    if not Path(args.results).is_dir():
        print(f"error: no folder {args.results}")
        return 1
    text = build_tables(load_results(args.results), args.detail_n)
    (Path(args.results) / "tables.md").write_text(text)
    print(text)
    return 0
