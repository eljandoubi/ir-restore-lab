"""Figures of the study: a grid of restorations, metrics against K and flicker bars."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from ir_restore.classical import classical_restorer, load_choice
from ir_restore.data import (
    boxes_of,
    cache_fingerprint,
    load_cache,
    select_indices,
    to_tensor,
)
from ir_restore.degrade import degrade_test_frames, item_seed
from ir_restore.report import load_results, per_run_mean, pick
from ir_restore.restore import flow_restorer, unet_restorer
from ir_restore.run import load_model, weights_path
from ir_restore.train import default_device

FILE_LIMIT = 300_000
TOTAL_LIMIT = 1_500_000
CACHE_KEYS = ["test_frames", "test_boxes", "test_offsets"]
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")
GAP = 2


def new_figure(width: float, height: float) -> Figure:
    """A figure drawn by the Agg renderer, with no global plotting state."""
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure


def save_png(figure: Figure, path, limit: int = FILE_LIMIT) -> int:
    """Save at 100 dpi; if over `limit` bytes, cut colours and then pixels."""
    path = Path(path)
    figure.savefig(path, dpi=100)
    if path.stat().st_size <= limit:
        return path.stat().st_size
    image = Image.open(path).convert("RGB")
    for scale in (1.0, 0.85, 0.7, 0.55, 0.4):
        size = (round(image.width * scale), round(image.height * scale))
        smaller = image.resize(size, Image.Resampling.LANCZOS)
        for colors in (128, 64, 32):
            smaller.quantize(colors=colors).save(path, optimize=True)
            if path.stat().st_size <= limit:
                return path.stat().st_size
    raise ValueError(f"{path} stays above {limit} bytes")


def crop_window(box, crop: int, size: int) -> tuple[int, int]:
    """Top and left of a crop x crop window centred on the box, inside the frame."""
    centre_x, centre_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    top = int(np.clip(round(centre_y - crop / 2), 0, size - crop))
    left = int(np.clip(round(centre_x - crop / 2), 0, size - crop))
    return top, left


def pick_positions(count: int, total: int) -> np.ndarray:
    """`count` test positions spread over the set, away from its two ends."""
    return select_indices(total, 2 * count + 1)[1::2]


def build_grid(cache, choice, models, positions, families, crop, ks=(1, 8)):
    """Panels of degraded, classical, unet_l1, flow_K and clean per family and frame."""
    unet = unet_restorer(models["regression"])
    flows = [flow_restorer(models["flow"], k) for k in ks]
    size = cache["test_frames"].shape[-1]
    crop = min(crop, size)
    rows = []
    for family in families:
        classical = classical_restorer(choice[family]["pipeline"])
        for j in map(int, positions):
            clean = to_tensor(cache["test_frames"][[j]])
            degraded = degrade_test_frames(clean, family, indices=[j])
            seeds = [item_seed(family, j, "noise")]
            frames = [degraded, classical(degraded, seeds), unet(degraded, seeds)]
            frames += [flow(degraded, seeds) for flow in flows] + [clean]
            boxes = boxes_of(cache, "test", j)
            where = boxes[0] if len(boxes) else [0, 0, size, size]
            top, left = crop_window(where, crop, size)
            rows.append(
                [f[0, 0, top : top + crop, left : left + crop].numpy() for f in frames]
            )
    return rows


def assemble(panels: list[list[np.ndarray]], gap: int = GAP) -> np.ndarray:
    """One image of the panels in rows and columns, with white gaps between them."""
    height, width = panels[0][0].shape
    canvas = np.ones(
        (len(panels) * (height + gap) - gap, len(panels[0]) * (width + gap) - gap)
    )
    for r, row in enumerate(panels):
        for c, panel in enumerate(row):
            top, left = r * (height + gap), c * (width + gap)
            canvas[top : top + height, left : left + width] = panel
    return canvas


def grid_figure(panels, row_labels, column_labels, path) -> int:
    """Draw the panels so that one pixel of a panel is one pixel of the file."""
    canvas = assemble(panels)
    left, top = 1.5, 0.35
    width = canvas.shape[1] / 100 + left + 0.05
    height = canvas.shape[0] / 100 + top + 0.05
    figure = new_figure(width, height)
    rect = [left / width, 0.05 / height, canvas.shape[1] / 100 / width]
    axes = figure.add_axes([*rect, canvas.shape[0] / 100 / height])
    axes.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    step_y, step_x = (panels[0][0].shape[0] + GAP, panels[0][0].shape[1] + GAP)
    axes.set_yticks([r * step_y + step_y / 2 for r in range(len(panels))])
    axes.set_yticklabels(row_labels, fontsize=6)
    axes.set_xticks([c * step_x + step_x / 2 for c in range(len(panels[0]))])
    axes.set_xticklabels(column_labels, fontsize=6)
    axes.xaxis.tick_top()
    axes.tick_params(length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    return save_png(figure, path)


def spread(values: list[float]) -> float:
    """Sample standard deviation over seeds, zero for one value."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def step_figure(runs: list[dict], path) -> int:
    """PSNR and LPIPS against K for each N: flow as lines, unet_l1 as dashed lines."""
    sizes = sorted({run["settings"]["n_train"] for run in runs})
    steps = sorted(
        {r["K"] for run in runs for r in run["rows"] if r["method"] == "flow"}
    )
    figure = new_figure(7.0, 3.0)
    for axis, (metric, title) in zip(
        figure.subplots(1, 2), (("psnr", "PSNR (dB)"), ("lpips", "LPIPS")), strict=True
    ):
        axis.set_xlabel("Euler steps K")
        axis.set_ylabel(title)
        axis.set_xscale("log", base=2)
        axis.set_xticks(steps, [str(k) for k in steps])
        drawn = False
        for color, n in zip(COLORS, sizes, strict=False):
            where = {"family": "all"}
            points = [
                pick(runs, "rows", metric, n, method="flow", K=k, **where)
                for k in steps
            ]
            if not points or not all(points):
                continue
            drawn = True
            means, errors = [np.mean(p) for p in points], [spread(p) for p in points]
            axis.errorbar(
                steps,
                means,
                yerr=errors,
                marker="o",
                color=color,
                label=f"flow, N = {n}",
            )
            unet = pick(runs, "rows", metric, n, method="unet_l1", K=None, **where)
            if unet:
                axis.axhline(
                    np.mean(unet),
                    color=color,
                    linestyle="--",
                    linewidth=1,
                    label=f"unet_l1, N = {n}",
                )
        if drawn:
            axis.legend(fontsize=6)
        else:
            axis.text(0.5, 0.5, "not run", ha="center", transform=axis.transAxes)
    figure.tight_layout()
    return save_png(figure, path)


def flicker_figure(runs: list[dict], n: int, path) -> int:
    """Bars of the flicker of each method over the families, with the sd over seeds."""
    variants = [("clean", None), ("degraded", None), ("classical", None)]
    variants.append(("unet_l1", None))
    for k in sorted({r["K"] for run in runs for r in run["stability"] if r["K"]}):
        variants += [("flow_independent", k), ("flow_shared", k)]
    found = {}
    for method, k in variants:
        values = per_run_mean(runs, "stability", "flicker", n, method=method, K=k)
        if values:
            found[method if k is None else f"{method}\nK = {k}"] = values
    figure = new_figure(7.0, 3.0)
    axis = figure.subplots()
    axis.bar(
        range(len(found)),
        [np.mean(v) for v in found.values()],
        yerr=[spread(v) for v in found.values()],
        color="tab:gray",
        capsize=3,
    )
    axis.set_xticks(range(len(found)), list(found), fontsize=6)
    axis.set_ylabel("flicker (mean absolute difference)")
    axis.set_title(f"Static pixels, N = {n}", fontsize=8)
    figure.tight_layout()
    return save_png(figure, path)


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-figures: write the PNG figures of the study."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-figures", description="Draw the figures of the study."
    )
    parser.add_argument("--cache", default="data/llvip256.npz")
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n", type=int, default=100, help="N of the grid and flicker")
    parser.add_argument("--seed", type=int, default=0, help="seed of the grid models")
    parser.add_argument("--ks", type=int, nargs=2, default=[1, 8], help="steps in grid")
    parser.add_argument("--families", nargs="+", default=["stripe", "blur"])
    parser.add_argument("--frames", type=int, default=2, help="test frames in the grid")
    parser.add_argument("--crop", type=int, default=96, help="side of each panel")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_results(out)["runs"]
    sizes = {}

    kinds = ("regression", "flow")
    files = [weights_path(args.models, args.n, args.seed, kind) for kind in kinds]
    choice_file, cache_file = out / "classical_choice.json", Path(args.cache)
    if all(p.exists() for p in [*files, choice_file, cache_file]):
        try:
            cache = load_cache(cache_file, CACHE_KEYS)
            cache_id = cache_fingerprint(cache)
            choice = load_choice(choice_file, cache_id)
            loaded = [load_model(p, args.device) for p in files]
            for path, (_, meta) in zip(files, loaded, strict=True):
                made = (meta.get("cache"), meta.get("n_train"), meta.get("seed"))
                if made != (cache_id, args.n, args.seed):
                    raise ValueError(
                        f"{path} was trained for another cache, size or seed: "
                        "run ir-restore-run again on this cache"
                    )
        except ValueError as error:
            print(f"error: {error}")
            return 1
        models = {k: model for k, (model, _) in zip(kinds, loaded, strict=True)}
        positions = pick_positions(args.frames, len(cache["test_frames"]))
        panels = build_grid(
            cache, choice, models, positions, args.families, args.crop, args.ks
        )
        rows = [f"{f}, frame {j}" for f in args.families for j in positions]
        columns = ["degraded", "classical", "unet_l1"]
        columns += [f"flow_{k}" for k in args.ks] + ["clean"]
        path = out / "restoration_grid.png"
        sizes[path.name] = grid_figure(panels, rows, columns, path)
    else:
        print(f"restoration grid: not run, needs {files[0]}, {files[1]} and the cache")
    if runs:
        path = out / "metrics_vs_steps.png"
        sizes[path.name] = step_figure(runs, path)
        if any(r["n_train"] == args.n for run in runs for r in run["stability"]):
            sizes["flicker.png"] = flicker_figure(runs, args.n, out / "flicker.png")
    else:
        print("metrics and flicker figures: not run, no chunk files")
    for name, size in sizes.items():
        print(f"wrote {out / name} ({size / 1000:.0f} KB)")
    if sum(sizes.values()) > TOTAL_LIMIT:
        print(f"error: the figures take more than {TOTAL_LIMIT} bytes")
        return 1
    return 0
