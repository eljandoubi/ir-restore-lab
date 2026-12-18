"""Train the restorers and score them on the test frames, one chunk per N and seed."""

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ir_restore.classical import classical_restorer, load_choice
from ir_restore.cost import cost_settings, measure_cost
from ir_restore.data import (
    boxes_of,
    cache_fingerprint,
    draw_training_frames,
    load_cache,
    scenes_of,
    select_indices,
    to_tensor,
)
from ir_restore.degrade import FAMILIES, degrade_test_frames, item_seed
from ir_restore.detect import MeanAP50, detect, load_detector
from ir_restore.metrics import Lpips, paired_bootstrap, score_frames
from ir_restore.models import build_model
from ir_restore.records import (
    code_version,
    environment,
    load_weights,
    loss_summary,
    same_settings,
    save_weights,
    write_json,
)
from ir_restore.restore import (
    CHUNK_FRAMES,
    flow_restorer,
    identity_restorer,
    restore_frames,
    unet_restorer,
)
from ir_restore.stability import clip_flicker, flicker, static_mask
from ir_restore.train import KINDS, default_device, train

METRICS = ("psnr", "ssim", "lpips")
CONTRAST_METRICS = ("psnr", "lpips")
BOOTSTRAP_RESAMPLES = 1000
LEARNING_RATE = 3e-4
COST_BATCH = 16
COST_KS = (1, 2, 4, 8)
FULL = {"base": 32, "batch_size": 16, "crop": 128}
SMALL = {"base": 8, "batch_size": 4, "crop": 32}
TRAINING_KEYS = (
    "n_train",
    "seed",
    "steps",
    "batch_size",
    "crop",
    "lr",
    "base",
    "pool_frames",
    "frame_size",
    "cache",
)


def method_label(method: str, k: int | None) -> str:
    """Name used in tables: `flow_8` for the flow model with K = 8, else the method."""
    return f"{method}_{k}" if method == "flow" else method


def score_family(
    restorers: dict,
    cache: dict,
    family: str,
    positions: np.ndarray,
    lpips=None,
    detector=None,
    detect_keys=(),
    device="cpu",
    chunk: int = CHUNK_FRAMES,
) -> tuple[dict, dict]:
    """Per-frame scores of each restorer on a family, and mAP@50 for `detect_keys`."""
    # restorers maps (method, K) to a restorer; all of them see the same degraded
    # frames, and the flow noise of a frame is seeded by its position in the test set
    test_frames = cache["test_frames"]
    parts = {key: [] for key in restorers}
    meters = {key: MeanAP50() for key in detect_keys} if detector is not None else {}
    for start in range(0, len(positions), chunk):
        index = positions[start : start + chunk]
        clean = to_tensor(test_frames[index])
        degraded = degrade_test_frames(clean, family, indices=index)
        seeds = [item_seed(family, int(j), "noise") for j in index]
        for key, restorer in restorers.items():
            restored = restore_frames(restorer, degraded, seeds)
            parts[key].append(score_frames(clean, restored, lpips))
            if key in meters:
                boxes = [boxes_of(cache, "test", int(j)) for j in index]
                meters[key].add(detect(detector, restored, device), boxes)
    scores = {
        key: {m: np.concatenate([p[m] for p in pieces]) for m in pieces[0]}
        for key, pieces in parts.items()
    }
    return scores, {key: meter.compute() for key, meter in meters.items()}


def score_rows(scores: dict, family: str) -> list[dict]:
    """Rows of mean scores, with the keys of the rows of ir-restore-classical."""
    return [
        {"method": method, "K": k, "family": family, "n_frames": len(per_frame["psnr"])}
        | {name: round(float(values.mean()), 5) for name, values in per_frame.items()}
        for (method, k), per_frame in scores.items()
    ]


def mean_over_families(rows: list[dict]) -> list[dict]:
    """Rows for the family "all": the mean of each metric over a method's families."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["K"]].append(row)
    return [
        {"method": method, "K": k, "family": "all", "n_frames": group[0]["n_frames"]}
        | {
            name: round(float(np.mean([row[name] for row in group])), 5)
            for name in METRICS
            if name in group[0]
        }
        for (method, k), group in groups.items()
    ]


def load_classical(
    results_dir, positions: np.ndarray, cache_id: str
) -> tuple[list[dict], dict]:
    """Rows and per-frame scores of ir-restore-classical for these test positions."""
    folder = Path(results_dir)
    table = json.loads((folder / "classical_rows.json").read_text())
    frames = json.loads((folder / "classical_frames.json").read_text())
    for name, found in (
        ("classical_rows.json", table),
        ("classical_frames.json", frames),
    ):
        if found.get("cache") != cache_id:
            raise ValueError(
                f"{name} was made from another cache: run ir-restore-classical "
                "again on this cache"
            )
    if frames["positions"] != positions.tolist():
        raise ValueError(
            "classical_frames.json was made for other test frames: run "
            "ir-restore-classical with the same --limit-frames"
        )
    per_frame = {
        family: {name: np.asarray(values) for name, values in scores.items()}
        for family, scores in frames["frames"].items()
    }
    return table["rows"], per_frame


def contrast_rows(
    per_frame: dict,
    k: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    groups=None,
) -> list[dict]:
    """Paired bootstrap of flow_K minus unet_l1 and of unet_l1 minus classical."""
    # per_frame[method, K][family][metric] holds per-frame scores; the family "all"
    # averages the five families of each frame before the frames are resampled;
    # `groups` gives the scene of each frame, and then whole scenes are resampled
    flow, unet, classical = ("flow", k), ("unet_l1", None), ("classical", None)
    scenes = None if groups is None else len(set(groups))
    rows = []
    for first, second in ((flow, unet), (unet, classical)):
        name = f"{method_label(*first)} - {method_label(*second)}"
        for metric in CONTRAST_METRICS:
            by_family = {
                family: (per_frame[first][family], per_frame[second][family])
                for family in FAMILIES
            }
            if any(metric not in a or metric not in b for a, b in by_family.values()):
                continue
            pairs = {f: (a[metric], b[metric]) for f, (a, b) in by_family.items()}
            pairs["all"] = tuple(
                np.mean([pairs[f][side] for f in FAMILIES], axis=0) for side in (0, 1)
            )
            for family, (a, b) in pairs.items():
                mean, low, high = paired_bootstrap(a, b, resamples, seed, groups=groups)
                rows.append(
                    {
                        "contrast": name,
                        "metric": metric,
                        "family": family,
                        "scenes": scenes,
                        "mean": round(mean, 5),
                        "low": round(low, 5),
                        "high": round(high, 5),
                    }
                )
    return rows


def detection_rows(detections: dict, family: str, n_frames: int) -> list[dict]:
    """Rows with the mAP@50 and recall of each restorer on one family."""
    return [
        {"method": method, "K": k, "family": family, "n_frames": n_frames} | scores
        for (method, k), scores in detections.items()
    ]


def stability_rows(
    clean_a: torch.Tensor,
    clean_b: torch.Tensor,
    family: str,
    restorers: dict,
    pipeline: str,
    k: int,
) -> list[dict]:
    """Flicker of the clean pair, degraded frames, classical, unet_l1 and flow_K."""
    unet, flow = restorers["unet_l1", None], restorers["flow", k]
    classical = classical_restorer(pipeline)
    mask = static_mask(clean_a, clean_b)
    values = [
        ("clean", None, flicker(clean_a, clean_b, mask)),
        ("degraded", None, clip_flicker(identity_restorer(), clean_a, clean_b, family)),
        ("classical", None, clip_flicker(classical, clean_a, clean_b, family)),
        ("unet_l1", None, clip_flicker(unet, clean_a, clean_b, family)),
        ("flow_independent", k, clip_flicker(flow, clean_a, clean_b, family)),
        (
            "flow_shared",
            k,
            clip_flicker(flow, clean_a, clean_b, family, same_noise=True),
        ),
    ]
    return [
        {
            "method": method,
            "K": steps,
            "family": family,
            "n_pairs": len(clean_a),
            "static_share": round(float(mask.float().mean()), 5),
        }
        | {"flicker": round(value, 5)}
        for method, steps, value in values
    ]


def weights_path(model_dir, n: int, seed: int, kind: str) -> Path:
    """File that holds the weights of one model of the chunk (N, seed)."""
    return Path(model_dir) / f"N{n}_s{seed}_{kind}.pt"


def model_from(state: dict, meta: dict, device) -> torch.nn.Module:
    """U-Net of the kind and width named in `meta`, loaded with `state`."""
    model = build_model(meta["kind"], meta["base"])
    model.load_state_dict(state)
    return model.to(device).eval()


def load_model(path, device="cpu") -> tuple[torch.nn.Module, dict]:
    """Model and settings stored by a chunk run."""
    state, meta = load_weights(path)
    return model_from(state, meta, device), meta


def train_or_load(frames, wanted: dict, path: Path, device, tag: str):
    """The model in `path` if it has the settings `wanted`, else train and save it."""
    if path.exists():
        state, meta = load_weights(path)
        if same_settings({key: meta.get(key) for key in wanted}, wanted):
            print(f"{tag}: reusing {path}")
            return model_from(state, meta, device), {
                "loss": meta["loss"],
                "seconds": meta["seconds"],
                "commit": meta.get("commit"),
            }
    torch.manual_seed(wanted["seed"])
    model = build_model(wanted["kind"], wanted["base"])
    start = time.perf_counter()
    model, losses = train(
        wanted["kind"],
        frames,
        steps=wanted["steps"],
        batch_size=wanted["batch_size"],
        crop=wanted["crop"],
        lr=wanted["lr"],
        seed=wanted["seed"],
        device=device,
        model=model,
    )
    info = {
        "loss": loss_summary(losses),
        "seconds": round(time.perf_counter() - start, 1),
        "commit": code_version(),
    }
    save_weights(model, path, wanted | info)
    print(
        f"{tag}: trained {wanted['kind']} in {info['seconds']} s, loss {info['loss']}"
    )
    return model, info


def ensure_cost(
    out: Path, cache: dict, models: dict, choice: dict, base: int, ks, device
) -> None:
    """Write cost.json the first time, and again when its settings no longer match."""
    clean = to_tensor(cache["test_frames"][:COST_BATCH])
    pipelines = {family: choice[family]["pipeline"] for family in FAMILIES}
    wanted = cost_settings(device, clean, base, ks, pipelines, cache_fingerprint(cache))
    path = out / "cost.json"
    if path.exists():
        stored = json.loads(path.read_text())["settings"]
        if same_settings({key: stored.get(key) for key in wanted}, wanted):
            return
    write_json(path, measure_cost(models, choice, clean, wanted))
    print(f"wrote {path}")


def run_chunk(
    cache: dict,
    n: int,
    seed: int,
    steps: int,
    ks: Sequence[int],
    detector=None,
    lpips=None,
    device="cpu",
    out_dir="results",
    model_dir="models",
    quick: bool = False,
    limit: int | None = None,
    stability: bool = False,
    detector_info: dict | None = None,
) -> dict:
    """Train both restorers on N frames, score them, write runs/N{n}_s{seed}.json."""
    out, tag = Path(out_dir), f"N={n} seed={seed}"
    size = SMALL if quick else FULL
    frame_size = int(cache["pool_frames"].shape[-1])
    cache_id = cache_fingerprint(cache)
    if detector_info is not None and detector_info.get("cache") != cache_id:
        raise ValueError(
            "the detector was trained on another cache: run ir-restore-detector "
            "again on this cache"
        )
    settings = {
        "n_train": n,
        "seed": seed,
        "steps": steps,
        "batch_size": size["batch_size"],
        "crop": min(size["crop"], frame_size),
        "lr": LEARNING_RATE,
        "base": size["base"],
        "ks": list(ks),
        "limit_frames": limit,
        "quick": quick,
        "lpips": lpips is not None,
        "detector": detector_info if detector is not None else None,
        "stability": stability,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "pool_frames": len(cache["pool_frames"]),
        "frame_size": frame_size,
        "cache": cache_id,
        "commit": code_version(),
    }
    path = out / "runs" / f"N{n}_s{seed}.json"
    if path.exists():
        done = json.loads(path.read_text())
        if same_settings(done["settings"], settings):
            print(f"{tag}: {path} exists, skipped")
            return done
        print(f"{tag}: {path} has other settings, running the chunk again")

    test_frames = cache["test_frames"]
    positions = select_indices(len(test_frames), limit or len(test_frames))
    classical_rows, classical_frames = load_classical(out, positions, cache_id)
    if lpips is not None and any(
        "lpips" not in scores for scores in classical_frames.values()
    ):
        raise ValueError(
            "the classical files have no LPIPS scores: run ir-restore-classical "
            "without --no-lpips, or run this command with --no-lpips"
        )
    choice = load_choice(out / "classical_choice.json", cache_id)

    _, frames = draw_training_frames(cache["pool_frames"], n, seed)
    shared = {k: v for k, v in settings.items() if k in TRAINING_KEYS}
    models, info = {}, {}
    for kind in KINDS:
        wanted = {"kind": kind} | shared
        models[kind], info[kind] = train_or_load(
            frames, wanted, weights_path(model_dir, n, seed, kind), device, tag
        )
    restorers = {("unet_l1", None): unet_restorer(models["regression"])}
    for k in ks:
        restorers["flow", k] = flow_restorer(models["flow"], k)
    ensure_cost(
        out, cache, models, choice, settings["base"], sorted({*COST_KS, *ks}), device
    )

    start = time.perf_counter()
    top = max(ks)
    detect_keys = list(
        dict.fromkeys([("unet_l1", None), ("flow", min(ks)), ("flow", top)])
    )
    rows, detection = list(classical_rows), []
    per_frame = {key: {} for key in restorers}
    for family in FAMILIES:
        scores, found = score_family(
            restorers, cache, family, positions, lpips, detector, detect_keys, device
        )
        for key in restorers:
            per_frame[key][family] = scores[key]
        rows += score_rows(scores, family)
        detection += detection_rows(found, family, len(positions))
    rows += mean_over_families(rows)
    per_frame["classical", None] = classical_frames
    flicker_rows = []
    if stability:
        pairs = select_indices(len(cache["clip_a"]), limit or len(cache["clip_a"]))
        clean_a, clean_b = (to_tensor(cache[f"clip_{s}"][pairs]) for s in "ab")
        for family in FAMILIES:
            pipeline = choice[family]["pipeline"]
            flicker_rows += stability_rows(
                clean_a, clean_b, family, restorers, pipeline, top
            )
    seconds = {f"train_{kind}": info[kind]["seconds"] for kind in KINDS}
    seconds["evaluate"] = round(time.perf_counter() - start, 1)
    print(f"{tag}: evaluated in {seconds['evaluate']} s")

    who = {"n_train": n, "seed": seed}
    result = {
        "settings": settings,
        "device": str(device),
        "rows": [who | row for row in rows],
        "contrasts": [
            who | row
            for row in contrast_rows(
                per_frame, top, groups=scenes_of(cache["test_names"][positions])
            )
        ],
        "detection": [who | row for row in detection],
        "stability": [who | row for row in flicker_rows],
        "loss": {kind: info[kind]["loss"] for kind in KINDS},
        "seconds": seconds,
        "trained_commit": {kind: info[kind]["commit"] for kind in KINDS},
        "environment": environment(),
    }
    write_json(path, result)
    print(f"{tag}: wrote {path}")
    return result


def main(argv: list[str] | None = None) -> int:
    """Command ir-restore-run: one chunk for every pair of N and seed."""
    parser = argparse.ArgumentParser(
        prog="ir-restore-run",
        description="Train the regression U-Net and the flow model on N clean frames "
        "and score them on the test frames, one JSON file per N and seed.",
    )
    parser.add_argument("--cache", default="data/llvip256.npz")
    parser.add_argument("--out", default="results")
    parser.add_argument("--ns", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--detector", help="weights from ir-restore-detector")
    parser.add_argument(
        "--detect-n", type=int, default=100, help="N scored by detector"
    )
    parser.add_argument("--stability-n", type=int, default=100, help="N with flicker")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--limit-frames", type=int, help="test frames and clip pairs")
    parser.add_argument("--no-lpips", action="store_true", help="skip LPIPS")
    parser.add_argument(
        "--quick", action="store_true", help="tiny U-Net for a smoke run"
    )
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    print(f"device: {args.device}")
    try:
        cache = load_cache(args.cache)
        detector, detector_info = None, None
        if args.detector:
            detector, detector_info = load_detector(args.detector, args.device)
        lpips = None if args.no_lpips else Lpips(device=args.device)
        for n in args.ns:
            for seed in args.seeds:
                run_chunk(
                    cache,
                    n,
                    seed,
                    args.steps,
                    args.ks,
                    detector=detector if n == args.detect_n else None,
                    lpips=lpips,
                    device=args.device,
                    out_dir=args.out,
                    model_dir=args.model_dir,
                    quick=args.quick,
                    limit=args.limit_frames,
                    stability=n == args.stability_n,
                    detector_info=detector_info,
                )
    except FileNotFoundError as error:
        print(
            f"error: {error.filename} not found: run ir-restore-prepare, "
            "ir-restore-classical and ir-restore-detector first"
        )
        return 1
    except ValueError as error:
        print(f"error: {error}")
        return 1
    return 0
