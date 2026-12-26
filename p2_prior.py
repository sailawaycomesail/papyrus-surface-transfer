"""Retrospective half-turn controls on the two previously released studies."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import eight_data
import numpy as np
from eight_data import digest, read, require, write
from nine_overlap import assemble, windows

from p2_cpu import ROOT, blend, job

NINE = eight_data.ROOT.parent / "nine"
SEGMENT = "20250919125754"


def source(seg, directory):
    nine = seg == SEGMENT
    root = NINE if nine else eight_data.ROOT
    info = read(root / ("study.json" if nine else seg + "-study.json"))
    view = info["order"].index("guard")
    tiles = []
    gates = []
    if not nine:
        with np.load(root / (seg + "-valid.npz"), allow_pickle=False) as z:
            m = z["valid"]
        require(digest(m) == info["valid"], "Different validity")
    origins = []
    for i, row in enumerate(info["fields"]):
        if nine:
            with np.load(root / row["file"], allow_pickle=False) as z:
                a = z["ct"]
                v = z["valid"]
            require(digest(v) == row["valid"], "Different field mask")
        else:
            a = np.load(directory / "fields" / seg / f"{i:03d}.npy", allow_pickle=False)
            v = m[i]
        require(digest(a) == row["ct"], "Wrong CT")
        tiles.append(a[view : view + 1].copy())
        gates.append(v[view : view + 1].copy())
        origins.append(tuple(row["origin"]))
    return origins, tiles, np.stack(gates)


def infer(directory, out, checkpoint, workers):
    import torch
    from continuous_cpu import hann

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    ids = [SEGMENT, *read(eight_data.ROOT / "plan.json")["segments"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seg in ids:
            origins, stacks, gates = source(seg, directory)
            schedule = windows(origins)
            tasks = (
                (k, assemble(stacks, parts), checkpoint)
                for k, parts in schedule.items()
            )
            values = {}
            for batch in batched(tasks, 12):
                for key, _, a in pool.map(job, batch):
                    values[key] = a
                print(seg, len(values), len(schedule), flush=True)
            maps, count = blend(origins, gates, values, hann())
            with (out / (seg + ".npz")).open("xb") as f:
                np.savez(f, **{k: v[:, 0] for k, v in maps.items()}, count=count)


def evaluate(outputs, nine_cache, eight_cache):
    import eight_eval
    import nine_eval
    from eight_metrics import _components
    from nine_regions import load_overlap

    from p2_eval import table

    _, fixed, valid, y, m, origins = nine_eval.arrays(nine_cache, False)
    context, _ = load_overlap(y.shape, valid)
    cases = {
        SEGMENT: {
            "mask": m,
            "labels": y,
            "valid": valid,
            "origins": origins,
            "overlap": context,
            "fixed": fixed,
        }
    }
    all_results = {}
    for name, group in (
        ("PHerc0009B", cases),
        ("PHerc0841", eight_eval.arrays(eight_cache)),
    ):
        summaries = {}
        pooled = []
        diffs = []
        for seg, data in group.items():
            with np.load(outputs / (seg + ".npz"), allow_pickle=False) as z:
                maps = {k: z[k] for k in ("isolated", "base", "turn", "paired")}
            keep = data["mask"] & np.logical_and.reduce(list(data["valid"].values()))
            y = data["labels"]
            require(
                np.array_equal(maps["base"], data["overlap"]["guard"]),
                "Released overlap baseline mismatch",
            )
            require(
                np.array_equal(maps["isolated"][keep], data["fixed"]["guard"][keep]),
                "Released isolated baseline mismatch",
            )
            require(
                np.array_equal(
                    maps["paired"], (maps["base"] + maps["turn"]) * np.float32(0.5)
                ),
                "Incorrect mean",
            )
            component, starts = _components(data["mask"], np.asarray(data["origins"]))
            ids = component[keep[data["mask"]]]
            observed = {k: v[keep] for k, v in maps.items()}
            pooled.append((y[keep], observed))
            regions = [
                {"first": start, **table(y[keep], observed, ids == i)}
                for i, start in enumerate(starts)
            ]
            summaries[seg] = {
                "sha256": {k: digest(v) for k, v in maps.items()},
                "regions": regions,
                "pooled": table(y, maps, keep),
            }
            for i, mask in enumerate(keep):
                r = table(y[i], {k: v[i] for k, v in maps.items()}, mask)
                if r["base"]["ap"] is not None:
                    diffs.append(r["paired"]["ap"] - r["base"]["ap"])
        targets = np.concatenate([q[0] for q in pooled])
        scores = {k: np.concatenate([q[1][k] for q in pooled]) for k in pooled[0][1]}
        diff = np.array(diffs)
        cohort = table(targets, scores, np.ones_like(targets))
        all_results[name] = {
            "pooled": cohort,
            "segments": summaries,
            "up": int((diff > 0).sum()),
            "down": int((diff < 0).sum()),
            "same": int((diff == 0).sum()),
            "mixed": len(diff),
        }
        print(name, cohort, flush=True)
    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("predict")
    a.add_argument("--eight-ct", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    a.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    b = sub.add_parser("evaluate")
    b.add_argument("--inputs", type=Path, required=True)
    b.add_argument("--nine-cache", type=Path, required=True)
    b.add_argument("--eight-cache", type=Path, required=True)
    b.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.command == "predict":
        if not args.checkpoint:
            p.error("Supply --checkpoint")
        infer(args.eight_ct, args.out, args.checkpoint, args.workers)
    else:
        result = evaluate(args.inputs, args.nine_cache, args.eight_cache)
        if args.out:
            write(args.out, result)
        else:
            require(
                result == read(ROOT / "prior.json"),
                "Different retrospective comparison",
            )
