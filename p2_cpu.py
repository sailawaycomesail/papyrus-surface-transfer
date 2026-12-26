"""Two in-plane passes per window on the same CT. No label or network access."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
from eight_data import digest, pin, read, require, write
from nine_overlap import assemble, windows

ROOT = Path(__file__).resolve().parent / "results" / "p2"
VARIANTS = ("isolated", "base", "turn", "paired")


def predict(batch, checkpoint):
    """[views,21,128,128] bytes to [views,2,128,128] probabilities, in source coordinates."""
    import torch
    from continuous_cpu import sigmoid
    from ink_reference import score

    torch.set_num_threads(1)
    require(
        batch.dtype == np.uint8
        and batch.ndim == 4
        and batch.shape[1:] == (21, 128, 128),
        "Expected 21 planes per field",
    )
    out = np.zeros((len(batch), 2, 128, 128), np.float32)
    for i, x in enumerate(batch):
        if not x[2:19].any():
            continue
        for j, t in enumerate((x, x[:, ::-1, ::-1])):
            p = sigmoid(
                score(
                    np.ascontiguousarray(t),
                    checkpoint=checkpoint,
                    d4=False,
                    batch_size=1,
                )
            )
            require(np.isfinite(p).all(), "Nonfinite output on a populated view")
            out[i, j] = p if not j else p[::-1, ::-1]
    return out


def job(args):
    key, stack, checkpoint = args
    return key, digest(stack), predict(stack, checkpoint)


def blend(origins, valid, values, taper):
    """Merge in the original coordinates. Only complete 128-square windows count."""
    origins = [tuple(x) for x in origins]
    roster = windows(origins)
    require(set(values) == set(roster), "Missing or unexpected prediction window")
    require(
        valid.dtype == bool
        and valid.ndim == 4
        and valid.shape == (len(origins), valid.shape[1], 128, 128)
        and valid.shape[1] > 0,
        "Expected per-view validity masks",
    )
    require(
        taper.shape == (128, 128)
        and taper.dtype == np.float32
        and np.isfinite(taper).all()
        and taper.min() > 0,
        "Positive, finite taper required",
    )
    n, v, h, w = valid.shape
    accum = np.zeros((n, v, 2, h, w), np.float32)
    weight = np.zeros((n, h, w), np.float32)
    count = np.zeros((n, h, w), np.uint8)
    for key, parts in roster.items():
        scores = values[key]
        require(
            scores.dtype == np.float32
            and scores.shape == (v, 2, h, w)
            and np.all((0 <= scores) & (scores <= 1)),
            "Invalid probabilities",
        )
        for index, (k, r, c) in enumerate(parts):
            y, x = divmod(index, 2)
            src = np.s_[y * 64 : y * 64 + 64, x * 64 : x * 64 + 64]
            dst = np.s_[r : r + 64, c : c + 64]
            a = taper[src]
            accum[k][(..., *dst)] += scores[(..., *src)] * a
            weight[k][dst] += a
            count[k][dst] += 1
    require(
        count.min() >= 1 and count.max() <= 4 and (weight > 0).all(),
        "Context coverage error",
    )
    accum /= weight[:, None, None]
    base = accum[:, :, 0].copy()
    turn = accum[:, :, 1].copy()
    maps = {
        "isolated": np.stack([values[o][:, 0] for o in origins]),
        "base": base,
        "turn": turn,
        "paired": (base + turn) * np.float32(0.5),
    }
    for x in maps.values():
        x[~valid] = 0
    return maps, count


def field(folder, i, record):
    p = folder / "fields" / f"{i:03d}.npz"
    with np.load(p, allow_pickle=False) as f:
        x, m = f["ct"], f["valid"]
    require(
        x.dtype == np.uint8
        and x.shape == (4, 21, 128, 128)
        and digest(x) == record["ct"],
        "Changed CT input",
    )
    require(
        m.dtype == bool
        and m.shape == (4, 128, 128)
        and digest(m) == record["valid"]
        and np.array_equal(m, np.any(x[:, 2:19] != 0, axis=1)),
        "Invalid input mask",
    )
    return x, m


def finalize(folder, out, checkpoint, workers, precomputed=None):
    import torch
    from continuous_cpu import hann
    from ink_reference import WEIGHTS_SHA256

    torch.set_num_threads(1)
    require(pin(Path(checkpoint)) == WEIGHTS_SHA256, "Wrong checkpoint")
    plan = read(ROOT / "plan.json")
    data = read(folder / "study.json")
    require(
        data["order"] == plan["order"] and data["plan"] == pin(ROOT / "plan.json"),
        "Wrong input study",
    )
    origins = [tuple(t["origin"]) for t in plan["fields"]]
    require(
        origins == [tuple(t["origin"]) for t in data["fields"]],
        "Unexpected field order",
    )
    inputs = [field(folder, i, t) for i, t in enumerate(data["fields"])]
    stacks = [a for a, _ in inputs]
    valid = np.stack([v for _, v in inputs])
    roster = windows(origins)
    require(len(roster) == plan["windows"], "Unexpected context set")
    out.mkdir(parents=True, exist_ok=False)
    values = {}
    details = []

    def record(key, h, y):
        values[key] = y
        details.append({"origin": list(key), "ct": h, "probabilities": digest(y)})

    if precomputed is None:
        tasks = (
            (k, assemble(stacks, parts), checkpoint) for k, parts in roster.items()
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in batched(tasks, 12):
                for k, h, y in pool.map(job, batch):
                    record(k, h, y)
                print(len(values), "of", len(roster), flush=True)
    else:
        for k, parts in roster.items():
            x = assemble(stacks, parts)
            h, y = precomputed(k)
            require(digest(x) == h, "Window source differs")
            record(k, h, y)
    taper = hann()
    maps, count = blend(origins, valid, values, taper)
    values.clear()
    arrays = {**maps, "valid": valid, "count": count}
    info = {
        "order": plan["order"],
        "windows": details,
        "taper": digest(taper),
        "study": pin(folder / "study.json"),
        "checkpoint": WEIGHTS_SHA256,
        "hashes": {k: digest(x) for k, x in arrays.items()},
    }
    for k, x in arrays.items():
        with (out / (k + ".npz")).open("xb") as f:
            np.savez_compressed(f, **{k: x})
    write(out / "scores.json", info)
    if (ROOT / "scores.json").exists():
        require(info == read(ROOT / "scores.json"), "Prediction replay differs")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Supply --checkpoint or set INK_REFERENCE_CHECKPOINT")
    finalize(a.folder, a.out, a.checkpoint, a.workers)
