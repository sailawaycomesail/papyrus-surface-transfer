"""Run all eight views once, then compare predeclared subsets on identical CT."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from eight_data import digest, pin, read, require, write
from nine_overlap import assemble, windows

from sweep_views import MODES, views

ROOT = Path(__file__).resolve().parent / "results" / "w029"


def combine(origins, valid, probabilities, taper, modes=tuple(MODES)):
    """Accumulate in row-major order. Mode selection precedes any masking."""
    roster = windows(origins)
    require(
        valid.shape == (len(origins), 128, 128) and valid.dtype == bool, "Bad validity"
    )
    require(
        probabilities.shape == (len(roster), 8, 128, 128)
        and probabilities.dtype == np.float32
        and np.all((0 <= probabilities) & (probabilities <= 1)),
        "Bad probabilities",
    )
    require(
        taper.shape == (128, 128)
        and taper.dtype == np.float32
        and np.all((0 < taper) & (taper <= 1)),
        "Bad taper",
    )
    require(
        modes and len(set(modes)) == len(modes) and set(modes) <= set(MODES),
        "Unknown or duplicate mode",
    )
    weight = np.zeros(valid.shape, "<f4")
    count = np.zeros(valid.shape, "u1")
    sums = np.zeros((len(modes), *valid.shape), "<f4")
    for ((r, c), parts), p in zip(roster.items(), probabilities, strict=True):
        vals = np.stack(
            [p[list(views(mode, r // 64, c // 64))].mean(0) for mode in modes]
        )
        for j, (idx, y, x) in enumerate(parts):
            u, v = divmod(j, 2)
            src = np.s_[u * 64 : u * 64 + 64, v * 64 : v * 64 + 64]
            dst = np.s_[idx, y : y + 64, x : x + 64]
            sums[(slice(None), *dst)] += vals[(slice(None), *src)] * taper[src]
            weight[dst] += taper[src]
            count[dst] += 1
    require(
        count.min() >= 1 and count.max() <= 4 and weight.min() > 0,
        "Incomplete coverage",
    )
    sums /= weight[None]
    sums[:, ~valid] = 0
    return dict(zip(modes, sums, strict=True)), count


@lru_cache(maxsize=1)
def _model(checkpoint):
    from ink_orient import Detector

    return Detector(checkpoint)


def predict(args):
    from continuous_cpu import sigmoid

    tile, checkpoint = args
    require(tile[2:19].any(), "No signal in a complete study window")
    return sigmoid(_model(checkpoint).logits(tile[None])[0])


def prepare(path):
    spec = read(ROOT / "ct.json")
    with np.load(path, allow_pickle=False) as f:
        ct, valid, rc = f["ct"], f["valid"], f["origins"]
    require(
        rc.tolist() == spec["origins"]
        and digest(ct) == spec["ct"]
        and digest(valid) == spec["valid"],
        "Wrong CT or origins",
    )
    require(
        ct.dtype == np.uint8
        and ct.shape == (len(rc), 21, 128, 128)
        and np.array_equal(ct[:, 2:19].any(1), valid),
        "Unexpected CT layout",
    )
    origins = list(map(tuple, rc.tolist()))
    roster = windows(origins)
    return (
        origins,
        valid,
        roster,
        np.stack([assemble(ct, parts) for parts in roster.values()]),
    )


def run(path, checkpoint, workers, folder):
    from continuous_cpu import hann
    from ink_reference import WEIGHTS_SHA256

    require(1 <= workers <= 8, "Use one to eight processes")
    require(
        pin(checkpoint)
        == WEIGHTS_SHA256
        == read(ROOT / "protocol.json")["model_sha256"],
        "Changed checkpoint",
    )
    origins, valid, roster, tiles = prepare(path)
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = []
        for n, p in enumerate(pool.map(predict, ((x, checkpoint) for x in tiles)), 1):
            values.append(p)
            if n % 10 == 0 or n == len(tiles):
                print(n, len(tiles), flush=True)
    taper = hann()
    probs = np.stack(values)
    maps, count = combine(origins, valid, probs, taper)
    receipt = {
        "source": pin(ROOT / "ct.json"),
        "protocol": pin(ROOT / "protocol.json"),
        "probabilities": digest(probs),
        "inputs": digest(tiles),
        "taper": digest(taper),
        "count": digest(count),
        "maps": {mode: digest(a) for mode, a in maps.items()},
        "passes": {
            mode: len(groups[0]) * len(roster) for mode, groups in MODES.items()
        },
        "windows": [
            {"origin": list(k), "input": digest(x), "probabilities": digest(p)}
            for k, x, p in zip(roster, tiles, values, strict=True)
        ],
    }
    if (ROOT / "scores.json").is_file():
        require(
            read(ROOT / "scores.json") == receipt, "CPU results differ from release"
        )
    np.savez(
        folder / "windows.npz",
        origins=np.array(origins),
        keys=np.array(list(roster)),
        valid=valid,
        probabilities=probs,
        taper=taper,
    )
    np.savez(folder / "maps.npz", count=count, **maps)
    write(folder / "scores.json", receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.checkpoint is None:
        p.error("Provide --checkpoint or INK_REFERENCE_CHECKPOINT")
    run(a.ct, a.checkpoint, a.workers, a.out)
