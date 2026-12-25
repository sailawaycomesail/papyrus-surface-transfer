"""Exploratory uniform overlap control on the already scored PHerc0841 fields."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from eight_data import ROOT, check, digest, inputs, read, require, save, scores, write
from nine_overlap import assemble, combine, predict, windows


def run(folder, out, checkpoint, workers):
    import torch

    from continuous_cpu import hann

    torch.set_num_threads(1)
    check("freeze.json")
    check("predictions.json")
    tables = {}
    row = {}
    for seg in read(ROOT / "plan.json")["segments"]:
        origins, stacks, valid = inputs(folder, seg)
        rc, v, maps, count = scores(ROOT, seg)
        require(origins == rc and np.array_equal(valid, v), "Different geometry")
        roster = windows(rc)
        tensors = [a[5:6] for a in stacks]
        tasks = (
            (k, assemble(tensors, parts), checkpoint) for k, parts in roster.items()
        )
        values = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in batched(tasks, 12):
                for k, p in pool.map(predict, batch):
                    require(np.isfinite(p).all(), "Missing window")
                    values[k] = p
                if len(values) % 60 == 0:
                    print(seg, len(values), flush=True)
        # The first input to combine counts all available contexts. Gate outputs below.
        all_centers = np.ones_like(v[:, 5:6])
        taper = hann()
        for k, p in zip(rc, maps["fixed"][:, 5], strict=True):
            require(np.array_equal(values[k][0], p), "Isolated scores differ")
        z, n = combine(rc, all_centers, values, taper)
        require(
            np.array_equal(z[:, 0] * v[:, 5], maps["overlap"][:, 5])
            and np.array_equal(n, count),
            "Weighted scores differ",
        )
        equal, n = combine(rc, all_centers, values, np.ones_like(taper))
        require(np.array_equal(n, count), "Uniform coverage changed")
        # Recompute the arithmetic mean in float64 on the contiguous parent rectangle.
        lo = np.min(rc, axis=0)
        shape = tuple(np.max(rc, axis=0) - lo + 128)
        total = np.zeros(shape, np.float64)
        num = np.zeros(shape, np.uint8)
        for coord, pred in values.items():
            r, c = np.array(coord) - lo
            total[r : r + 128, c : c + 128] += pred[0]
            num[r : r + 128, c : c + 128] += 1
        err = 0.0
        for i, (r, c) in enumerate(np.array(rc) - lo):
            roi = np.s_[r : r + 128, c : c + 128]
            require(np.array_equal(num[roi], count[i]), "Window tally differs")
            err = max(err, float(np.max(np.abs(total[roi] / num[roi] - equal[i, 0]))))
        require(err <= 2e-7, "Uniform average differs")
        tables[seg] = np.where(v[:, 5], equal[:, 0], 0).astype("<f4")
        row[seg] = {
            "contexts": len(values),
            "valid": digest(v[:, 5]),
            "equal": digest(tables[seg]),
            "isolated": digest(maps["fixed"][:, 5]),
            "hann": digest(maps["overlap"][:, 5]),
            "max_abs_vs_float64": err,
        }
        print(seg, row[seg], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "uniform.npz", **tables)
    write(out / "uniform.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fields", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Set INK_REFERENCE_CHECKPOINT or supply --checkpoint")
    run(a.fields, a.out, a.checkpoint, a.workers)
