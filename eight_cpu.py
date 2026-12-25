"""Frozen CPU inference over each complete PHerc0841 context, once per distinct input."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from eight_data import (
    ROOT,
    check,
    digest,
    inputs,
    pin,
    read,
    require,
    save,
    scores,
    write,
)
from nine_overlap import assemble, combine, predict, windows


def run(folder, seg, checkpoint, workers):
    import torch

    from continuous_cpu import hann
    from ink_reference import WEIGHTS_SHA256

    torch.set_num_threads(1)
    check("freeze.json")
    plan = read(ROOT / "plan.json")
    origins, stacks, valid = inputs(folder, seg)
    roster = windows(origins)
    for k, stack in zip(origins, stacks, strict=True):
        require(
            np.array_equal(assemble(stacks, roster[k]), stack), "Isolated stack differs"
        )
    tasks = ((k, assemble(stacks, v), checkpoint) for k, v in roster.items())
    values = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in batched(tasks, 12):
            for k, pred in pool.map(predict, batch):
                require(np.isfinite(pred).all(), "Empty view, stop before evaluation")
                values[k] = pred
            print(seg, len(values), "of", len(roster), flush=True)
    fixed = np.stack([values[k] for k in origins])
    taper = hann()
    overlap, count = combine(origins, valid, values, taper)
    report = {
        "order": plan["order"],
        "study": pin(folder / (seg + "-study.json")),
        "checkpoint": WEIGHTS_SHA256,
        "stride": 64,
        "taper": digest(taper),
        "fixed": digest(fixed),
        "overlap": digest(overlap),
        "count": digest(count),
        "windows": [{"origin": list(k), "scores": digest(values[k])} for k in roster],
    }
    save(folder / (seg + "-fixed.npz"), fixed=fixed)
    save(folder / (seg + "-overlap.npz"), overlap=overlap, count=count)
    write(folder / (seg + "-scores.json"), report)
    scores(folder, seg)
    print(seg, "validated", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--segment", choices=list(read(ROOT / "plan.json")["segments"]))
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Supply a local checkpoint or set INK_REFERENCE_CHECKPOINT")
    for seg in [a.segment] if a.segment else read(ROOT / "plan.json")["segments"]:
        run(a.folder, seg, a.checkpoint, a.workers)
