"""Render the frozen 26-plane comparison at the detector's nominal pitch."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from earlier_grid import CASES, ROOT, VIEWS, grid, render
from earlier_predict import digest
from ink_split import lock_or_compare, read
from probes import ncc


def window(case, g, row):
    allowed = set(map(tuple, row["chunks"]))
    return {m: render(case, g, row["block"], m, allowed) for m in VIEWS}


def correlations(rows, arrays):
    result = {}
    for group in ("validation", "separate"):
        ids = [i for i, r in enumerate(rows) if r["group"] == group]
        table = {}
        for m in VIEWS:
            corr = [ncc(arrays["previous"][i], arrays[m][i]) for i in ids]
            table[m] = [round(x, 8) if x is not None else None for x in corr]
        result[group] = table
    return result


def measure(case, out, workers):
    rows = read(ROOT / (case + "-plan.json"))["eligible"]
    g = grid(case)
    out.mkdir(parents=True, exist_ok=False)
    arrays = {
        m: np.lib.format.open_memmap(
            out / (m + ".npy"), mode="w+", dtype="u1", shape=(len(rows), 26, 64, 64)
        )
        for m in VIEWS
    }
    with ThreadPoolExecutor(workers) as pool:
        for i, d in enumerate(pool.map(lambda row: window(case, g, row), rows)):
            for m, a in d.items():
                arrays[m][i] = a
            if i % 20 == 0:
                print(i, len(rows), flush=True)
    for a in arrays.values():
        a.flush()
    result = {
        "arrays": {k: digest(a) for k, a in arrays.items()},
        "correlations": correlations(rows, arrays),
        "zero_blocks": {
            m: np.flatnonzero(~a.any(axis=(1, 2, 3))).tolist()
            for m, a in arrays.items()
        },
    }
    lock_or_compare(ROOT / (case + "-inputs.json"), result)
    (out / "case.json").write_text(json.dumps({"case": case}) + "\n")
    print(case, len(rows), "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    a = p.parse_args()
    measure(a.case, a.output, a.workers)
