"""Select GP windows from annotation support and geometry without ink classes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import cross_labels as c
import replica_labels as r
from earlier_grid import (
    CASES,
    PITCH_NM,
    POOLED_NM,
    ROOT,
    SIDE,
    block_index,
    footprint,
    grid,
)
from ink_split import lock_or_compare, read


def layer(case, cache, name):
    if case == "w016":
        return c.read_layer(cache, name, read(c.SOURCE)["arrays"][name], {})
    pins = read(r.SOURCE) if name != c.LAYERS[2] else read(r.INK)
    return r.layer(
        cache, name, pins["inklabels"] if name == "inklabels" else pins["arrays"][name]
    )


def coords(d):
    return np.concatenate(
        [np.argwhere(d[ij]) + np.asarray(ij) * 128 for ij in sorted(d)]
    )


def masks(case, cache):
    val, train = [coords(layer(case, cache, k)) for k in c.LAYERS[:2]]
    if [len(val), len(train)] != {"w016": [178146, 500381], "46527": [161051, 428993]}[
        case
    ]:
        raise ValueError("Wrong support totals")
    return val, train


def separated(block, origins):
    """No interior or one-pixel tangent halo may touch a validation tile in UV."""
    start = np.asarray(block, dtype=np.int64) * SIDE
    lo = (start - 1) * PITCH_NM
    hi = (start + SIDE + 1) * PITCH_NM
    return bool(
        np.all(
            np.any(
                ((origins + 128) * POOLED_NM <= lo) | (origins * POOLED_NM >= hi),
                axis=1,
            )
        )
    )


def select(case, cache):
    val, train = masks(case, cache)
    origins = np.unique(val // 128, axis=0) * 128
    if origins.tolist() != read(ROOT.parent / CASES[case] / "origins.json"):
        raise ValueError("Changed validation neighborhoods")
    g = grid(case)
    earlier = ROOT.parent / CASES[case]
    old = read(earlier / "plan.json")
    old = old if isinstance(old, list) else old["validation"]
    history = {
        tuple(z)
        for r in old + read(earlier / "survey.json")["sites"]
        for z in r["footprint_zyx"]
    }
    rows = []
    denied = []
    counts = {}
    for group, xy in [("validation", val), ("separate", train)]:
        blocks, n = np.unique(block_index(xy), axis=0, return_counts=True)
        totals = Counter()
        reference = np.array([r["block"] for r in rows])
        reserved = history | {tuple(z) for r in rows for z in r["chunks"]}
        for ij, k in zip(blocks, n, strict=True):
            block = ij.tolist()
            if group == "separate" and not separated(block, origins):
                status = "near_validation"
            elif (
                group == "separate" and (np.abs(ij - reference).max(axis=1) <= 1).any()
            ):
                status = "neighbor"
            else:
                status, used = footprint(case, g, block)
                if (
                    group == "separate"
                    and status == "ok"
                    and reserved.intersection(map(tuple, used))
                ):
                    status = "shared_ct"
            totals[status + "_blocks"] += 1
            totals[status + "_pixels"] += int(k)
            if status == "ok":
                rows.append({"group": group, "block": block, "chunks": used})
            else:
                denied.append([group, block, status])
        counts[group] = dict(totals)
    if len({tuple(r["block"]) for r in rows}) != len(rows):
        raise ValueError("Repeated model inputs")
    return {"case": case, "eligible": rows, "excluded": denied, "counts": counts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    result = select(args.case, args.cache)
    lock_or_compare(ROOT / (args.case + "-plan.json"), result)
    print(args.case, result["counts"])
