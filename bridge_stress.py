"""Exploratory lateral shifts on the already scored test. No threshold changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bridge_depth import choose, require
from bridge_pairs import ROOT, arrays, read, replay


def window(a, axis, start, length):
    return a[(slice(None),) * axis + (slice(start, start + length),)]


def compare(ref, a, b, offset, axis):
    """Positive offset pairs earlier donor pixels with later reference pixels. No wrap."""
    length = ref.shape[axis] - abs(offset)
    require(axis in (1, 2) and length >= 5, "Insufficient overlap")
    return choose(
        window(ref, axis, max(offset, 0), length),
        window(a, axis, max(-offset, 0), length),
        window(b, axis, max(-offset, 0), length),
    )


def main_results(data):
    rows, counts = replay(data)
    trial = read("trial.json")
    out = {}
    for size in (1, 2, 4, 8, 16):
        votes = []
        for i, *_ in rows:
            ref, f, r = (data[k][i] for k in ("reference", "forward", "reverse"))
            if np.ptp(ref) == 0:
                continue
            field = trial["fields"][i]
            for axis in (1, 2):
                for offset in (size, -size):
                    decision = compare(ref, f, r, offset, axis)
                    direction = decision["direction"]
                    if size == 16 and offset == 16 and axis == 2:
                        require(
                            direction == field["results"]["shifted"]["direction"],
                            "Fixed shift differs",
                        )
                    votes.append(
                        {
                            "field": i + 1,
                            "axis": "row" if axis == 1 else "column",
                            "shift": offset,
                            "direction": direction,
                            "reason": decision["reason"],
                            "wrong_order": direction is not None
                            and direction != field["expected"],
                        }
                    )
        out[str(size)] = {
            "accepted": sum(x["direction"] is not None for x in votes),
            "wrong_order": sum(x["wrong_order"] for x in votes),
            "tested": len(votes),
            "rows": votes,
        }
    require(
        len(rows) == 32
        and counts["abstain"] == 8
        and all(q["tested"] == 104 for q in out.values()),
        "Incomplete stress test",
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    results = main_results(arrays(ROOT / "pairs.npz"))
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(results, indent=2, sort_keys=True), file=f)
    else:
        require(results == read("stress.json"), "Stress results changed")
    for k, r in results.items():
        print(
            k,
            "pixels",
            r["accepted"],
            "accepted of",
            r["tested"],
            r["wrong_order"],
            "opposite directions",
        )
