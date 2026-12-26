# SPDX-License-Identifier: MIT
"""Draw new paired desktop stress cases on the known grids, blind to return outcomes."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from field_locator import RESULTS, bit, box, centers, choose, extent, fits
from field_project import read
from inspect_surface import BUNDLES, get_grid, summed, windows
from locator_requests import reserve, save


def paired(row, previous, n):
    s, seg = row["sample"], row["segment"]
    info, x, flags, codes = get_grid(s, seg, cells=8)
    limits = extent(info)
    lattice = centers(x, flags, codes, limits)
    complete = (lattice & bit(4)) != 0
    # A shifted 9x9 can only be selected within three controls of a legal center.
    allowed = maximum_filter(complete, size=7, mode="constant") & ~complete
    k, r, c = row["starter"]
    reserve(allowed, [r, c], k)
    for point in row["queries"]:
        reserve(allowed, point, 0)
    old = read(BUNDLES.parent / "projects/checks.json")[s]["field"]
    if old["segment"] == seg:
        reserve(allowed, old["center_rc"], 4)
    for point in (previous, info["query"]["rc"]):
        if point is not None:
            reserve(allowed, point, 0)
    if info["patch"] is None:
        return
    reserve(allowed, info["patch"]["center"]["rc"], 0)
    original = np.argwhere(windows(summed(codes), 8)) + 4

    def order(q):
        return sha256(f"gesture-pair-v1|{s}|{seg}|{q[0]}|{q[1]}".encode()).digest()

    used = []
    for q in sorted(np.argwhere(allowed).tolist(), key=order):
        if any(max(abs(r - q[0]), abs(c - q[1])) <= 8 for r, c in used):
            continue
        choice = choose(lattice, q)
        if choice is None or choice[0] != 4 or choice[1:] == q:
            continue
        delta = original - q
        i, j = original[np.argmin(np.einsum("ij,ij->i", delta, delta))].tolist()
        if max(abs(i - q[0]), abs(j - q[1])) >= 4 or choice[1:] == [i, j]:
            continue
        patch = x[i - 4 : i + 5, j - 4 : j + 5]
        low, size = box(patch.min((0, 1)), patch.max((0, 1)))
        offset = low.astype("f4")
        if not fits(low, size, limits) or not np.array_equal(
            patch - offset + offset, patch
        ):
            continue
        yield q, {"nearest": [i, j], "locator": choice[1:]}
        used.append(q)
        if len(used) >= n:
            return


def generate():
    rows = read(RESULTS / "requests.json")["rows"]
    old = read(BUNDLES.parent / "inspection/index.json")["rows"]
    previous = {(d["sample"], d["segment"]): d["center_rc"] for d in old}
    counts = Counter(r["sample"] for r in rows)
    used = Counter()
    cases = []
    for row in rows:
        s, seg = row["sample"], row["segment"]
        if used[s] >= 2:
            continue
        for q, choices in paired(row, previous[s, seg], 2 if counts[s] == 1 else 1):
            index = 1 + len(cases) // 2
            order = ["nearest", "locator"] if index % 2 else ["locator", "nearest"]
            for method in order:
                cases.append(
                    {
                        "pair": index,
                        "id": f"{index:02d}-{method}",
                        "sample": s,
                        "segment": seg,
                        "query": q,
                        "method": method,
                        "center": choices[method],
                    }
                )
            used[s] += 1
    return {"cases": cases}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    save(p.parse_args().output, generate())
