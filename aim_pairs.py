# SPDX-License-Identifier: MIT
"""Recreate the requested addresses for the aimed paired desktop comparison."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from field_locator import RESULTS, bit, box, centers, choose, extent, fits
from field_project import read
from inspect_surface import BUNDLES, get_grid, summed, windows
from locator_requests import save


def excluded(row):
    sample, segment = row["sample"], row["segment"]
    k, i, j = row["starter"]
    yield (i, j), k
    old = read(BUNDLES.parent / "projects/checks.json")[sample]["field"]
    if old["segment"] == segment:
        yield old["center_rc"], 4
    for item in read(RESULTS / "native.json")["cases"]:
        if item["sample"] == sample and item["segment"] == segment:
            yield item["center_rc"], item["radius"]
    for item in read(RESULTS / "pairs.json")["cases"]:
        if item["sample"] == sample and item["segment"] == segment:
            yield item["center"], 4


def overlaps(p, blocked):
    return any(max(abs(p[0] - r), abs(p[1] - c)) <= 4 + k for (r, c), k in blocked)


def draw(row, old_center, count):
    sample, segment = row["sample"], row["segment"]
    info, grid, flags, codes = get_grid(sample, segment, cells=8)
    limits = extent(info)
    lattice = centers(grid, flags, codes, limits)
    valid = (lattice & bit(4)) != 0
    # Only a shift within three steps per axis can keep this target interior.
    possible = maximum_filter(valid, size=7, mode="constant") & ~valid
    if not possible.any():
        return []
    original = np.argwhere(windows(summed(codes), 8)) + 4
    for q in [
        *row["queries"],
        old_center,
        info["query"]["rc"],
        info["patch"]["center"]["rc"],
    ]:
        if q is not None:
            possible[tuple(q)] = False
    blocked = list(excluded(row))

    def rank(q):
        return sha256(
            f"same-control-v1|{sample}|{segment}|{q[0]}|{q[1]}".encode()
        ).digest()

    chosen = []
    for q in sorted(np.argwhere(possible).tolist(), key=rank):
        pick = choose(lattice, q)
        if pick is None or pick[0] != 4 or overlaps(pick[1:], blocked):
            continue
        delta = original - q
        i, j = original[np.argmin((delta**2).sum(axis=1))].tolist()
        if (
            [i, j] == pick[1:]
            or max(abs(q[0] - i), abs(q[1] - j)) >= 4
            or overlaps([i, j], blocked)
        ):
            continue
        patch = grid[i - 4 : i + 5, j - 4 : j + 5]
        start, size = box(patch.min((0, 1)), patch.max((0, 1)))
        offset = start.astype("f4")
        if not fits(start, size, limits) or not np.array_equal(
            patch - offset + offset, patch
        ):
            continue
        chosen.append((q, {"nearest": [i, j], "locator": pick[1:]}))
        blocked.extend([([i, j], 4), (pick[1:], 4)])
        if len(chosen) == count:
            break
    return chosen


def generate():
    roster = read(RESULTS / "requests.json")["rows"]
    previous = read(BUNDLES.parent / "inspection/index.json")["rows"]
    counts = Counter(row["sample"] for row in roster)
    used = Counter()
    cases = []
    for row, record in zip(roster, previous, strict=True):
        s, seg = row["sample"], row["segment"]
        if (s, seg) != (record["sample"], record["segment"]):
            raise ValueError("Inventory order changed")
        if used[s] >= 4:
            continue
        count = 4 if counts[s] == 1 else 2
        group = draw(row, record["center_rc"], count)
        if len(group) != count:
            continue
        for query, placement in group:
            n = 1 + len(cases) // 2
            order = ["nearest", "locator"] if n % 2 else ["locator", "nearest"]
            for method in order:
                cases.append(
                    {
                        "pair": n,
                        "id": f"{n:02d}-{method}",
                        "sample": s,
                        "segment": seg,
                        "query": query,
                        "method": method,
                        "center": placement[method],
                    }
                )
            used[s] += 1
    return {"cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    save(parser.parse_args().output, generate())
