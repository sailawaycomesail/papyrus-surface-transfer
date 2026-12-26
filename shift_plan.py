# SPDX-License-Identifier: MIT
"""Reconstruct the second local study's draw from mesh coordinates and earlier addresses."""

from collections import defaultdict, deque
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import Delaunay

from local_source import SAMPLES, digest, grid, load, scan
import local_v2
from shift_profile import training

ROOT = Path(__file__).resolve().parent / "results" / "shift"
STRATA = {"interior": 64, "edge": 48}


def windows(idx):
    z, y, x = map(int, idx)
    return (z // 2, y // 2, x // 2), {(z + dz, y, x) for dz in (-1, 0, 1)}


def reserved(sample):
    """Earlier 384 sites and all nine larger boxes, including search margins."""
    old, new = set(), set()
    for row in load("roster")["samples"][sample]["rows"]:
        src, dst = windows(row["ijk"])
        old.add(src)
        new.update(dst)
    large = json.loads((ROOT.parent / "slices" / "plan.json").read_bytes())
    for record in large["samples"][sample].values():
        a = record["selected"]
        start, shape = np.array(a["zyx_start"]), np.array(a["zyx_shape"])
        if np.any(start % 64) or np.any(shape % 64):
            raise ValueError("Expected a cube-aligned box")
        for pos in product(
            *(
                range(i, j)
                for i, j in zip(start // 64, (start + shape) // 64, strict=True)
            )
        ):
            old.add(tuple(v // 2 for v in pos))
            new.add(pos)
    return old, new


def candidates(sample):
    hull = Delaunay(training(sample)[0])
    sizes = local_v2.sizes() if sample == local_v2.SAMPLE else None
    old_limit, new_limit = [
        np.array(scan(sample, k)["header"]["shape"]) for k in ("old", "new")
    ]
    buckets = {k: defaultdict(deque) for k in STRATA}
    for key in sorted(load("source")):
        owner, seg = key.split("/")
        if owner != sample:
            continue
        points = grid(sample, seg)
        valid = (points >= 0).all(2)
        inside = np.zeros_like(valid)
        inside[valid] = hull.find_simplex(points[valid]) >= 0
        zyx = points[..., ::-1].astype(float)
        idx = np.floor(zyx / 64).astype(int)
        if sizes is not None:
            inside[valid] &= sizes[tuple((idx[valid] // 2).T)] == local_v2.N
        interior = minimum_filter(inside, 3, mode="constant")
        full = minimum_filter(valid, 3, mode="constant")
        near = np.max(np.abs(zyx - (idx * 64 + 31.5)), axis=2) <= 12
        for r, c in np.argwhere(full & near):
            pos = idx[r, c]
            if (
                pos[0] < 1
                or np.any((pos + 1) * 64 > old_limit)
                or np.any((pos + [2, 1, 1]) * 64 > new_limit)
            ):
                continue
            if sizes is not None and sizes[tuple(pos // 2)] > local_v2.N:
                continue
            group = "interior" if interior[r, c] else "edge"
            rank = digest(f"profile-v1|{sample}|{seg}|{r}|{c}".encode("ascii"))
            buckets[group][seg].append((rank, int(r), int(c), pos.tolist()))
    return buckets


def draw(sample):
    old, new = reserved(sample)
    buckets = candidates(sample)
    rows = []
    for name, target in STRATA.items():
        queues = {s: deque(sorted(q)) for s, q in sorted(buckets[name].items())}
        count = 0
        while count < target and any(queues.values()):
            for seg, q in queues.items():
                while q:
                    rank, r, c, ijk = q.popleft()
                    src, dst = windows(ijk)
                    if src in old or dst & new:
                        continue
                    old.add(src)
                    new.update(dst)
                    rows.append(
                        dict(
                            segment=seg,
                            rc=[r, c],
                            ijk=ijk,
                            split="fresh",
                            group=name,
                            rank=rank,
                        )
                    )
                    count += 1
                    break
                if count == target:
                    break
        if count != target:
            raise ValueError(f"Insufficient coverage in {sample}/{name}")
    return rows


def plan():
    return {sample: draw(sample) for sample in SAMPLES}


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2, allow_nan=False))
