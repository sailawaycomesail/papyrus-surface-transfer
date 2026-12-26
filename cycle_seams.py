"""Measure one-pixel score changes on a 64-step grid and at its half steps."""

from __future__ import annotations

import math

import numpy as np

OFFSETS = (0, 32, 64, 96)


def _index(origins):
    """Index a sparse set of disjoint tiles without allocating a full canvas."""
    index = {}
    for i, pair in enumerate(origins):
        if not (
            isinstance(pair, (tuple, list, np.ndarray))
            and np.ndim(pair) == 1
            and len(pair) == 2
            and all(
                isinstance(x, (int, np.integer))
                and not isinstance(x, (bool, np.bool_))
                and int(x) >= 0
                and int(x) % 128 == 0
                for x in pair
            )
        ):
            raise ValueError("Use nonnegative row, column origins on the 128 lattice")
        key = tuple(map(int, pair))
        if key in index:
            raise ValueError("Duplicate origin")
        index[key] = i
    if not index:
        raise ValueError("No tiles")
    return index


def jumps(origins, mask, scores):
    """Sum jumps across lines at offsets 0, 32, 64 and 96 modulo 128.

    Pass one segment at a time, with matching [tile,128,128] bool support
    and float32 scores. A line at k compares k-1 to k. Compare the same
    location along that line with parallel jumps at k-16 and k+16. All six
    samples must be supported. At offset zero require a true neighbor.
    Pool row and column crossings, counting each once. For each offset
    return the count, sum of absolute central jumps and sum of the per-pair
    average absolute flank jump. Unsupported scores need not be finite.
    """
    index = _index(origins)
    shape = (len(index), 128, 128)
    if not (
        isinstance(mask, np.ndarray)
        and mask.dtype == bool
        and mask.shape == shape
        and isinstance(scores, np.ndarray)
        and scores.dtype == np.float32
        and scores.shape == shape
    ):
        raise ValueError("Expected bool mask and float32 scores with shape [n,128,128]")
    if np.any(mask & ~np.isfinite(scores)):
        raise ValueError("Nonfinite score on support")

    out = {str(k): {"n": 0, "edge": 0.0, "flanks": 0.0} for k in OFFSETS}
    same = np.arange(len(index))[:, None]
    for axis, (dr, dc) in enumerate(((128, 0), (0, 128)), start=1):
        support = mask.swapaxes(1, axis)
        values = scores.swapaxes(1, axis)
        links = [
            (i, index[r + dr, c + dc])
            for (r, c), i in index.items()
            if (r + dr, c + dc) in index
        ]
        for k in OFFSETS:
            if k == 0 and not links:
                continue
            # At a tile boundary, the first three indices wrap into the
            # preceding tile. Internal lines use only their own tile.
            tiles = np.asarray(links)[:, [0, 0, 0, 1, 1, 1]] if k == 0 else same
            points = (k + np.array([-17, -16, -1, 0, 15, 16])) % 128
            use = support[tiles, points].all(axis=1)
            x = values[tiles, points].swapaxes(1, 2)[use].astype(np.float64)
            left, edge, right = np.abs(x[:, 1::2] - x[:, ::2]).sum(axis=0)
            row = out[str(k)]
            row["n"] += len(x)
            row["edge"] += float(edge)
            row["flanks"] += float((left + right) / 2)
    return out


def summarize(results):
    """Pool raw counts and sums by offset, then divide edge by flanks.

    Each contributing crossing has equal weight. A missing or flat flank
    baseline gives a null ratio. Empty pools retain zeros for all sums.
    """
    groups = list(results)
    keys = [str(k) for k in OFFSETS]
    if any(not isinstance(g, dict) or set(g) != set(keys) for g in groups):
        raise ValueError("Expected all four jump offsets")
    out = {}
    for key in keys:
        rows = [g[key] for g in groups]
        for row in rows:
            if not (
                isinstance(row, dict)
                and set(row) == {"n", "edge", "flanks"}
                and type(row["n"]) is int
                and row["n"] >= 0
                and all(
                    type(row[k]) in (int, float)
                    and math.isfinite(row[k])
                    and row[k] >= 0
                    and (row["n"] or row[k] == 0)
                    for k in ("edge", "flanks")
                )
            ):
                raise ValueError("Invalid jump counts or sums")
        edge = math.fsum(row["edge"] for row in rows)
        flanks = math.fsum(row["flanks"] for row in rows)
        out[key] = {
            "n": sum(row["n"] for row in rows),
            "edge": edge,
            "flanks": flanks,
            "ratio": edge / flanks if flanks else None,
        }
    return out
