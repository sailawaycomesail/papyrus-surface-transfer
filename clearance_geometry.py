# SPDX-License-Identifier: MIT
"""Geometry for PHerc1667, always in scan 20251217075048 at level zero."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from clearance_sources import PITCH, SURFACES, grid, require, sources

MODES = {"tile": 0, "context": 127}


def bounds(rc, halo, shape):
    """RC are level-2 field origins. Return rounded control bounds with 2 extra nodes."""
    out = []
    for v, n in zip(rc, shape, strict=True):
        low = max(0, int(v) - halo)
        high = min(n - 1, int(v) + 127 + halo)
        out.append(slice(max(0, low // 5 - 2), min(n // 5, high // 5 + 4)))
    return tuple(out)


def contains(rc, box):
    return all(s.start <= v < s.stop for v, s in zip(rc, box, strict=True))


def diameter(x, valid):
    """Largest complete-quad XYZ bounding-box diagonal, in micrometres."""
    quads = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if not quads.any():
        return 0.0
    coords = np.stack(
        [x[:-1, :-1][quads], x[1:, :-1][quads], x[:-1, 1:][quads], x[1:, 1:][quads]],
        axis=1,
    )
    return float(
        np.linalg.norm(np.ptp(coords.astype("d"), axis=1), axis=1).max() * PITCH
    )


def lower_bound(um, left, right):
    """Complete bilinear quads only, then an additional 60 grid voxels per side."""
    base = max(0.0, um - left - right)
    return base, max(0.0, base - 120 * PITCH)


def nearest(x, tree):
    """Exact nearest pair. The distance to a set is 1-Lipschitz.

    Start with an upper bound on every 83rd control in row-major order.
    For each remaining point subtract its distance from a nearby sample
    from that sample's exact nearest-set distance. Only points that can
    improve the upper bound need full queries. Ties keep the sample.
    """
    require(len(x) > 0 and tree.n > 0, "Empty nearest-neighbor set")
    sparse = x[::83]
    d, j = tree.query(sparse)
    k = int(d.argmin())
    best = d[k]
    if best > 0:
        ds, js = cKDTree(sparse).query(x)
        possible = np.flatnonzero(d[js] - ds <= best + 1.0e-8)
        if len(possible):
            candidate, idx = tree.query(x[possible], distance_upper_bound=best)
            u = int(candidate.argmin())
            if candidate[u] < best:
                return int(possible[u]), int(idx[u]), float(candidate[u])
    return k * 83, int(j[k]), float(best)


def training(plane, case, halo):
    ledger = sources()[case]["training"]
    active = np.zeros(plane.shape[:2], bool)
    valid = plane[..., 0] != -1
    empty = 0
    for r, c, _ in ledger["potential"]:
        box = bounds((r, c), halo, ledger["shape"])
        active[box] = True
        empty += int(not valid[box].any())
    require(not empty, "Unresolved historical block")
    use = active & valid
    biggest = max(
        diameter(plane[y : y + 129], use[y : y + 129])
        for y in range(0, len(plane), 128)
    )
    stats = {
        "diameter": biggest,
        "valid": int(use.sum()),
        "missing": int((active & ~valid).sum()),
        "empty_blocks": empty,
        "n_blocks": len(ledger["potential"]),
    }
    return stats, cKDTree(plane[use], leafsize=24)


def footprint(q, origin, halo, plane):
    box = bounds(origin, halo, sources()[q]["training"]["shape"])
    x = plane[box]
    ok = x[..., 0] != -1
    require(ok.any(), "No usable candidate geometry")
    stats = {
        "count": int(ok.sum()),
        "missing": int((~ok).sum()),
        "diameter": diameter(x, ok),
    }
    return stats, x[ok].astype("d")


def subset(q, plane, fields):
    """Compact geometry, picked without knowledge of historical mask contents."""
    shape = sources()[q]["training"]["shape"]
    active = np.zeros(plane.shape[:2], bool)
    for f in fields:
        if q == f["case"]:
            active[bounds(f["origin"], 0, shape)] = True
        for mode in MODES:
            if q == f["case"]:
                for pair in f[mode]["dist"].values():
                    active[tuple(pair["candidate_rc"])] = True
            active[tuple(f[mode]["dist"][q]["other_rc"])] = True
    for r, c, _ in sources()[q]["training"]["presence"]:
        active[bounds((r, c), 0, shape)] = True
    return np.argwhere(active).astype("<i2"), plane[active]


def full(cache, fetch, fields, controls, expected):
    """Exhaustively verify nearest distances, missing counts and geometry bounds."""
    candidates = {}
    for q in sorted({f["case"] for f in fields}):
        plane = grid(cache, q, fetch)
        for mode, h in MODES.items():
            for k, f in enumerate(fields):
                if f["case"] != q:
                    continue
                stats, x = footprint(q, f["origin"], h, plane)
                for key, value in stats.items():
                    require(
                        abs(value - f[mode][key]) <= 1.0e-7,
                        "Changed candidate footprint",
                    )
                candidates[mode, k] = x
        del plane
    for q in SURFACES:
        plane = grid(cache, q, fetch)
        rc, xyz = subset(q, plane, fields)
        require(
            np.array_equal(rc, controls[q][0]) and np.array_equal(xyz, controls[q][1]),
            "Sparse XYZ changed",
        )
        for mode, h in MODES.items():
            stats, tree = training(plane, q, h)
            for key, value in stats.items():
                require(
                    abs(value - expected[mode][q][key]) <= 1.0e-7,
                    "Changed historical footprint",
                )
            for k, f in enumerate(fields):
                # Pair endpoints are verified separately. Exact ties may pick any pair.
                _, _, d = nearest(candidates[mode, k], tree)
                require(
                    abs(d * PITCH - f[mode]["dist"][q]["um"]) < 1.0e-7,
                    f"Wrong minimum {q} {mode} field {k}",
                )
            del tree
        del plane
        print(q, "matched both searches across", len(fields), "fields", flush=True)


def lookup(controls, rc):
    """Gather XYZ at the specified absolute control-grid addresses from a sparse table."""
    points, xyz = controls
    a = np.asarray(rc, dtype=np.int64)
    require(
        a.shape[-1:] == (2,) and np.all((a >= 0) & (a < 32768)), "Bad control address"
    )
    indices = points[:, 0].astype(np.int64) * 32768 + points[:, 1]
    ids = a[..., 0] * 32768 + a[..., 1]
    pos = np.searchsorted(indices, ids)
    require(
        np.all(pos < len(indices)) and np.array_equal(indices[pos], ids),
        "Absent control",
    )
    return xyz[pos]


def coordinates(controls, rc):
    """Bilinear surface point in absolute XYZ voxels. Never interpolate through a hole."""
    loc = (np.asarray(rc, dtype=np.float64) + 0.5) / 5
    ij = np.floor(loc).astype(np.int32)
    ab = loc - ij
    out = np.zeros((len(loc), 3))
    for di, dj in product(range(2), repeat=2):
        node = lookup(controls, ij + (di, dj))
        require(np.all(node > 0), "Missing bounding control")
        w = (ab[:, 0] if di else 1 - ab[:, 0]) * (ab[:, 1] if dj else 1 - ab[:, 1])
        out += node * w[:, None]
    return out
