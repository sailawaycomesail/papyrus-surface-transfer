# SPDX-License-Identifier: MIT
"""Read paired 148 × 148 native XY sections and intersect the measured triangles."""

from __future__ import annotations

import base64
from itertools import product

import numpy as np
from atlas_render import METHODS, geometry, manifest
from local_ct import volume
from locator_view import lines

SIDE = 148


def raw(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def anchors(sample, mask, stats):
    """The example, two post hoc extremes, then a grid of descriptive locations."""
    lo = np.array(stats["origin_rc"])
    size = stats["shape_rc"]
    pos = np.argwhere(mask)
    diff = stats["scores"][2]["comparison"]["variable"]["profile_against"]["affine"]
    chosen = {}
    if sample == "PHerc0343":
        chosen[(53, 149)] = "Near the VC3D example"
    for key, item in [("worst", "loss"), ("best", "gain")]:
        chosen.setdefault(
            tuple(diff[key + "_cell"]), "Largest profile " + item + " vs affine"
        )
    for i, j in product(range(0, size[0], 28), range(0, size[1], 32)):
        base = lo + [i, j]
        pts = pos[((pos >= base) & (pos < base + [28, 32])).all(1)]
        if len(pts):
            ij = np.argmin(np.sum((pts - (base + [13.5, 15.5])) ** 2, 1))
            chosen.setdefault(tuple(pts[ij]), "Grid sample")
    return [(int(r), int(c), title) for (r, c), title in chosen.items()]


def _locations(grids, mask, rows):
    for r, c, title in rows:
        if not (
            all(
                isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                for i in (r, c)
            )
            and 0 <= r < mask.shape[0]
            and 0 <= c < mask.shape[1]
            and mask[r, c]
        ):
            raise ValueError(
                "Station needs the global row and column of a retained cell"
            )
        if not isinstance(title, str) or not title.strip():
            raise ValueError("A nonempty station title is required")

        def midpoint(view, r=r, c=c):
            a = grids[view]
            return 0.5 * (a[r, c].astype(float) + a[r + 1, c + 1])

        center = midpoint("source")
        x, y = np.rint(center[:2]).astype(int) - SIDE // 2
        yield (
            int(r),
            int(c),
            title,
            int(x),
            int(y),
            round(center[2]),
            round(midpoint("profile")[2]),
        )


def footprints(sample, anchors):
    """Map global (row, column, title) triples to sorted old/new logical ZYX cubes."""
    grids, mask = geometry(sample)
    need = {"old": set(), "new": set()}
    for _, _, _, x, y, zo, zn in _locations(grids, mask, anchors):
        for side, z in (("old", zo), ("new", zn)):
            need[side].update(
                product(
                    [z // 64],
                    range(y // 64, (y + SIDE - 1) // 64 + 1),
                    range(x // 64, (x + SIDE - 1) // 64 + 1),
                )
            )
    return {k: sorted(v) for k, v in need.items()}


def traces(grid, mask, lo, z, x, y):
    """Clip at the cell level. Endpoints can extend beyond the visible XY box."""
    a = grid.astype(float)
    corners = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]], 2)
    near = mask & (
        (corners.min(2) <= [x + SIDE, y + SIDE, z])
        & (corners.max(2) >= [x - 1, y - 1, z])
    ).all(2)
    segments = []
    for r, c in np.argwhere(near):
        for seg in lines(a[r : r + 2, c : c + 2], z):
            pts = np.array(seg) - np.array([lo[1] - c, lo[0] - r, x, y])
            segments.append(pts.round(4).tolist())
    return segments


def _read(grids, mask, rows, readers):
    lo = np.argwhere(mask).min(0)
    results = []
    for r, c, title, x, y, zo, zn in _locations(grids, mask, rows):
        datum = {"rc": [r, c], "title": title}
        for side, z in (("old", zo), ("new", zn)):
            plane = readers[side].box((z, y, x), (1, SIDE, SIDE))[0]
            datum[side] = {
                "z": z,
                "origin": [x, y],
                "pixels": raw(plane),
                "valid": raw(np.packbits(np.ones(plane.size, bool))),
            }
        datum["lines"] = {
            m: traces(grids[m], mask, lo, zo if m == "source" else zn, x, y)
            for m in METHODS
        }
        results.append(datum)
    return results


def stations(sample, anchors, cache, *, fetch=False, pins=None):
    """Return atlas station records from global (row, column, title) triples.

    Pass additional local_ct pins as {key: [length, sha256]}. Existing pins cannot
    be changed. The two scans have a shared XY origin and separate integer planes.
    """
    grids, mask = geometry(sample)
    ledger = manifest()["ranges"]
    for key, pair in (pins or {}).items():
        if ledger.setdefault(key, list(pair)) != list(pair):
            raise ValueError("An extra pin conflicts with the atlas manifest")
    readers = {
        side: volume(sample, side, cache, fetch=fetch, pins=ledger)
        for side in ("old", "new")
    }
    return _read(grids, mask, anchors, readers)
