"""Render 26 physical planes at the nominal pitch of the original Scroll 1 detector.

Global coordinates are zero-based. An earlier model input pixel has nominal
pitch 7.91 um. The annotation canvas has pitch 9.596 um. No image resizing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

import cross_surface as w016
import replica_plan as r46527
from cross_render import geometry
from ink import digest
from ink_split import actual_chunks, read
from pooled_grid import cells, points, sample_xyz, tangent, volume

ROOT = Path(__file__).resolve().parent / "results" / "earlier"
CASES = {"w016": "cross", "46527": "replica"}
VIEWS = (*w016.METHODS, "opposite")
PITCH_NM = 7910
POOLED_NM = 9596
CT_NM = 9362
SIDE = 64
STEP = 16
DEPTH = (np.arange(26) - 15) * (PITCH_NM / CT_NM)


def grid(case):
    g = geometry() if case == "w016" else r46527.previous()
    if digest(g) != read(ROOT.parent / CASES[case] / "grid.json")["previous_xyz"]:
        raise ValueError("Historical XYZ grid differs")
    return g


def registration(case):
    return w016.REG if case == "w016" else r46527.REG


def scan(case, method):
    reg = registration(case)
    return volume(reg["sample"], reg["old_id" if method == "previous" else "new_id"])


def block_index(rc, side=SIDE):
    """Map pooled integer pixel centers to half-open model windows or output cells."""
    rc = np.asarray(rc)
    if rc.dtype.kind not in "iu" or rc.shape[-1:] != (2,) or (rc < 0).any():
        raise ValueError("Expected nonnegative integer UV coordinates")
    return ((2 * rc.astype(np.int64) + 1) * POOLED_NM) // (2 * side * PITCH_NM)


def pooled_edges(block):
    return np.asarray(block) * (SIDE * PITCH_NM / POOLED_NM)


def controls(g, block):
    ij = np.asarray(block)
    if ij.shape != (2,) or ij.dtype.kind not in "iu" or np.any(ij < 0):
        raise ValueError("Expected one nonnegative window index")
    uv = np.arange(-1, SIDE + 1)[:, None] + ij[None, :] * SIDE + 0.5
    cr = uv * (PITCH_NM / (5 * POOLED_NM))
    start = np.floor(cr[0]).astype(int)
    stop = np.floor(cr[-1]).astype(int) + 2
    shape = np.array(g.shape[:2])
    a, b = np.maximum(start, 0), np.minimum(stop, shape)
    if np.any(a >= b):
        raise ValueError("Window lies outside trace")
    q = np.full((*tuple(stop - start), 3), -1, dtype="f4")
    i, j = a - start
    src = g[a[0] : b[0], a[1] : b[1]]
    q[i : i + len(src), j : j + src.shape[1]] = src
    y, x = (cr - start).T
    return q, np.array(np.meshgrid(y, x, indexing="ij"))


def frames(q, coords):
    """One UV pixel of halo makes derivatives independent of block boundaries."""
    q = q.astype(float)
    ok = cells(q)[tuple(np.floor(coords).astype(int))]
    xyz = np.stack(
        [
            map_coordinates(a, coords, order=1, prefilter=False)
            for a in q.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    row, r = tangent(xyz, ok, 0)
    col, c = tangent(xyz, ok, 1)
    n = np.cross(row, col)
    length = np.linalg.norm(n, axis=-1)
    use = ok & r & c & np.isfinite(length) & (length >= 1e-5)
    if not use[1:-1, 1:-1].all():
        return None
    sl = np.s_[1:-1, 1:-1]
    return xyz[sl], n[sl] / length[sl][..., None]


def local(g, block, case, method):
    q, coords = controls(g, block)
    key = "smooth" if method == "opposite" else method
    if key not in w016.METHODS:
        raise ValueError("Unknown view")
    mapped = w016.transform(q, key) if case == "w016" else r46527.mapped(q, key)
    return frames(mapped, coords)


def rays(frame, method, bounds_only=False):
    depth = DEPTH[[0, -1]] if bounds_only else DEPTH
    if method == "opposite":
        depth = -depth
    return points(*frame, np.ones((SIDE, SIDE), dtype=bool), depth)


def footprint(case, g, block):
    reg = registration(case)
    positions = set()
    for m in VIEWS:
        f = local(g, block, case, m)
        if f is None:
            return "unsupported", []
        xyz = rays(f, m, True)
        size = np.array(
            reg["source_shape_zyx" if m == "previous" else "target_shape_zyx"]
        )[::-1]
        if (xyz < 0).any() or (np.ceil(xyz) >= size).any():
            return "outside", []
        positions.update(actual_chunks(xyz))
    return "ok", sorted(map(list, positions))


def render(case, g, block, m, allowed=None):
    f = local(g, block, case, m)
    if f is None:
        raise ValueError("Incomplete geometric support")
    xyz = rays(f, m)
    if allowed is not None and not actual_chunks(xyz) <= allowed:
        raise ValueError("Unexpected measurement extent")
    return sample_xyz(scan(case, m), xyz, np.ones((SIDE, SIDE), bool))
