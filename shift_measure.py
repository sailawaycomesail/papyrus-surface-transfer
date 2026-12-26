# SPDX-License-Identifier: MIT
"""Gather reusable, unwindowed evidence for the new CT blocks."""

import base64
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates

from local_eval import apply_matrix, peak_evidence
from local_source import grid, load
from locator_view import surface
from shift_profile import apply_profile

METHODS = ("identity", "axial", "affine", "profile")
PATCH = (np.indices((17, 17, 17)).reshape(3, -1).T - 8)[:, ::-1]


@lru_cache(maxsize=2)
def matrices(sample):
    return load("training")[sample]["fit"]


def transfer(sample, method, xyz):
    if method == "profile":
        return apply_profile(sample, xyz)
    if method not in METHODS:
        raise ValueError("Unknown method")
    return apply_matrix(matrices(sample)[method + "_xyz"], xyz)


@lru_cache(maxsize=9)
def controls(sample, segment):
    return grid(sample, segment)


def neighborhood(sample, row):
    r, c = row["rc"]
    g = controls(sample, row["segment"])[r - 1 : r + 2, c - 1 : c + 2]
    if g.shape != (3, 3, 3) or not np.isfinite(g).all() or np.any(g < 0):
        raise ValueError("Invalid 3 by 3 control neighborhood")
    return g


def interpolate(array, origin, xyz):
    coords = (xyz.reshape(-1, 3)[:, ::-1] - origin).T
    values = map_coordinates(
        array,
        coords,
        order=1,
        output=np.float64,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    if not np.isfinite(values).all():
        return None
    return values


def moments(x, y):
    for name, values in (("source", x), ("target", y)):
        if values is None:
            return "unsupported_" + name
        if np.ptp(values) <= 32 * np.spacing(255.0):
            return "constant_" + name
    a = x - x.mean()
    b = y - y.mean()
    return [float(a @ b), float(np.linalg.norm(a)), float(np.linalg.norm(b))]


def panel(values):
    """Only for display. Preserve a common raw byte scale across placements."""
    if values is None:
        return None
    return base64.b64encode(np.rint(values).clip(0, 255).astype("u1").tobytes()).decode(
        "ascii"
    )


def sheet(g):
    return surface(g.astype("f4").astype(float), step=20)[12:29, 12:29]


def observe(sample, row, src, dst):
    g = neighborhood(sample, row)
    origin = np.array(row["ijk"]) * 64
    start = origin - [64, 0, 0]
    cube = np.rint(g[1, 1].astype(float)) + PATCH
    a = interpolate(src, origin, cube)
    u = interpolate(src, origin, sheet(g))
    evidence = dict(
        peak=peak_evidence(src, dst), cube={}, sheet={}, panels={"source": panel(u)}
    )
    for method in METHODS:
        b = interpolate(dst, start, transfer(sample, method, cube))
        v = interpolate(dst, start, sheet(transfer(sample, method, g)))
        evidence["cube"][method] = moments(a, b)
        evidence["sheet"][method] = moments(u, v)
        evidence["panels"][method] = panel(v)
    return evidence


def read(row, old, new):
    ijk = tuple(row["ijk"])
    return old.chunk(ijk), new.box(np.array(ijk) * 64 - [64, 0, 0], (192, 64, 64))
