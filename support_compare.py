# SPDX-License-Identifier: MIT
"""Compare tight, recovered and separately shifted native renders in the validation study."""

from __future__ import annotations

import numpy as np

import fine_reader as raw
import support_plan as support
import support_render as renderer
from field_return import require

MODES = ("stress", "saved", "directed")
KEYS = ("tight", "extended", "shifted", "outside")


def goal(row, base, mode):
    """Return the locked (local row, local column), pulse count and requested Y sign."""
    require(mode in MODES, "Unknown edit type")
    if mode == "stress":
        return None
    if mode == "saved":
        return [2, 2], 48, 0
    sign = int(np.sign(row["motion_y"]))
    rc = np.unravel_index(np.argmax(base[..., 1] * sign), (5, 5))
    return np.clip(rc, 1, 3).tolist(), 68, sign


def reference(grid, row, mode):
    """Choose a different box using only geometry. Never inspect the rendered values."""
    require(mode in MODES, "Unknown edit type")
    start = row["origin_zyx"]
    size = row["shape_zyx"]
    options = [row["shift_y"]]
    if mode != "stress":
        sign = int(np.sign(row["motion_y"]))
        options.extend([2 * sign, -2 * sign, -4 * sign])
    for dy in options:
        other = np.add(start, [0, dy, 0]).tolist()
        if min(other) < 0 or (np.add(other, size) > raw.SHAPE).any():
            continue
        a, b = (raw.prepare([[v, np.add(v, size).tolist()]]) for v in (start, other))
        if not set(b["objects"]) <= set(a["objects"]):
            continue
        try:
            shifted = support.rebase(grid, start[::-1], other[::-1])
        except ValueError:
            continue
        pos = support.coordinates(shifted)
        dist = np.minimum(pos, np.asarray(size[::-1]) - 1 - pos)
        if dist.min() > support.MARGIN:
            return dy
    return None


def count(a, b, mask):
    """Integer absolute errors, including unchanged samples, unsigned inputs."""
    diff = np.abs(a[mask].astype(np.int16) - b[mask])
    return {
        "samples": int(diff.size),
        "different": int(np.count_nonzero(diff)),
        "over_one": int(np.count_nonzero(diff > 1)),
        "maximum": int(diff.max()) if diff.size else None,
        "absolute_sum": int(diff.sum()),
        "zeros": int(np.count_nonzero(a[mask] == 0)),
        "reference_zeros": int(np.count_nonzero(b[mask] == 0)),
    }


def measure(tight, extended, shifted, outside):
    require(
        all(
            a.dtype == np.uint8 and a.shape == (5, 312, 312)
            for a in (tight, extended, shifted)
        )
        and outside.shape == tight.shape
        and outside.dtype == bool,
        "Unexpected stack shape or type",
    )
    return {
        k: {
            name: count(stack, shifted, mask)
            for name, stack in (("tight", tight), ("extended", extended))
        }
        for k, mask in (("outside", outside), ("inside", ~outside))
    }


def native_comparison(case, row, mode, cache, appimage):
    """Never use the shifted box for the initial grid. It need only cover this edit."""
    dy = reference(case.edited, row, mode)
    require(dy is not None, "No independent supported reference")
    origin = case.spec["origin_xyz"]
    shape = case.spec["shape_zyx"]
    require(
        row["origin_zyx"] == origin[::-1] and row["shape_zyx"] == shape,
        "Wrong original box",
    )
    ct, (_, edited) = case.crop(cache)
    loc = np.add(origin, [0, dy, 0]).tolist()
    ref = raw.Reader(cache, budget=0, workers=1, pins=case.pins).read(
        *renderer._box(loc, shape)
    )
    ref_grid = support.rebase(case.edited, origin, loc)
    tight = renderer.render(case.original_ct, (case.edited,), appimage)[0]
    extended = (
        tight.copy()
        if case.receipt["plan"]["status"] == "unchanged"
        else renderer.render(ct, (edited,), appimage)[0]
    )
    shifted = renderer.render(ref, (ref_grid,), appimage)[0]
    outside = support.mask(case.edited, shape)
    require(
        outside.sum() == case.receipt["plan"]["original"]["edited"]["outside"],
        "Wrong mask count",
    )
    return {
        "tight": tight,
        "extended": extended,
        "shifted": shifted,
        "outside": outside,
    }
