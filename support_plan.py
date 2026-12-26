# SPDX-License-Identifier: MIT
"""Geometry-only check and render-crop recovery for the PHerc0343P fine fields.

Coordinates are local XYZ, storage shapes are ZYX. No image reads, I/O or
padding. Callers must independently authenticate the field, validate edits and
verify every source object before rendering. See SUPPORT_PLAN.md.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

# PHerc0343P masked level zero, as pinned by fine_reader.
SCAN_ZYX = (20714, 13155, 13155)
BLOCK = 128
MAX_SIDE = 640
MAX_BYTES = 64 * 1024**2  # logical, unpadded uint8 volume
DEPTHS = (-51.84, -25.92, 0.0, 25.92, 51.84)
VOXEL_UM = 2.215
SIDE = 312
MARGIN = 0.001
SCALE = float(np.float32(VOXEL_UM / (20 * 8.64)))
PHASE = float(np.float32(2.5 / SCALE)) - 389 / 2


def _triple(value, name):
    if not (
        isinstance(value, (tuple, list, np.ndarray))
        and not np.ma.isMaskedArray(value)
        and np.ndim(value) == 1
        and len(value) == 3
        and all(
            (type(v) is int or isinstance(v, np.integer))
            and 0 <= int(v) < max(SCAN_ZYX)
            for v in value
        )
    ):
        raise ValueError(f"Expected three bounded nonnegative integers for {name}")
    return np.asarray(value, dtype=np.int64)


def _origin(value):
    origin = _triple(value, "origin_xyz")
    if (origin[::-1] >= SCAN_ZYX).any():
        raise ValueError("Origin outside the fine scan")
    return origin


def _check_size(size):
    if (size < 2).any() or (size > MAX_SIDE).any() or np.prod(size) > MAX_BYTES:
        raise ValueError("Crop must have 2–640 voxels per axis and fit in 64 MiB")


def _grid(grid):
    x = np.asarray(grid)
    if not (
        x.shape == (5, 5, 3)
        and x.dtype.kind == "f"
        and x.dtype.itemsize == 4
        and not np.ma.isMaskedArray(grid)
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x < MAX_SIDE).all()
    ):
        raise ValueError("Expected a complete 5×5×3 float32 local XYZ grid")
    return x.astype(np.float64)


def _corner_normals(g):
    # Same within-field face tests as field_return.check_faces. That caller
    # also checks neighboring parent cells and the full return path.
    du, dv = np.diff(g, axis=1), np.diff(g, axis=0)
    normals = np.stack(
        [np.cross(u, v) for u in (du[:-1], du[1:]) for v in (dv[:, :-1], dv[:, 1:])]
    )
    if ((normals * normals).sum(-1) <= 1e-4).any() or any(
        ((a * b).sum(-1) <= 0).any() for a, b in combinations(normals, 2)
    ):
        raise ValueError("Collapsed or inconsistent surface cell")
    return normals


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if (length <= 1e-8).any():
        raise ValueError("Degenerate surface normal")
    return v / length


def coordinates(grid):
    """Return [5,312,312,3] float64 local XYZ for the fixed linear renderer."""
    g = _grid(grid)
    _corner_normals(g)
    # Column tangent cross row tangent. The outer knots use one-sided chords.
    dr, dc = np.gradient(g, axis=(0, 1))
    normals = _unit(np.cross(dc, dr))
    q = (np.arange(SIDE) + PHASE) * SCALE
    index = np.floor(q).astype(int)
    f = (q - index)[:, None]

    def blend(a):
        row = a[:, index] * (1 - f) + a[:, index + 1] * f
        v = f[:, None]
        return row[index] * (1 - v) + row[index + 1] * v

    point = blend(g)
    direction = _unit(blend(normals))
    distance = np.array(DEPTHS)[:, None, None, None] / VOXEL_UM
    return point + direction * distance


def _check_local(grid, size):
    if (_grid(grid) >= size).any():
        raise ValueError("A control is outside the local CT")


def _clearance(points, size):
    # Signed distance to the closest outer voxel-center plane.
    margin = np.full(points.shape[:-1], np.inf)
    for a in range(3):
        v = points[..., a]
        np.minimum(margin, v, out=margin)
        np.minimum(margin, size[a] - 1 - v, out=margin)
    return margin


def mask(grid, shape_zyx):
    """True outside closed native support. Endpoints trigger the separate margin."""
    size = _triple(shape_zyx, "shape_zyx")[::-1]
    _check_size(size)
    _check_local(grid, size)
    return _clearance(coordinates(grid), size) < 0


def rebase(grid, old_origin_xyz, new_origin_xyz):
    """Translate to a render-only crop. Refuse any loss of XYZ or rounded address."""
    old, new = _origin(old_origin_xyz), _origin(new_origin_xyz)
    shift = old - new
    if (shift % 2).any():
        raise ValueError("Origin parity changed")
    x = _grid(grid)
    y = (x + shift).astype("<f4")
    stored = _grid(y)
    if not (
        np.array_equal(stored - shift, x)
        and np.array_equal(stored + new, x + old)
        and np.array_equal(np.rint(stored) + new, np.rint(x) + old)
    ):
        raise ValueError("Rebasing would change float32 controls or rounded addresses")
    return y


def _metrics(p, size):
    margin = _clearance(p, size)
    outside = np.count_nonzero(margin < 0, axis=(1, 2))
    near = np.count_nonzero(margin <= MARGIN, axis=(1, 2))
    return {
        "outside": int(outside.sum()),
        "outside_by_depth": outside.tolist(),
        "near": int(near.sum()),
        "near_by_depth": near.tolist(),
        "minimum": float(margin.min()),
        "minimum_by_depth": margin.min(axis=(1, 2)).tolist(),
    }


def _verify_extension(grids, points, old, new, size):
    _check_size(size)
    result = {}
    for key, grid in grids.items():
        shifted = rebase(grid, old, new)
        _check_local(shifted, size)
        p = coordinates(shifted)
        error = float(np.abs(p - points[key] - (old - new)).max())
        if error > 1e-8:
            raise ValueError("Rebased sampling coordinates moved")
        info = _metrics(p, size)
        if info["near"]:
            raise ValueError("Insufficient sampling margin after rebasing")
        result[key] = info
    return result


def plan(base, edited, origin_xyz, shape_zyx):
    """Plan one shared crop using only blocks already intersecting the input.

    The original and proposed boxes are half-open. A blocked plan has no usable
    result and returns the original dimensions. A near count includes outside
    samples. The result must have zero near samples for both surfaces.
    """
    start = _origin(origin_xyz)
    size = _triple(shape_zyx, "shape_zyx")[::-1]
    _check_size(size)
    end = start + size
    limit = np.array(SCAN_ZYX[::-1])
    if (end > limit).any():
        raise ValueError("Crop extends outside the fine scan")
    grids = {"base": base, "edited": edited}
    for grid in grids.values():
        _check_local(grid, size)
    normals = [_corner_normals(_grid(grid)) for grid in grids.values()]
    if ((normals[0] * normals[1]).sum(-1) <= 0).any():
        raise ValueError("Reversed surface cell")
    points = {k: coordinates(g) for k, g in grids.items()}
    original = {k: _metrics(p, size) for k, p in points.items()}
    first, last = start // BLOCK, (end - 1) // BLOCK
    failures = []

    def report(status, strategy, lo, hi, result):
        return {
            "status": status,
            "strategy": strategy,
            "reason": failures[-1]["reason"] if status == "blocked" else "",
            "attempts_rejected": failures,
            "origin_xyz": lo.tolist(),
            "shape_zyx": (hi - lo)[::-1].tolist(),
            "original": original,
            "result": result,
            "margin_voxels": MARGIN,
            "depths_um": list(DEPTHS),
            "chunk_count": int(np.prod(last - first + 1)),
            "extra_source_chunks": 0,
            "extra_ct_bytes": int(np.prod(hi - lo) - np.prod(size)),
        }

    if not any(m["near"] for m in original.values()):
        return report("unchanged", "unchanged", start, end, original)

    # Extend both ends of affected axes within the same native blocks. At the
    # low end move an even number of voxels so half-to-even ties stay put.
    low = np.array([min(p[..., i].min() for p in points.values()) for i in range(3)])
    high = (
        size
        - 1
        - np.array([max(p[..., i].max() for p in points.values()) for i in range(3)])
    )
    affected = (low <= MARGIN) | (high <= MARGIN)
    whole_lo = np.where(affected, first * BLOCK + start % 2, start)
    whole_hi = np.where(affected, np.minimum((last + 1) * BLOCK, limit), end)

    # Strictly greater than MARGIN, including the exact integer boundary case.
    def needed(clearance):
        return np.maximum(0, np.floor(MARGIN - clearance).astype(int) + 1)

    minimal_lo = start - 2 * ((needed(low) + 1) // 2)
    minimal_hi = end + needed(high)
    for strategy, lo, hi in (
        ("whole", whole_lo, whole_hi),
        ("minimal", minimal_lo, minimal_hi),
    ):
        if (lo < whole_lo).any() or (hi > whole_hi).any():
            reason = "Insufficient support in the original source blocks"
        else:
            try:
                result = _verify_extension(grids, points, start, lo, hi - lo)
            except ValueError as exc:
                reason = str(exc)
            else:
                return report("extended", strategy, lo, hi, result)
        failures.append({"strategy": strategy, "reason": reason})
    return report("blocked", "blocked", start, end, None)
