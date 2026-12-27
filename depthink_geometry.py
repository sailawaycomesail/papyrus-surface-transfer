# SPDX-License-Identifier: MIT
"""Rebuild signed CT layers on a fixed surface, using NumPy only.

Coordinates and normals are XYZ. The uint8 CT, Boolean voxel mask and integer
origin use ZYX. The two-dimensional surface mask is common to all depths.
"""

from itertools import product

import numpy as np

from physical import require, reslice


def _array(a):
    require(not np.ma.isMaskedArray(a), "Supply explicit Boolean masks.")
    return np.asarray(a)


def _real(a):
    raw = _array(a)
    require(raw.dtype.kind in "iuf", "Expected real numeric coordinates or distances.")
    return raw.astype(np.float64, copy=False)


def _taps(shape, origin, points, directions, spacing, depths):
    """Positions and directions contain only the requested rays."""
    occupied = np.zeros(shape, bool)
    limit = np.asarray(shape) - 1
    with np.errstate(over="ignore", invalid="ignore"):
        for step in depths / spacing:
            # Keep the same global-to-local arithmetic order as physical.reslice.
            q = (points + directions * step - origin[::-1])[:, ::-1]
            require(
                ((q >= 0) & (q < limit)).all(),
                "A requested depth lacks a complete interpolation footprint inside the CT.",
            )
            z, y, x = np.floor(q).astype(np.intp).T
            # Include the upper neighbors even on integer voxel centers.
            for dz, dy, dx in product((0, 1), repeat=3):
                occupied[z + dz, y + dy, x + dx] = True
    return occupied


def geometry_reference(
    ct, ct_valid, origin_zyx, xyz, normals, voxel_um, depth_um, valid
):
    """Return uint8 [depth,row,col] samples on all declared rays or raise ValueError.

    Pass a 3D Boolean ct_valid mask for the actual CT voxels and a 2D Boolean
    valid mask for the surface. Every true ray requires all eight trilinear
    neighbors on every supplied plane, even when a weight happens to be zero.
    Invalid rays are stored as zero. Keep valid alongside the result to distinguish
    these positions from genuine zero intensities. No input is modified.
    """
    a = _array(ct)
    have = _array(ct_valid)
    origin = _array(origin_zyx)
    grid = _real(xyz)
    normal = _real(normals)
    spacing = _real(voxel_um)
    depths = _real(depth_um)
    keep = _array(valid)
    require(
        a.ndim == 3 and min(a.shape) >= 2 and a.dtype == np.uint8,
        "Expected 3D uint8 CT in ZYX order.",
    )
    require(
        have.dtype == bool and have.shape == a.shape,
        "Expected a matching 3D Boolean CT mask.",
    )
    require(
        origin.shape == (3,)
        and origin.dtype.kind in "iu"
        and (origin >= 0).all()
        and (origin <= 2**31).all(),
        "Expected three nonnegative ZYX integer origin coordinates.",
    )
    require(
        keep.dtype == bool and keep.ndim == 2 and keep.any(),
        "Expected a 2D Boolean surface mask with at least one valid ray.",
    )
    require(
        grid.shape == normal.shape == (*keep.shape, 3),
        "Expected XYZ and signed normals matching the surface mask.",
    )
    require(
        spacing.ndim == 0 and np.isfinite(spacing) and spacing > 0,
        "Expected a positive finite voxel size in micrometers.",
    )
    require(
        depths.ndim == 1 and depths.size and np.isfinite(depths).all(),
        "Expected a nonempty vector of finite signed depths.",
    )
    points = grid[keep]
    directions = normal[keep]
    require(
        np.isfinite(points).all()
        and (points >= 0).all()
        and np.isfinite(directions).all(),
        "A declared valid ray has missing XYZ or direction.",
    )
    require(
        (abs(np.linalg.norm(directions, axis=-1) - 1) < 1e-5).all(),
        "Expected signed unit normals on valid rays.",
    )
    footprint = _taps(a.shape, origin, points, directions, float(spacing), depths)
    require(
        have[footprint].all(), "Missing CT voxel in a required interpolation footprint."
    )
    selected = grid.copy()
    selected[~keep] = np.nan
    values, mask = reslice(
        a, origin, selected, normal, voxel_um=float(spacing), depth_um=depths
    )
    require(
        np.array_equal(mask, np.broadcast_to(keep, mask.shape))
        and np.isfinite(values[mask]).all(),
        "Renderer support differs from the declared rays.",
    )
    return np.rint(np.where(mask, values, 0)).astype(np.uint8)
