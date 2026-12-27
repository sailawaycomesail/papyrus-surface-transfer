# SPDX-License-Identifier: MIT
"""Compare candidate depth schedules on a known CT, XYZ grid and layer stack.

This estimates signed depths along the supplied normals. It cannot discover
the CT origin, tell why the plane order changed or certify a file. Retain
the original input and check its full digest separately. NumPy only.
"""

from collections.abc import Mapping
from itertools import product

import numpy as np
from physical import require, reslice


def default_schedules():
    """Center and signed step in micrometers for two PHerc0814 conventions."""
    return {
        f"{center:+.4f}_{step:+.3f}": center + step * np.arange(-10, 11)
        for center, step in product(
            (-1.1995, 0.0, 1.1995), (-9.596, -9.362, 9.362, 9.596)
        )
    }


def _stencil(size):
    return np.unique(np.rint(np.linspace(0.125, 0.875, 5) * (size - 1)).astype(int))


def identify(
    ct, origin_zyx, xyz, normals, stack, *, voxel_um, schedules=None, valid=None
):
    """Choose among named physical depth vectors on equal CT support.

    Supply a uint8 [plane,row,column] stack, corresponding global XYZ voxels
    and signed unit normals on this exact grid. Mark missing stack entries
    in an optional boolean mask of the same shape. Zero is a real value.
    Schedules maps at least two names to vectors of signed depths in µm.
    Omitting it tests only the 12 historical 21-plane hypotheses above.

    Rank by mean absolute byte error on a 5×5 spatial stencil across all
    planes. Require at least 100 common samples spanning at least 12 planes,
    MAE ≤0.10 and a runner-up gap ≥0.50. Check every supported position on
    the selected schedule. Require another 100 samples outside the stencil
    and MAE ≤0.10 both there and across the full covered footprint. These thresholds target near-exact reproductions.
    A refusal has selected=None. Mismatches and unchecked positions remain
    explicit even if a schedule is identified.
    """
    stack = np.asarray(stack)
    xyz, normals = np.asarray(xyz), np.asarray(normals)
    require(
        stack.ndim == 3 and stack.dtype == np.uint8 and min(stack.shape) > 0,
        "Expected a uint8 stack of shape (planes, rows, columns).",
    )
    require(
        xyz.shape == normals.shape == (*stack.shape[1:], 3)
        and xyz.dtype.kind in "fiu"
        and normals.dtype.kind in "fiu",
        "XYZ and signed normals must match the stack's spatial grid.",
    )
    valid = np.ones_like(stack, bool) if valid is None else np.asarray(valid)
    require(
        valid.shape == stack.shape and valid.dtype == bool,
        "Expected a matching boolean mask.",
    )
    choices = default_schedules() if schedules is None else schedules
    require(
        isinstance(choices, Mapping) and len(choices) >= 2,
        "Supply at least two candidate schedules.",
    )
    depths = {}
    for name, values in choices.items():
        a = np.asarray(values)
        require(
            isinstance(name, str)
            and name.strip()
            and a.shape == (len(stack),)
            and a.dtype.kind in "fiu"
            and np.isfinite(a).all(),
            "Each schedule needs a name and one finite depth in µm per plane.",
        )
        depths[name] = a.astype(float)

    rows, cols = map(_stencil, stack.shape[1:])
    points = np.ix_(rows, cols)
    positions = np.ix_(np.arange(len(stack)), rows, cols)
    subset = stack[positions]
    common = valid[positions].copy()
    estimates = {}
    for name, depth in depths.items():
        image, mask = reslice(
            ct,
            origin_zyx,
            xyz[points],
            normals[points],
            voxel_um=voxel_um,
            depth_um=depth,
        )
        common &= mask
        estimates[name] = np.rint(image)

    count = int(common.sum())
    planes = int(common.any(axis=(1, 2)).sum())
    report = {
        "selected": None,
        "depth_um": None,
        "samples": count,
        "planes": planes,
        "stack_samples": stack.size,
        "source_valid": int(valid.sum()),
        "scope": "Relative to the supplied grid, origin and signed normals. Only the listed schedules were compared.",
    }
    if count < 100 or planes < 12:
        return report | {"status": "refused_sparse"}
    ranking = sorted(
        (int(np.abs(estimate[common] - subset[common]).sum(dtype=np.float64)), name)
        for name, estimate in estimates.items()
    )
    error, best = ranking[0]
    gap = ranking[1][0] - error
    report.update(
        ranking=[{"name": name, "mae": total / count} for total, name in ranking],
        gap=gap / count,
    )
    if error * 10 > count:
        return report | {"status": "refused_residual"}
    if gap * 2 < count:
        return report | {"status": "refused_ambiguous"}

    image, mask = reslice(
        ct, origin_zyx, xyz, normals, voxel_um=voxel_um, depth_um=depths[best]
    )
    covered = valid & mask
    other = covered.copy()
    other[positions] = False
    diff = np.abs(np.rint(image) - stack)
    changed = covered & (diff != 0)
    n = int(other.sum())
    residual = int(diff[other].sum(dtype=np.float64))
    total = int(covered.sum())
    full_error = int(diff[covered].sum(dtype=np.float64))
    report.update(
        available=total,
        full_mae=full_error / total,
        uncovered=int((valid & ~mask).sum()),
        different=int(changed.sum()),
        first_difference_krc=list(
            map(int, np.unravel_index(changed.argmax(), changed.shape))
        )
        if changed.any()
        else None,
        outside_stencil=n,
        outside_stencil_mae=residual / n if n else None,
        outside_stencil_different=int(np.count_nonzero(other & changed)),
    )
    if n < 100 or residual * 10 > n or full_error * 10 > total:
        return report | {"status": "refused_replay"}
    return report | {
        "status": "identified_mismatch" if changed.any() else "exact_on_footprint",
        "selected": best,
        "depth_um": depths[best].tolist(),
    }
