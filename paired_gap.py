# SPDX-License-Identifier: MIT
"""Compare axial and profile placement of a PHerc0343P field without image data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import field_return as field
import fieldmap_geometry as geo
import fieldmap_index as idx
import fine_back
import fine_projection as fine
import numpy as np
import shift_measure
import shift_profile
import shift_return
from field_return import require
from local_source import checked
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

EPS = 1.0e-7  # slack in December voxels
D = 8.64
F = 2.215
UV = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
T = ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3))
REFERENCE = Path(__file__).resolve().parent / "results" / "paired" / "gap.json"
COMPARISON = "a085eca0282c37397b444ad8a82ee1284d72a12321df7438629da28ae7f0a134"


def norm(a):
    return np.sqrt(dot(a, a))


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def closest(p, Q, ids):
    """Clamped nearest point on the triangle as barycentric coordinates."""
    a, b, c = (Q[:, k] for k in ids)
    x, y, z = b - a, c - a, p - a
    xx, xy, yy, xz, yz = dot(x, x), dot(x, y), dot(y, y), dot(x, z), dot(y, z)
    det = xx * yy - xy**2
    require(np.all(det > 1e-7), "Degenerate cell")
    u = (yy * xz - xy * yz) / det
    v = (xx * yz - xy * xz) / det
    good = (u >= 0) & (v >= 0) & (u + v <= 1.0)
    bary = np.stack((1 - u - v, u, v), axis=1)
    d2 = np.where(
        good,
        dot(z - u[:, None] * x - v[:, None] * y, z - u[:, None] * x - v[:, None] * y),
        np.inf,
    )
    for i in range(3):
        j = (i + 1) % 3
        w = Q[:, ids[i]]
        edge = Q[:, ids[j]] - w
        t = np.clip(dot(p - w, edge) / dot(edge, edge), 0.0, 1.0)
        r = p - w - t[:, None] * edge
        s = dot(r, r)
        use = s < d2
        d2[use] = s[use]
        bary[use] = 0
        bary[use, i] = 1 - t[use]
        bary[use, j] = t[use]
    require(
        np.isfinite(d2).all() and bary.min() > -1e-12, "Unstable triangle projection"
    )
    bary = bary.clip(0, 1)
    bary /= bary.sum(axis=1)[:, None]
    f = np.einsum("ij,ijk->ik", bary, Q[:, ids] - p[:, None])
    direction = -f
    dist = norm(direction)
    vec = direction / np.maximum(dist, 1e-22)[:, None]
    # Every point in the cell lies in its four-corner convex hull. A unit separating
    # direction's minimum projected residual over these four vertices bounds all.
    sep = np.min(np.einsum("ij,ikj->ik", vec, p[:, None] - Q), axis=1)
    lower = np.min(np.einsum("ij,ikj->ik", vec, p[:, None] - Q[:, ids]), axis=1)
    gap = dist - np.maximum(lower, 0)
    require((gap < EPS).all(), "Triangle distance failed its supporting-plane check")
    return dist, bary @ UV[list(ids)], sep


def bilin(p, Q, uv):
    """Improve a feasible bilinear point. Convergence is unnecessary for an upper bound."""
    a, b, c, d = (Q[:, k] for k in range(4))
    U, V, W = d - a, b - a, c - d - b + a
    x, y = uv[:, 0].copy(), uv[:, 1].copy()
    best = np.full(len(p), np.inf)
    for _ in range(4):
        r = p - a - x[:, None] * U - y[:, None] * V - (x * y)[:, None] * W
        best = np.minimum(best, norm(r))
        A, B = U + y[:, None] * W, V + x[:, None] * W
        aa, bb, ab, ar, br = dot(A, A), dot(B, B), dot(A, B), dot(A, r), dot(B, r)
        det = aa * bb - ab * ab
        require(np.all(det > 1e-7), "Degenerate cell")
        x = np.clip(x + (bb * ar - ab * br) / det, 0.0, 1.0)
        y = np.clip(y + (aa * br - ab * ar) / det, 0.0, 1.0)
    return best


def complete(grid):
    """Collect only the cells with all four corners present, in cyclic order."""
    mask = (grid >= 0).all(-1)
    rc = np.argwhere(mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, 1:] & mask[1:, :-1])
    ij = rc[:, None] + UV.astype(int)[None]
    return rc, grid[ij[..., 0], ij[..., 1]]


def project(src, other, mask):
    """Distance to full clipped mesh. No UV neighborhood assumption."""
    require(
        mask.dtype == bool
        and mask.ndim == 2
        and src.shape == other.shape == (*mask.shape, 3)
        and mask.any()
        and np.isfinite(src).all()
        and np.isfinite(other).all()
        and (src[mask] >= 0).all()
        and (other[mask] >= 0).all(),
        "Invalid control selection",
    )
    p = src[mask].astype(float)
    cap = norm(p - other[mask])
    rc, Q = complete(other.astype(float))
    # Distance to the other same-index control is an upper bound only if
    # that control belongs to at least one complete target quad.
    on_surface = np.zeros(mask.shape, bool)
    for corner in UV.astype(int):
        on_surface[tuple((rc + corner).T)] = True
    require(on_surface[mask].all(), "Corresponding control is off the complete surface")
    center = Q.mean(1)
    radius = np.linalg.norm(Q - center[:, None], axis=2).max()
    hits = cKDTree(center).query_ball_point(p, cap + radius + EPS, workers=1)
    ix = np.repeat(np.arange(len(p)), list(map(len, hits)))
    j = np.concatenate(hits)
    delta = p[ix]
    lo = Q.min(1)[j]
    hi = Q.max(1)[j]
    keep = norm(np.maximum(np.maximum(lo - delta, delta - hi), 0)) <= cap[ix] + EPS
    ix, j = ix[keep], j[keep]
    require(np.unique(ix).size == len(p), "Incomplete spatial search")
    out = np.full((len(p), 3), np.inf)
    low = np.full(len(p), np.inf)
    for t in range(0, len(ix), 8192):
        i = ix[t : t + 8192]
        cell = j[t : t + 8192]
        a = p[i]
        q = Q[cell]
        tri = np.full((len(i), 2), np.inf)
        sep = np.zeros(len(i))
        bil = np.full(len(i), np.inf)
        for k, ids in enumerate(T):
            dist, uv, bound = closest(a, q, ids)
            sep = np.maximum(sep, bound)
            tri[:, k // 2] = np.minimum(tri[:, k // 2], dist)
            # Skip redundant starts only when an existing feasible point is
            # closer than this triangle and within two voxels of the support bound.
            use = np.minimum(dist, sep + 2.0) <= bil
            if use.any():
                bil[use] = np.minimum(bil[use], bilin(a[use], q[use], uv[use]))
        np.minimum.at(low, i, sep)
        np.minimum.at(out[:, 0], i, tri[:, 0])
        np.minimum.at(out[:, 1], i, tri[:, 1])
        np.minimum.at(out[:, 2], i, bil)
    out[:, 2] = np.minimum(out[:, 2], cap)
    require(
        np.isfinite(low).all()
        and np.isfinite(out).all()
        and np.all(out[:, :3] >= low[:, None] - EPS)
        and (out[:, :2] <= cap[:, None] + EPS).all(),
        "Inconsistent point-to-surface bounds",
    )
    return np.stack(
        [
            np.maximum(low - EPS, 0),
            out[:, :3].max(1) + EPS,
            out[:, 0],
            out[:, 1],
            out[:, 2],
        ],
        axis=1,
    )


def motion_limits():
    """Bound the motion of each December placement after one accepted fine return."""
    t = idx.transform()
    inv, b = fine_back.linear_part(t)
    sigma = np.linalg.svd(
        np.asarray(t["transformation_matrix"])[:, :3], compute_uv=False
    )[-1]
    fit = t["deformation"]
    residual = (
        np.linalg.norm(np.asarray(fit["affine"])[1:], 2)
        + np.linalg.norm(fit["weights"], axis=1).sum()
    ) / fit["scale"]
    require(
        fit["kernel"] == "-r"
        and 0 <= residual < sigma
        and np.isclose(
            1 / (sigma - residual), np.linalg.norm(inv, 2) / (1 - b), atol=1e-13, rtol=0
        ),
        "Cannot bound the historical inverse",
    )
    require(
        field.LIMIT == 4.0
        and max(geo.DIMS["historical"] + geo.DIMS["december"]) < 8192,
        "Recheck frame dimensions and movement limits",
    )
    require(
        np.array_equal(
            np.asarray(shift_measure.matrices(geo.SAMPLE)["axial_xyz"])[:3, :3],
            np.eye(3),
        ),
        "Axial placement is not a translation",
    )
    rounding = math.sqrt(3) * 2**-12
    hist = (field.LIMIT + 1.1e-9) / (sigma - residual) + rounding
    slopes = {k: shift_return.slope_bound(geo.SAMPLE, k) for k in geo.METHODS}
    params = shift_profile.PARAMETERS[geo.SAMPLE]
    mat, w = shift_profile.fit(*shift_profile.training(geo.SAMPLE), params)
    upper = (
        np.linalg.norm(mat[:3], 2)
        + np.exp(-0.5)
        * max(math.sqrt(params[2]), 1)
        * np.linalg.norm(w, axis=1).sum()
        / params[0]
    )
    require(
        slopes["axial"] == 0
        and 0 <= slopes["profile"] < 1
        and upper <= 1 + slopes["profile"],
        "Cannot certify December motion",
    )
    bounds = {
        k: math.ceil(((1 + v) * hist + 2 * rounding + 1.0e-6) * D * 100) / 100
        for k, v in slopes.items()
    }
    return {
        "fine_min_singular": float(sigma),
        "residual_lipschitz": float(residual),
        "historical_cap_voxels": float(hist),
        "rounding_voxels": rounding,
        "slope_bound": slopes,
        "bound_um": bounds,
        "one_bound_um": max(bounds.values()),
        "both_bound_um": sum(bounds.values()),
    }


def _pair(a, b, mask):
    """Corresponding XYZ gap and bounds over both directions at each selected control."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = project(a, b, mask) * D
    ba = project(b, a, mask) * D
    same = norm(a[mask] - b[mask]) * D
    low = np.minimum(ab[:, 0], ba[:, 0])
    high = np.maximum(ab[:, 1], ba[:, 1])
    require(
        np.all(low <= high) and np.all(high <= same + EPS * D * 1.1),
        "Invalid distance interval",
    )
    return np.column_stack((same, low, high, ab, ba))


@lru_cache(maxsize=8)
def _segment(segment):
    """One immutable in-memory calculation for every eligible address on this mesh."""
    require(segment in geo.SEGMENTS, "Unknown PHerc0343P segment")
    index = idx.load()
    flags = index["flags_" + segment]
    caution = index["caution_" + segment]
    chunks = index["chunks_" + segment]
    eligible = flags == 0
    mask = maximum_filter(eligible, size=5, mode="constant")
    grids = idx.grids(segment)
    values = np.full((*flags.shape, 13), np.nan)
    values[mask] = _pair(grids["axial"], grids["profile"], mask)
    for a in (values, flags, caution, chunks):
        a.flags.writeable = False
    return flags, caution, chunks, values


def review(segment, center_rc):
    """Get a compact geometry review at a zero-based eligible [row, column]."""
    require(
        isinstance(segment, str) and segment in geo.SEGMENTS,
        "Unknown PHerc0343P segment",
    )
    require(
        isinstance(center_rc, (tuple, list))
        and len(center_rc) == 2
        and all(type(i) is int for i in center_rc),
        "Supply two integer control coordinates",
    )
    flags, caution, chunks, values = _segment(segment)
    r, c = center_rc
    require(
        0 <= r < flags.shape[0] and 0 <= c < flags.shape[1], "Center outside the parent"
    )
    require(
        flags[r, c] == 0, f"Not an eligible center (planner flags {int(flags[r, c])})"
    )
    patch = values[r - 2 : r + 3, c - 2 : c + 3, :3].reshape(25, 3)
    require(np.isfinite(patch).all(), "Missing editable control")
    limits = motion_limits()
    one, both = limits["one_bound_um"], limits["both_bound_um"]
    extreme = patch[:, 1] > both
    severe = (np.argwhere(extreme.reshape(5, 5)) + [r - 2, c - 2]).tolist()
    center = values[r, c]
    return {
        "segment": segment,
        "center_rc": [r, c],
        "caution": int(caution[r, c]),
        "chunks": int(chunks[r, c]),
        "paired_um": float(center[0]),
        "lower_um": float(center[1]),
        "upper_um": float(center[2]),
        "patch_min_lower_um": float(patch[:, 1].min()),
        "patch_max_upper_um": float(patch[:, 2].max()),
        "one_bound_um": one,
        "both_bound_um": both,
        "above_one": int((patch[:, 1] > one).sum()),
        "above_both": len(severe),
        "extreme_rc": severe,
        "points": patch.tolist(),
    }


def _levels(limits):
    # Use only earlier, archived maximum displacements. These do not define the warning.
    events = json.loads(checked(geo.ROOT / "compare.json", COMPARISON))["events"]
    small = [e["max_requested"] for e in events if e["pushes"] == 1]
    require(len(small) == 8 and len(events) == 10, "Unexpected saved edit history")
    return {
        "median_single_push_um": float(np.median(np.asarray(small) * F)),
        "fine_voxel_um": F,
        "largest_archived_edit_um": max(e["max_requested"] for e in events) * F,
        "nominal_fine_cap_um": field.LIMIT * F,
        "one_bound_um": limits["one_bound_um"],
        "both_bound_um": limits["both_bound_um"],
    }


def _field_table(values, eligible):
    """Summarize over all 25 controls. A row can share controls with its neighbors."""
    columns = [values[eligible, :3]]
    for layer in np.moveaxis(values[:, :, :3], -1, 0):
        lo = minimum_filter(np.nan_to_num(layer, nan=np.inf), size=5)[eligible]
        hi = maximum_filter(np.nan_to_num(layer, nan=-np.inf), size=5)[eligible]
        columns.extend([lo, hi])
    result = np.column_stack(columns)
    require(np.isfinite(result).all(), "Missing field distances")
    return result


def _count(table, t):
    paired, lo, hi, min_pair, _, min_lo, max_lo, _, max_hi = table.T
    return {
        "paired_center_above": int((paired > t).sum()),
        "lower_center_above": int((lo > t).sum()),
        "upper_center_below": int((hi < t).sum()),
        "all_25_lower_above": int((min_lo > t).sum()),
        "any_lower_above": int((max_lo > t).sum()),
        "all_25_upper_below": int((max_hi < t).sum()),
        "all_25_paired_above_yet_upper_below": int(
            ((min_pair > t) & (max_hi < t)).sum()
        ),
    }


def summarize():
    """Rebuild all counts and explicit review lists, without reading the reference."""
    limits = motion_limits()
    levels = _levels(limits)
    one = limits["one_bound_um"]
    both = limits["both_bound_um"]
    segments = {}
    blocks = []
    extremes = []
    unique = []
    for seg in geo.SEGMENTS:
        flags, caution, _, v = _segment(seg)
        active = flags == 0
        mask = np.isfinite(v[:, :, 0])
        table = _field_table(v, active)
        blocks.append(table)
        # Use the editable union for the controls. Use the eligible centers
        # when expanding a control to every 5 x 5 field containing it.
        far = v[:, :, 1] > both
        affected = maximum_filter(far, size=5, mode="constant") & active
        require(
            np.array_equal(affected[active], table[:, 6] > both),
            "Inconsistent enumeration",
        )
        unique.extend([seg, r, c] for r, c in np.argwhere(far).tolist())
        extremes.extend([seg, r, c] for r, c in np.argwhere(affected).tolist())
        segments[seg] = {
            "centers": len(table),
            "editable_controls": int(mask.sum()),
            "controls_above_both": int(far.sum()),
            "affected_centers": int(affected.sum()),
            "affected_with_prior_caution": int((caution[affected] != 0).sum()),
            "all_25_above_one": int((table[:, 5] > one).sum()),
            "distances_sha256": hashlib.sha256(
                np.rint(v[mask] * 1000).astype("<i4").tobytes()
            ).hexdigest(),
        }
    all_fields = np.concatenate(blocks)
    return {
        "format": "paired-gap-1",
        "sample": geo.SAMPLE,
        "volume": geo.VOLUME["december"],
        "index_sha256": idx.INDEX_PIN,
        "parents_sha256": geo.LEDGER,
        "edits_sha256": COMPARISON,
        "limit_calculation": limits,
        "levels": levels,
        "tallies": {k: _count(all_fields, t) for k, t in levels.items()},
        "centers": len(all_fields),
        "editable_controls": sum(x["editable_controls"] for x in segments.values()),
        "median_paired_lower_upper_um": np.median(all_fields[:, :3], axis=0).tolist(),
        "segments": segments,
        "extreme_controls": unique,
        "extremes": extremes,
        "credit": "Vesuvius Challenge contributors, CC BY-NC 4.0. Post hoc geometry check by OpenAI Codex agents. Placement disagreement only.",
    }


def _check(a, b, key="gap"):
    require(type(a) is type(b), f"Wrong type at {key}")
    if isinstance(a, dict):
        require(a.keys() == b.keys(), f"Different keys at {key}")
        for k, value in a.items():
            _check(value, b[k], f"{key}/{k}")
    elif isinstance(a, list):
        require(len(a) == len(b), f"Unexpected size at {key}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _check(x, y, f"{key}/{i}")
    elif isinstance(a, float):
        require(abs(a - b) <= 1.0e-10, f"Numeric difference at {key}")
    else:
        require(a == b, f"Different value at {key}")


def verify():
    """Rebuild the summary and compare the per-segment distance digests and all counts."""
    actual = summarize()
    _check(actual, field.read_doc(REFERENCE))
    return {
        "verified": True,
        "centers": actual["centers"],
        "editable_controls": actual["editable_controls"],
        "extreme_controls": len(actual["extreme_controls"]),
        "affected_centers": len(actual["extremes"]),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("segment", nargs="?", help="14-digit segment ID")
    cli.add_argument("row", type=int, nargs="?", help="Zero-based control row")
    cli.add_argument("column", type=int, nargs="?", help="Zero-based control column")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--summary",
        action="store_true",
        help="Recompute statistics and every affected center",
    )
    group.add_argument(
        "--verify",
        action="store_true",
        help="Compare recomputed summary to the bundled receipt",
    )
    cli.add_argument(
        "--output", type=Path, help="Write JSON to a new file instead of stdout"
    )
    args = cli.parse_args()
    if args.summary or args.verify:
        if args.segment is not None:
            cli.error("Use either one field or a whole-index check")
    elif args.column is None:
        cli.error("Supply SEGMENT ROW COLUMN, --summary or --verify")
    try:
        if args.verify:
            result = verify()
        elif args.summary:
            result = summarize()
        else:
            result = review(args.segment, [args.row, args.column])
        response = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
        if args.output:
            with fine.new_path(args.output).open("x", encoding="utf-8") as out:
                print(response, file=out)
        else:
            print(response)
    except (OSError, ValueError, KeyError, IndexError, TypeError, BadZipFile) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
