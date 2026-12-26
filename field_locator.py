# SPDX-License-Identifier: MIT
"""Keep a chosen parent control inside an editable VC3D field. Planning is offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from field_project import build, check, read
from inspect_surface import summed, windows, BUNDLES, REQUIRED, get_grid

RADII = (4, 3, 2)
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/locator"


def extent(info):
    scan = read(BUNDLES.parent / "projects/remote.json")["samples"][info["sample"]]
    check(info["target"] == scan["volume"], "Wrong volume")
    return scan["shape_zyx"][::-1]


def box(small, large):
    """Same balanced, padded half-open XYZ box as field_project.source."""
    low = np.floor(small).astype(np.int64) - 24
    span = np.ceil(large).astype(np.int64) + 25 - low
    size = ((span + 15) // 16) * 16
    return low - (size - span) // 2, size


def fits(origin, size, limits):
    return np.all(
        (origin >= 0) & (origin + size <= limits) & (size > 0) & (size <= 640), axis=-1
    ) & (size.prod(axis=-1) <= 64 * 1024**2)


def bit(k):
    return 1 << (k + 2)


def centers(xyz, flags, codes, limits):
    """One byte per control. Bits 0–3 are original support. 4–6 encode k=2,3,4."""
    check(
        xyz.dtype == np.float32
        and xyz.shape == (*flags.shape, 3)
        and codes.shape == tuple(n - 1 for n in flags.shape)
        and flags.dtype == np.uint8
        and REQUIRED == 15
        and flags.max() <= REQUIRED,
        "Unexpected lattice or mask",
    )
    check(
        len(limits) == 3 and all(0 < n <= 2**24 for n in limits),
        "Expected level-zero axes exactly representable as float32 integers",
    )
    # Nonnegative accepted coordinates minus a smaller integer origin are exact
    # in binary32: the magnitude only decreases and no finer spacing is needed.
    # Check again on the chosen points before building or fetching.
    prefix = summed(codes)
    ok = flags == REQUIRED
    check(
        np.all(np.isfinite(xyz[ok])) and np.all(np.abs(xyz[ok]) <= 2**24),
        "Invalid supported points",
    )
    clean = np.where(ok[..., None], xyz, np.float32(0))
    out = flags.copy()
    for k in RADII:
        # An OPEN cell from inspect_surface.classify includes all four controls.
        pad = k + 1
        rows, cols = np.nonzero(windows(prefix, 2 * pad))
        if not len(rows):
            continue
        rows += pad
        cols += pad
        footprint = (2 * k + 1, 2 * k + 1, 1)
        low, size = box(
            minimum_filter(clean, footprint)[rows, cols],
            maximum_filter(clean, footprint)[rows, cols],
        )
        valid = fits(low, size, limits)
        out[rows[valid], cols[valid]] |= bit(k)
    return out


def choose(lattice, query, *, exact=False):
    if len(query) != 2 or not all(
        type(x) is int and 0 <= x < n for x, n in zip(query, lattice.shape, strict=True)
    ):
        raise ValueError("Expected an in-bounds integer row and column")
    r, c = query
    if int(lattice[r, c]) & REQUIRED != REQUIRED:
        return None
    if exact:
        return [4, r, c] if lattice[r, c] & bit(4) else None
    for k in RADII:
        i, j = max(0, r - k + 1), max(0, c - k + 1)
        a, b = np.nonzero(lattice[i : r + k, j : c + k] & bit(k))
        if len(a):
            a += i
            b += j
            first = np.argmin((a - r) ** 2 + (b - c) ** 2)
            return [k, int(a[first]), int(b[first])]
    return None


def details(query, pick):
    k, i, j = pick
    r, c = query
    common = (min(r + 5, i + k + 1) - max(r - 4, i - k)) * (
        min(c + 5, j + k + 1) - max(c - 4, j - k)
    )
    return {
        "radius": k,
        "center_rc": [i, j],
        "shift_rc": [i - r, j - c],
        "requested_local_rc": [r - i + k, c - j + k],
        "side": 2 * k + 1,
        "retained_of_81": max(0, common)
        if abs(i - r) <= 4 + k and abs(j - c) <= 4 + k
        else 0,
    }


def locate(sample, segment, query, exact=False):
    check(
        isinstance(query, (tuple, list))
        and len(query) == 2
        and all(type(i) is int and i >= 0 for i in query),
        "Expected two nonnegative control indices",
    )
    info, xyz, flags, codes = get_grid(sample, segment, cells=8, at=query)
    limits = extent(info)
    pick = choose(centers(xyz, flags, codes, limits), query, exact=exact)
    receipt = {
        "sample": sample,
        "segment": segment,
        "requested_rc": list(query),
        "flags": int(flags[tuple(query)]),
        "choice": pick,
    }
    if pick is None:
        receipt["reason"] = (
            "Missing or unsupported control"
            if receipt["flags"] != REQUIRED
            else "No eligible exact 9x9"
            if exact
            else "No eligible interior field"
        )
        return receipt
    k, i, j = pick
    points = xyz[i - k : i + k + 1, j - k : j + k + 1]
    low, size = box(points.min((0, 1)), points.max((0, 1)))
    offset = low.astype("f4")
    check(
        fits(low, size, limits) and np.array_equal(points - offset + offset, points),
        "Inexact or invalid CT box",
    )
    return dict(
        receipt,
        **details(query, pick),
        origin_xyz=low.tolist(),
        shape_zyx=size[::-1].tolist(),
        target=info["target"],
        requested_xyz=xyz[tuple(query)].tolist(),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample")
    p.add_argument("segment")
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument("--exact", action="store_true", help="Only allow the centered 9x9")
    p.add_argument("--accept", nargs=3, type=int, metavar=("RADIUS", "ROW", "COLUMN"))
    p.add_argument("--out", type=Path, help="New field directory")
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Download missing public CT ranges"
    )
    a = p.parse_args(argv)
    preparing = bool(a.out or a.cache or a.accept or a.fetch)
    if preparing and not (a.out and a.cache and a.accept):
        p.error("Preparation requires --accept RADIUS ROW COLUMN, --out and --cache")
    try:
        receipt = locate(a.sample, a.segment, [a.row, a.column], a.exact)
        print(json.dumps(receipt, indent=2))
        if not receipt["choice"]:
            raise SystemExit(1)
        if preparing:
            check(
                a.accept == receipt["choice"],
                "Review the printed choice before preparing",
            )
            check(
                a.out.parent.is_dir()
                and not a.out.exists()
                and not a.out.is_symlink()
                and not a.cache.resolve().is_relative_to(a.out.resolve())
                and not a.out.resolve().is_relative_to(a.cache.resolve()),
                "Choose a new output path separate from the cache, with an existing parent",
            )
            spec = build(
                a.sample, a.segment, a.accept[1:], a.accept[0], a.out, a.cache, a.fetch
            )
            check(
                all(
                    receipt[k] == spec[k]
                    for k in ["center_rc", "origin_xyz", "shape_zyx", "target"]
                ),
                "Prepared field disagrees with plan",
            )
            print("Prepared field at", a.out)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
