"""Compare depth-ray orientation and geometry changes on fixed December fields."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ink import digest
from inspect_surface import grids, summed
from pitch_plan import read, require
from ray_check import audit
from ray_guard import HALO as REPAIR
from ray_guard import bounds, certified, guard
from ray_plan import HALO, ROOT, SIDE, allowed, rect, write

PAD = HALO - 4
INNER = np.s_[PAD:-PAD, PAD:-PAD]
METHODS = ("native", "wide", "smooth", "guard")


def depths(voxel):
    """Plane offsets in level-zero voxels for 21 planes at 9.596 micrometers."""
    return ((np.arange(21) - 10) * 9.596 + 1.1995) / voxel


def surface(grid, codes, origin, step, side=SIDE):
    box = rect(origin, np.array(step), side=side)
    require(allowed(summed(codes), box), "Blocked control cell in field or halo")
    coord = [
        (start + np.arange(-HALO, side + HALO) + 0.5) * stride
        for start, stride in zip(origin, step, strict=True)
    ]
    idx = np.array(np.meshgrid(*coord, indexing="ij"))
    x = np.stack(
        [
            map_coordinates(
                a, idx, output=np.float64, order=1, prefilter=False, cval=np.nan
            )
            for a in grid.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    require(np.isfinite(x).all() and (x >= 0).all(), "Missing surface")
    return x


def normalize(n):
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    require(np.isfinite(length).all() and (length > 1e-5).all(), "Degenerate ray")
    return n / length


def tangent(x, radius):
    i = slice(4, len(x) - 4)
    hi = slice(4 + radius, len(x) - 4 + radius)
    lo = slice(4 - radius, len(x) - 4 - radius)
    return normalize(np.cross(x[hi, i] - x[lo, i], x[i, hi] - x[i, lo]))


def crop_flags(flag):
    ring = flag[PAD - 1 : 1 - PAD, PAD - 1 : 1 - PAD]
    valid = ring[1:, 1:] & ring[1:, :-1] & ring[:-1, 1:] & ring[:-1, :-1]
    return flag[INNER], valid


def frames(x, d):
    require(PAD == REPAIR + 1, "Different ray neighborhood")
    p = x[4:-4, 4:-4]
    n = tangent(x, 1)
    proposal, flags, _ = guard(p, n, d, max_move=1.0)
    for key in METHODS:
        if key == "guard":
            v, ok = proposal, flags
        else:
            if key == "native":
                v = n
            elif key == "wide":
                v = tangent(x, 4)
            else:
                v = normalize(
                    gaussian_filter(n, sigma=2, radius=6, axes=(0, 1), mode="nearest")
                )
            ok = certified(*bounds(p, v, d[0], d[-1]))
        quads, valid = crop_flags(ok)
        yield key, (p[INNER], v[INNER], quads, valid)


def metric(p, v, ok, valid, n, d):
    """Always evaluate the full geometry before applying any output mask."""
    check = audit(p, v, d)
    bad = check.minimum <= 0
    require(not (ok & (bad | check.sampled)).any(), "Unsafe retained quad")
    delta = np.linalg.norm(v - n, axis=-1) * np.max(np.abs(d))
    return {
        "sampled": int(check.sampled.sum()),
        "reversed": int(bad.sum()),
        "rejected": int((~ok).sum()),
        "masked": int((~valid).sum()),
        "changed": int((delta > 1e-10).sum()),
        "peak": round(float(delta.max()), 9),
        "square_sum": round(float((delta**2).sum()), 9),
        "minimum": round(float(check.minimum.min()), 9),
        "masks": {
            "quads": digest(ok),
            "valid": digest(valid),
            "nonpositive": digest(bad),
        },
    }


def compare(data, d):
    p, n, base_ok, base_valid = data["native"]
    result = {}
    for k, (q, v, ok, valid) in data.items():
        require(np.array_equal(q, p), "Method changed the surface")
        row = metric(p, v, ok, valid, n, d)
        row["new_masked"] = int((base_valid & ~valid).sum())
        row["restored"] = int((~base_valid & valid).sum())
        row["new_rejected"] = int((base_ok & ~ok).sum())
        result[k] = row
    require(result["guard"]["peak"] <= 1, "Excess displacement")
    return result


def summarize(rows, side, methods=METHODS):
    pixels = len(rows) * side**2
    out = {}
    for k in methods:
        group = [r[k] for r in rows]
        sums = {
            tag: sum(r[tag] for r in group)
            for tag in (
                "sampled",
                "reversed",
                "rejected",
                "masked",
                "changed",
                "new_masked",
                "restored",
                "new_rejected",
            )
        }
        out[k] = {
            **sums,
            "sites_reversed": sum(r["reversed"] > 0 for r in group),
            "sites_rejected": sum(r["rejected"] > 0 for r in group),
            "sites_masked": sum(r["masked"] > 0 for r in group),
            "peak": max((r["peak"] for r in group), default=None),
            "rms": round(
                math.sqrt(math.fsum(r["square_sum"] for r in group) / pixels), 9
            )
            if pixels
            else None,
        }
    return {
        "fields": len(rows),
        "quads": len(rows) * (side - 1) ** 2,
        "pixels": pixels,
        "methods": out,
    }


def name_of(info):
    return info["sample"] + "/" + info["segment"]


def geometry():
    roster = read(ROOT / "plan.json")["grids"]
    sites, samples = {}, {}
    for info, g, _, codes in grids():
        name = name_of(info)
        spec = roster[name]
        d = depths(spec["voxel_um"])
        rows = samples.setdefault(info["sample"], [])
        for i, s in enumerate(spec["sites"], 1):
            key = name + "-" + str(i)
            x = surface(g, codes, s["origin_rc"], spec["step_rc"])
            rec = compare(dict(frames(x, d)), d)
            rows.append(rec)
            sites[key] = rec
        print(name, len(spec["sites"]), flush=True)
    require(
        len(sites) == sum(len(s["sites"]) for s in roster.values()), "Missing fields"
    )
    return {
        "sites": sites,
        "samples": {s: summarize(x, SIDE) for s, x in samples.items()},
        "overall": summarize(list(sites.values()), SIDE),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = geometry()
    if args.out:
        write(args.out, result)
    else:
        require(read(ROOT / "fields.json") == result, "Field result changed")
    print(result["overall"])
