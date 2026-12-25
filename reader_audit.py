"""Audit the four CT stacks and the fixed scanner sections on six reader fields.

Run after reader_sections.py with the same SCROLL_CACHE. This program reads
only existing inputs. It uses the historical grid loader and CT decoder, then
reader_oracle for independent geometry and intensity interpolation. Triangle
intersections, native XY offsets and integer-moment correlations are computed
here without calling the section renderer, viewer, model or label routines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import product
from math import sqrt
from unittest.mock import patch

import numpy as np
import requests

import cross_surface
import earlier_grid
import reader_oracle as ro
import replica_geometry

RESULTS = ro.RESULTS
READER = RESULTS / "reader"
DECEMBER = ("unchanged", "axial", "smooth")
METHODS = ("previous",) + DECEMBER
SECTIONS_SHA = "f038b54c16d491b8bff987487b06ed5a5c482b47e7f9d0a4577c6aad4c14e228"
FREEZE_SHA = "71fa49f228e3d47b4a7e433d50fe78117baaf930385556b7a9ef8a2b8034712d"
INDEX_SHA = "cd32f9d03e242313908eb79d8a6cb910b1e043629f1e24fc7338a5522d654e53"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def deny(*args, **kwargs):
    raise RuntimeError("This audit requires previously cached input data")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axial(g, r):
    """Derive the least-squares axial baseline, then use its published rounding."""
    params = ro.read(RESULTS / "baselines.json")[r["sample"]]["axial_model"]
    used = [v for v in r["points"] if v["used_for_fit"]]
    a, b = [np.asarray([v[k] for v in used]) for k in ("old_xyz", "new_xyz")]
    x = a[:, 2] - a[:, 2].mean()
    slope = x @ (b[:, 2] - b[:, 2].mean()) / (x @ x)
    shift = b[:, 2].mean() - slope * a[:, 2].mean()
    np.testing.assert_allclose(
        [slope, shift], [params["z_scale"], params["z_shift"]], atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        b[:, :2].mean(0) - a[:, :2].mean(0), params["xy_shift"], atol=1e-9, rtol=0
    )
    # Use the published last digits for the float32 point transformation.
    moved = (
        g.astype(float) * [1, 1, params["z_scale"]]
        + [*params["xy_shift"], params["z_shift"]]
    ).astype("f4")
    keep = np.all(
        (g >= 0) & (moved >= 0) & (moved < r["target_shape_zyx"][::-1]), axis=2
    )
    moved[~keep] = -1
    return moved


def canonical_centers(g, row, ok):
    """Independent scalar-operation order at tile-relative control fractions."""

    def weights(origin, n):
        ix = np.arange(origin, origin + n)
        base = ((ix // 64 * 64 - 1) // 5) * 5
        local = ((ix - base) + 0.5) / 5
        t = 1 - (local % 1)
        return ix // 5, t, 1 - t

    r, a, b = weights(row["origin"][0], row["shape"][0])
    s, u, v = weights(row["origin"][1], row["shape"][1])
    a, b = a[:, None, None], b[:, None, None]
    u, v = u[None, :, None], v[None, :, None]
    q = (
        g[r[:, None], s] * a * u
        + g[r[:, None], s + 1] * a * v
        + g[r[:, None] + 1, s] * b * u
        + g[r[:, None] + 1, s + 1] * b * v
    )
    q[~ok] = 0
    return q.astype("f4")


def cuts(c, valid, center):
    """Intersect each active triangle from its lone side vertex to the two others."""
    z = center[2]
    grid = np.stack([c[:-1, :-1, 2], c[:-1, 1:, 2], c[1:, 1:, 2], c[1:, :-1, 2]], -1)
    complete = valid[:-1, :-1] & valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:]
    i, j = np.where(complete & (grid.min(-1) < z) & (grid.max(-1) >= z))
    face = np.stack([c[i, j], c[i, j + 1], c[i + 1, j + 1], c[i + 1, j]], 1)
    tri = face[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3).astype(float)
    sign = tri[..., 2] < z
    mixed = (sign.sum(1) == 1) | (sign.sum(1) == 2)
    tri, sign = tri[mixed], sign[mixed]
    first = np.argmax(sign == (sign.sum(1) == 1)[:, None], axis=1)
    ix = np.arange(len(tri))
    p = tri[ix, first]
    ends = []
    for k in [1, 2]:
        q = tri[ix, (first + k) % 3]
        # Use a symmetric linear combination of absolute scan coordinates.
        t = ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]
        ends.append((1 - t) * p[:, :2] + t * q[:, :2] - center[:2] + 80)
    lines = np.stack(ends, 1)
    retain = ((lines.min(1) <= 160) & (lines.max(1) >= 0)).all(1)
    retain &= (lines[:, 0] != lines[:, 1]).any(1)
    return lines[retain]


def check_trace(actual, reference):
    """Pair segments in traversal order, allowing endpoint reversal."""
    n = len(actual)
    require(
        actual.shape == reference.shape == (n, 2, 2), "Different trace segment counts"
    )
    if n == 0:
        return np.empty(0), 0, 0, np.inf
    err = np.minimum(
        np.abs(actual - reference).max((1, 2)),
        np.abs(actual[:, ::-1] - reference).max((1, 2)),
    )
    require(err.max() < 1.0e-5, "Trace endpoint differs by at least 1e-5 voxel")
    a = actual[:, 0].astype(float)
    d = actual[:, 1].astype(float) - a
    num = ((80 - a) * d).sum(1)
    den = (d * d).sum(1)
    require((den > 0).all(), "Degenerate trace segment")
    t = np.clip(num / den, 0, 1)
    dist = np.linalg.norm(a + d * t[:, None] - 80, axis=1).min()
    # A segment can extend past the panel boundary. Ensure that its drawn
    # portion really intersects the display bounds, including border pixels.
    lo = np.zeros(len(a))
    hi = np.ones(len(a))
    for k in [0, 1]:
        f = d[:, k] != 0
        first = (-0.5 - a[f, k]) / d[f, k]
        stop = (160.5 - a[f, k]) / d[f, k]
        lo[f] = np.maximum(lo[f], np.minimum(first, stop))
        hi[f] = np.minimum(hi[f], np.maximum(first, stop))
        hi[(~f) & ((a[:, k] < -0.5) | (a[:, k] > 160.5))] = -1
    return (
        err,
        int(np.count_nonzero((actual < 0) | (actual > 160))),
        int(np.count_nonzero(lo > hi)),
        float(dist),
    )


def raw_xy(v, xyz, chunks):
    """Assemble a native slice directly from integer coordinates in 64³ chunks."""
    require(
        np.all(xyz >= [80, 80, 0]) and np.all(xyz + [80, 80, 0] < v.shape[::-1]),
        "Native slice outside scan",
    )
    x, y, z = map(int, xyz)
    gx = np.arange(x - 80, x + 81)
    gy = np.arange(y - 80, y + 81)
    plane = np.empty((161, 161), "u1")
    valid = np.zeros(plane.shape, bool)
    for sy, sx in product(np.unique(gy // 64), np.unique(gx // 64)):
        i = np.flatnonzero(gy // 64 == sy)
        j = np.flatnonzero(gx // 64 == sx)
        key = (z // 64, int(sy), int(sx))
        chunks.add((v.path, key))
        plane[np.ix_(i, j)] = v.chunk(key)[z % 64][np.ix_(gy[i] % 64, gx[j] % 64)]
        valid[np.ix_(i, j)] = True
    require(valid.all(), "Incomplete native XY coverage")
    return plane


def check_halo(g, row, xyz, n, ok):
    r, c = row["origin"]
    h, w = row["shape"]
    halo = 0
    # Full-frame calculation vs independent narrow strips across every tile
    # seam and both sides of the final crop, with outside context retained.
    for axis, boundary in [(0, h), (1, w)]:
        for i in range(0, boundary + 1, 64):
            a, b = max(0, i - 1), min(boundary, i + 1)
            if axis == 0:
                o = (r + a, c)
                shape = (b - a, w)
                sl = np.s_[a:b, :]
            else:
                o = (r, c + a)
                shape = (h, b - a)
                sl = np.s_[:, a:b]
            x2, n2, k2 = ro.frames(g, o, shape)
            np.testing.assert_array_equal(xyz[sl], x2)
            np.testing.assert_array_equal(n[sl], n2)
            np.testing.assert_array_equal(ok[sl], k2)
            halo += k2.size
    return halo


def render(row, method, rec, g, v):
    p, n, ok = ro.frames(g, row["origin"], row["shape"])
    halo = check_halo(g, row, p, n, ok)
    c = canonical_centers(g, row, ok)
    require(
        ro.sha(c) == rec["centers"]
        and ro.sha(ok) == rec["mask"]
        and ok.sum() == rec["supported"],
        "Centers or support differ for " + method,
    )
    err = np.abs(c[ok] - p[ok])
    ulp = err / np.spacing(p[ok].astype("f4"))
    require(ulp.max() <= 0.5, "Inconsistent rounded XYZ")
    rounded = p[ok].astype("f4")
    other = rounded != c[ok]
    # The two operation orders may choose opposite neighbors at exact midpoints.
    a0, a1 = rounded[other], c[ok][other]
    require(
        np.array_equal(np.nextafter(a0, a1), a1)
        and np.array_equal((a0.astype(float) + a1) / 2, p[ok][other]),
        "Non-tie XYZ discrepancy",
    )
    ties = np.count_nonzero(other)
    a = np.zeros((21, *ok.shape), "u1")
    seen = set()
    allowed = set(map(tuple, rec["chunks_zyx"]))
    for sl in ro.spans(row["origin"], row["shape"], row["origin"] + row["shape"]):
        take = ok[sl]
        if not take.any():
            continue
        rays = p[sl][take][None] + n[sl][take][None] * ro.DEPTH[:, None, None]
        data, corner = ro.block(v, rays[[0, -1]], allowed, seen)
        a[(slice(None), *sl)][:, take] = ro.quantize(ro.trilinear(data, rays - corner))
    require(
        seen == allowed and ro.sha(a) == rec["stack"],
        f"Raw CT footprint or quantized stack changed for {row['id']} {method}",
    )
    return (
        a,
        ok,
        c,
        {
            "stack_sha256": ro.sha(a),
            "chunks": len(seen),
            "halo_positions_including_repeats": halo,
            "max_ulp": float(ulp.max()),
            "xyz_midpoint_ties": int(ties),
        },
    )


def pearson(x, y, keep):
    """Use exact integer sums before the square root and final division."""
    a = x[..., keep].astype(np.int64).ravel()
    b = y[..., keep].astype(np.int64).ravel()
    n = len(a)
    sx, sy = int(a.sum()), int(b.sum())
    sxx, syy, sxy = int(a @ a), int(b @ b), int(a @ b)
    # Python integers here avoid overflow in the product of centred moments.
    return (n * sxy - sx * sy) / sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))


def scores(images, common, ref):
    errors = []
    out = {}
    require(
        ref["common"] == int(common.sum()) and ref["total"] == common.size,
        "Wrong comparison area",
    )
    for m in DECEMBER:
        a = pearson(images["previous"], images[m], common)
        b = pearson(images["previous"][10], images[m][10], common)
        out[m] = [a, b]
        errors.extend([abs(a - ref[m]["stack"]), abs(b - ref[m]["plane_10"])])
    tiles = {tuple(t["local_rc"]): t for t in ref["tiles"]}
    require(len(tiles) == len(ref["tiles"]), "Duplicate tile")
    wins = Counter()
    seen = 0
    excluded = []
    for i, j in product(range(0, len(common), 64), range(0, common.shape[1], 64)):
        sl = np.s_[i : i + 64, j : j + 64]
        mask = common[sl]
        if mask.sum() < 2048:
            excluded.append([i, j, int(mask.sum())])
            continue
        rec = tiles.pop((i, j))
        require(int(mask.sum()) == rec["common"], "Wrong tile coverage")
        vals = {
            m: pearson(
                images["previous"][(slice(None), *sl)],
                images[m][(slice(None), *sl)],
                mask,
            )
            for m in DECEMBER
        }
        errors.extend(abs(vals[m] - rec[m]) for m in DECEMBER)
        wins.update({m: int(vals["smooth"] > vals[m]) for m in DECEMBER[:2]})
        seen += 1
    require(
        not tiles and max(errors) <= 5.01e-10,
        "Tile roster or rounded correlation differs",
    )
    return {
        "correlations_stack_then_plane10": out,
        "checked_correlations": len(errors),
        "max_abs_difference_from_9dp": max(errors),
        "tiles": seen,
        "excluded_tiles_local_rc_valid": excluded,
        "tiles_smooth_exceeds": dict(wins),
    }


def xy(row, ref, arrays, centers, masks, volume, chunks):
    h, w = row["shape"]
    seen = 0
    missing = []
    index = Counter()
    empty = []
    maxerr = 0
    clipped = outside = 0
    dists = []
    for rec, (i, j) in zip(
        ref["anchors"],
        product([h // 4, h // 2, h * 3 // 4], [w // 4, w // 2, w * 3 // 4]),
        strict=True,
    ):
        require(rec["local_rc"] == [i, j], "Wrong section location")
        if not masks["smooth"][i, j]:
            require(
                rec == {"index": None, "local_rc": [i, j]},
                "Unexpected section at a missing vertex",
            )
            missing.append([i, j])
            continue
        require(rec["index"] == seen, "Wrong section index")
        center = centers["smooth"][i, j]
        require(np.array_equal(rec["surface_xyz"], center), "Wrong surface anchor")
        xyz = np.rint(center).astype(int)
        require(xyz.tolist() == rec["center_xyz"], "Wrong voxel anchor")
        obs = raw_xy(volume, xyz, chunks)
        require(np.array_equal(arrays["xy"][seen], obs), "Native XY pixels changed")
        seen += 1
        for m in DECEMBER:
            a, b = rec["segments"][m]
            require(a == index[m] and b >= 0, "Inconsistent trace offsets")
            index[m] += b
            if not b:
                empty.append([i, j, m])
            actual = arrays["trace_" + m][a : a + b].reshape(-1, 2, 2)
            check = cuts(centers[m], masks[m], xyz)
            e, cl, off, dist = check_trace(actual, check)
            maxerr = max(maxerr, float(e.max(initial=0)))
            clipped += cl
            outside += off
            if m == "smooth":
                dists.append(dist)
    require(arrays["xy"].shape == (seen, 161, 161), "Wrong section dimensions")
    require(
        all(arrays["trace_" + m].shape == (index[m], 4) for m in DECEMBER),
        "Unaccounted trace segments",
    )
    require(
        outside == 0 and np.isfinite(dists).all(),
        "Off-panel trace or missing smooth intersection",
    )
    return {
        "xy_planes": seen,
        "raw_xy_sha256": ro.sha(arrays["xy"]),
        "missing_anchors_local_rc": missing,
        "trace_segments": dict(index),
        "empty_trace_local_rc": empty,
        "max_endpoint_abs_error_voxel": maxerr,
        "endpoint_components_beyond_centers_0_160": clipped,
        "segments_wholly_outside_pixel_extent": outside,
        "nearest_smooth_to_center_voxels": dists,
    }


def audit_field(row, ref, grids, previous, december, chunks):
    key = row["id"]
    require(
        ref["id"] == key and ref["case"] == row["case"] and ref["radius"] == 80,
        "Wrong section identity",
    )
    path = READER / (key + ".npz")
    require(sha(path) == row["sha256"], "Reader archive changed for " + key)
    with np.load(path, allow_pickle=False) as f:
        main = {k: f[k] for k in ("support", "xyz", "stack")}
    with np.load(READER / (key + "-sections.npz"), allow_pickle=False) as f:
        arrays = dict(f)
    require(
        {k: ro.sha(a) for k, a in arrays.items()} == ref["arrays"],
        "Changed section arrays for " + key,
    )
    stacks, masks, centers, receipts = {}, {}, {}, {}
    for method in METHODS:
        stacks[method], masks[method], centers[method], receipts[method] = render(
            row,
            method,
            ref["inputs"][method],
            grids[method],
            previous if method == "previous" else december,
        )
        if method != "smooth":
            require(
                np.array_equal(arrays[method], stacks[method][10]),
                "Wrong section surface image",
            )
    q = masks["smooth"]
    require(
        np.array_equal(main["support"], q)
        and np.array_equal(main["stack"], stacks["smooth"]),
        "Reader mask or CT disagrees",
    )
    require(
        np.array_equal(main["xyz"][:, q].T, centers["smooth"][q])
        and np.isnan(main["xyz"][:, ~q]).all(),
        "Reader XYZ disagrees",
    )
    common = np.logical_and.reduce(list(masks.values()))
    require(
        np.array_equal(common, arrays["common"]) and np.array_equal(common, q),
        "Wrong joint support",
    )
    return {
        "common": int(common.sum()),
        "outside_common": int(common.size - common.sum()),
        "support_equal_across_four": all(
            np.array_equal(q, mask) for mask in masks.values()
        ),
        "stacks": receipts,
        **scores(stacks, common, ref["metrics"]),
        **xy(row, ref, arrays, centers, masks, december, chunks),
    }


def totals_for(out):
    totals = {
        k: sum(r[k] for r in out.values())
        for k in (
            "common",
            "outside_common",
            "tiles",
            "checked_correlations",
            "xy_planes",
            "segments_wholly_outside_pixel_extent",
        )
    }
    totals["xy_voxels"] = totals["xy_planes"] * 161 * 161
    totals["stack_bytes_on_support"] = totals["common"] * 4 * 21
    totals["missing_anchors"] = sum(
        len(r["missing_anchors_local_rc"]) for r in out.values()
    )
    totals["empty_trace_sets"] = sum(
        len(r["empty_trace_local_rc"]) for r in out.values()
    )
    totals["segments_by_method"] = {
        m: sum(r["trace_segments"][m] for r in out.values()) for m in DECEMBER
    }
    totals["total_segments"] = sum(totals["segments_by_method"].values())
    totals["max_endpoint_error_voxel"] = max(
        r["max_endpoint_abs_error_voxel"] for r in out.values()
    )
    totals["max_correlation_error_9dp"] = max(
        r["max_abs_difference_from_9dp"] for r in out.values()
    )
    totals["tiles_smooth_exceeds"] = {
        m: sum(r["tiles_smooth_exceeds"][m] for r in out.values()) for m in DECEMBER[:2]
    }
    totals["smooth_distance_from_center_min_med_max_voxels"] = np.percentile(
        [d for r in out.values() for d in r["nearest_smooth_to_center_voxels"]],
        [0, 50, 100],
    ).tolist()
    return totals


def audit():
    for name, pin in [
        ("freeze.json", FREEZE_SHA),
        ("sections.json", SECTIONS_SHA),
        ("index.json", INDEX_SHA),
    ]:
        require(sha(READER / name) == pin, "Changed reader evidence: " + name)
    frozen = ro.read(READER / "freeze.json")
    for file, pin in frozen.items():
        require(sha(RESULTS.parent / file) == pin, "Changed frozen input: " + file)
    reports = ro.read(READER / "sections.json")
    rows = ro.read(READER / "index.json")
    roster = {
        r["id"]: (r["case"], r["origin_rc"], r["shape_rc"])
        for r in ro.read(RESULTS / "continuous/index.json")
    }
    roster["46527-edge"] = ("46527", [1920, 640], [128, 128])
    require(
        len(rows) == len(roster) == 6
        and {r["id"] for r in rows} == set(roster) == set(reports),
        "Wrong six-field roster",
    )
    out = {}
    chunks = set()
    # The historical grid loaders import fetch directly. The guard also blocks
    # accidental HTTP requests by any of their dependencies.
    with (
        patch.object(requests.Session, "request", deny),
        patch.object(ro.ct, "fetch", ro.cached),
        patch.object(cross_surface, "fetch", ro.cached),
        patch.object(replica_geometry, "fetch", ro.cached),
    ):
        for case in ("w016", "46527"):
            sample = ro.SCANS[case][1]
            reg = ro.read(RESULTS / (sample + ".json"))
            g = earlier_grid.grid(case)
            grids = {
                "previous": g,
                "unchanged": g,
                "axial": axial(g, reg),
                "smooth": ro.grid(case),
            }
            old = ro.ct.Volume(sample, reg["old_id"])
            new = ro.ct.Volume(sample, reg["new_id"])
            for row in rows:
                if row["case"] != case:
                    continue
                key = row["id"]
                print(key, file=sys.stderr, flush=True)
                require(
                    roster[key] == (case, row["origin"], row["shape"])
                    and (row["sample"], row["volume"]) == (sample, reg["new_id"]),
                    "Wrong field or volume",
                )
                out[key] = audit_field(row, reports[key], grids, old, new, chunks)
            del g, grids
    require(len(out) == 6, "Missing field")
    return {
        "totals": totals_for(out),
        "sections_sha256": SECTIONS_SHA,
        "freeze_sha256": FREEZE_SHA,
        "frozen_pins_checked": len(frozen),
        "all_stack_digests_equal": True,
        "all_rounded_center_digests_equal": True,
        "all_direct_xy_voxels_equal": True,
        "all_masks_equal_to_recorded": True,
        "raw_xy_distinct_chunks": len(chunks),
        "fields": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also compare with the distributed audit.json",
    )
    args = p.parse_args()
    report = audit()
    if args.verify:
        require(
            report == ro.read(READER / "audit.json"),
            "The audit differs from the saved result",
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
