"""Independently reconstruct the frozen PHerc0814 pitch comparison, offline.

Use SCROLL_CACHE from the study replay and the original TIFXYZ mesh cache.
The low-level CT decoder, published atlas, and reader_oracle's direct trilinear
interpolator are reused. No study renderer, detector, labels or downloads run.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import product
from math import ceil, floor, sqrt
from pathlib import Path
from statistics import median
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import ct
from inspect_surface import OPEN, classify
from mesh import CACHE, HERE, RESULTS
from pitch_pairs import checked_source, digest, require
from reader_oracle import DEPTH, cached, quantize, read, sha, trilinear
from selected_support import load_mask, zip_grid

ROOT = RESULTS / "pitch"
FREEZE = "e85ca45187f17b529463e28060cf7c90c3b9f3fab191117b7fc561cad0988246"
EARLIER_HISTORY = "40360f747e655411a3c683df560d6469283763b5d72e0e9992b4524f2b7a09c9"
SAMPLE = "PHerc0814"
CONTROL = "20260226000000"
METHODS = ("aligned", "native", "measured", "cubic", "unchanged", "previous")


def pool(raw):
    """Integer four-plane means with ties to even, at zero-based offsets 13:97."""
    layers = np.frombuffer(raw, "u1").reshape(109, 128, 128)
    sums = sum(layers[k : k + 84 : 4].astype("u2") for k in range(13, 17))
    return ((sums + 1 + ((sums // 4) & 1)) // 4).astype("u1")


def coordinates(recipe, origin):
    """Recreate the aligned pixel centers and the two enclosing fullRaster lattices."""
    step = 2 ** recipe["level"] / 20
    require(recipe["aligned_step"] == step, "Unexpected pyramid step")
    direct = [(np.arange(start, start + 128) + 0.5) * step for start in origin]
    axes = {"aligned": direct}
    for key in ("native", "measured"):
        axes[key] = [
            np.arange(floor(v[0] / s) - 1, ceil(v[-1] / s) + 2) * s
            for v, s in zip(direct, recipe[key + "_step_rc"], strict=True)
        ]
    return axes


def frame(grid, axes):
    r, c = axes
    require(
        all(
            len(v) >= 2 and (np.diff(v) > 0).all() and v[0] >= 0 and v[-1] < n - 1
            for v, n in zip(axes, grid.shape[:2], strict=True)
        ),
        "Unsupported UV request",
    )
    i, j = r.astype(int)[:, None], c.astype(int)[None, :]
    s, t = (r % 1)[:, None, None], (c % 1)[None, :, None]
    a, b, c0, d = [
        grid[i + di, j + dj].astype(float) for di, dj in product((0, 1), repeat=2)
    ]
    require(
        all(np.isfinite(q).all() and (q >= 0).all() for q in (a, b, c0, d)),
        "Hole in UV support",
    )
    p = (1 - s) * ((1 - t) * a + t * b) + s * ((1 - t) * c0 + t * d)

    def derivative(v):
        # Centered differences inside, one-sided at the two endpoints.
        return np.concatenate([v[1:2] - v[:1], (v[2:] - v[:-2]) / 2, v[-1:] - v[-2:-1]])

    n = np.cross(derivative(p), derivative(p.swapaxes(0, 1)).swapaxes(0, 1))
    length = np.linalg.norm(n, axis=-1)
    require((length > 1e-5).all(), "Degenerate normals")
    n /= length[..., None]
    require(
        ((n[:-1] * n[1:]).sum(-1) > 0).all()
        and ((n[:, :-1] * n[:, 1:]).sum(-1) > 0).all(),
        "Normal reversal",
    )
    return p, n


def blocks(lo, hi):
    """All chunk positions between paired inclusive XYZ endpoints, in ZYX order."""
    a, b = (np.floor(v.reshape(-1, 3).T[::-1] / 64).astype(int) for v in (lo, hi))
    require((a >= 0).all() and (b >= a).all() and (b - a <= 1).all(), "Invalid stencil")
    base = a.min(1)
    flag = np.zeros(b.max(1) - base + 1, bool)
    for coords in product(*zip(a - base[:, None], b - base[:, None], strict=True)):
        flag[coords] = True
    return set(map(tuple, np.argwhere(flag) + base))


def sample(volume, points, allowed, seen):
    """Read only the exact eight-neighbor stencils, using a local XYZ bounding box."""
    lower = np.floor(points)
    require((lower >= 0).all() and (lower + 1 < volume.shape[::-1]).all(), "Outside CT")
    keys = blocks(lower, lower + 1)
    require(keys <= allowed.keys(), "Unrecorded CT chunk")
    base = np.min(list(keys), axis=0)
    shape = (np.max(list(keys), axis=0) - base + 1) * 64
    data = np.zeros(shape, "u1")
    for k in sorted(keys):
        chunk = volume.chunk(k)
        if k not in seen:
            require(sha(chunk) == allowed[k], "Changed raw CT chunk")
            seen.add(k)
        start = (np.array(k) - base) * 64
        data[tuple(slice(i, i + 64) for i in start)] = chunk
    return quantize(trilinear(data, points - base[::-1] * 64))


def weights(source, target, cubic):
    """Separable linear or mirror-boundary cubic B-spline interpolation matrix."""
    n = len(source)
    x = (target - source[0]) / (source[1] - source[0])
    require(
        (x >= 1 - 1e-10).all() and (x <= n - 2 + 1e-10).all(),
        "Missing interpolation halo",
    )
    d = np.abs(x[:, None] - np.arange(n))
    if not cubic:
        return np.maximum(0, 1 - d)
    # At integer knots the unnormalized cubic basis has weights [1, 4, 1].
    # Solve for the spline coefficients with reflected boundary neighbors.
    a = np.eye(n) * 4
    idx = np.arange(n - 1)
    a[idx + 1, idx] = a[idx, idx + 1] = 1
    a[0, 1] = a[-1, -2] = 2
    b = np.where(d < 1, 4 - 6 * d**2 + 3 * d**3, np.maximum(0, 2 - d) ** 3)
    return np.linalg.solve(a.T, b.T).T


def restore(stack, source, target, cubic=False):
    left, right = (weights(a, b, cubic) for a, b in zip(source, target, strict=True))
    result = left @ stack @ right.T
    # Positive half-integers round upward in the study's unsigned raster path.
    return np.floor(result.clip(0, 255) + 0.5).astype("u1")


def pearson(x, y):
    """Exact integer moments followed by one floating-point normalization."""
    a, b = (v.astype(np.int64).ravel() for v in (x, y))
    n = len(a)
    sx, sy = int(a.sum()), int(b.sum())
    denom = (n * int(a @ a) - sx * sx) * (n * int(b @ b) - sy * sy)
    if not denom:
        return None
    return round((n * int(a @ b) - sx * sy) / sqrt(denom), 9)


def metrics(stacks):
    ref = stacks["reference"]
    grad = np.diff(ref.astype("i2"), axis=-1)
    out = {}
    for k in METHODS:
        a = stacks[k]
        out[k] = {
            "reference": pearson(ref, a),
            "previous": pearson(stacks["previous"], a),
            "plane_10": pearson(ref[10], a[10]),
            "depth_reversed": pearson(ref, a[::-1]),
            "high_pass": pearson(grad, np.diff(a.astype("i2"), axis=-1)),
        }
    return out


def aggregation(sites):
    def one(rows, k):
        pairs = [
            (r[k], r["native"])
            for r in rows
            if r[k] is not None and r["native"] is not None
        ]
        if not pairs:
            return {"count": 0}
        delta = [x - y for x, y in pairs]
        return {
            "count": len(pairs),
            "higher": sum(d > 0 for d in delta),
            "tied": delta.count(0),
            "median": round(median(x for x, _ in pairs), 9),
            "median_change": round(median(delta), 9),
        }

    groups = {"six": [], "clean": [], "control": []}
    for name, row in sites.items():
        group = "control" if name.startswith(CONTROL + "-") else "six"
        groups[group].append(row["correlations"])
        if group == "six" and row["prior"] == 0:
            groups["clean"].append(row["correlations"])
    return {g: {k: one(rows, k) for k in METHODS} for g, rows in groups.items()}


def check_recipe(g, scale, recipe):
    valid = (g >= 0).all(-1) & np.isfinite(g).all(-1)
    spacing = []
    for axis in range(2):
        a, b = np.moveaxis(g, axis, 0), np.moveaxis(valid, axis, 0)
        diff = np.diff(a.astype(float), axis=0)[b[:-1] & b[1:]]
        spacing.append(float(np.median(np.sqrt((diff**2).sum(1)))) * 9.362)
    target = 9.596 / np.array(spacing)
    best = min(range(3), key=lambda k: max(abs(np.log((2**k / 20) / target))))
    require(
        best == recipe["level"]
        and scale[::-1] == recipe["native_step_rc"]
        and np.allclose(spacing, recipe["median_edges_rc_um"], atol=1e-10, rtol=0)
        and np.allclose(target, recipe["measured_step_rc"], atol=1e-12, rtol=0),
        "Scale or pyramid level changed",
    )


def check_site(
    study, name, entry, site, rec, source, geometry, volumes, flags, layers, occupied
):
    old, new, codes = geometry
    recipe = entry["recipe"]
    rc = site["origin_rc"]
    require(
        rec["origin_rc"] == rc
        and rec["segment"] == name.split("-")[0]
        and all(i % 128 == 0 for i in rc),
        "Wrong segment or origin",
    )
    axes = coordinates(recipe, rc)
    low = np.floor([[v[0] for v in pair] for pair in axes.values()]).min(0).astype(int)
    high = (
        np.floor([[v[-1] for v in pair] for pair in axes.values()]).max(0).astype(int)
        + 1
    )
    require(
        np.array_equal([low, high], site["cells_rc"])
        and (low >= 0).all()
        and (high <= codes.shape).all()
        and np.all(codes[low[0] : high[0], low[1] : high[1]] == OPEN),
        "Unsupported atlas halo",
    )
    # A bilinear point lies in the convex hull of its four controls.
    # Bound its possible XYZ offset by the largest signed depth on either side.
    sl = np.s_[low[0] : high[0] + 1, low[1] : high[1] + 1]
    corners = np.vstack([g[sl].reshape(-1, 3) for g in (old, new)]).astype(float)
    pad = np.max(np.abs(DEPTH)) + 1e-5
    limits = np.array(
        [np.floor(corners.min(0) - pad), np.floor(corners.max(0) + pad) + 1]
    )
    require(
        np.array_equal(limits[:, ::-1] // 64, site["box_zyx"]), "Wrong reserved bounds"
    )
    level = recipe["level"]
    layer = source["fine_layers"] + f"{level}/0/{rc[0] // 128}/{rc[1] // 128}"
    require(
        layer == site["layer"] and layer not in layers,
        "Reference location already used or changed",
    )
    layers.add(layer)
    raw = cached(layer)
    require(
        sha256(raw).hexdigest() == rec["reference_object"], "Changed fine layer chunk"
    )
    with np.load(study / (name + ".npz"), allow_pickle=False) as z:
        data = dict(z)
    require(
        set(data) == {"reference", "previous", "unchanged", *axes}
        and all(a.dtype == np.uint8 for a in data.values())
        and {k: sha(a) for k, a in data.items()} == rec["arrays"],
        "Changed study stack",
    )
    require(
        np.array_equal(pool(raw), data["reference"]), "Fine four-plane means differ"
    )
    box = set(
        product(*(range(i, j + 1) for i, j in zip(*site["box_zyx"], strict=True)))
    )
    require(
        not box & occupied
        and len(box) == site["positions"]
        and sum(int(flags[k] > 0) for k in box) == site["prior_in_box"],
        "Box history or overlap",
    )
    occupied.update(box)
    active = set()
    seen = [set(), set()]
    allowed = [
        {tuple(map(int, k.split(","))): v for k, v in rec[stage].items()}
        for stage in ("original", "december")
    ]
    require(all(keys.keys() <= box for keys in allowed), "Recorded CT read outside box")
    for k in ("previous", "unchanged", *axes):
        grid = old if k in ("previous", "unchanged") else new
        p, n = frame(grid, axes.get(k, axes["aligned"]))
        rays = p[None] + DEPTH[:, None, None, None] * n[None]
        lo, hi = np.minimum(rays[0], rays[-1]), np.maximum(rays[0], rays[-1])
        active.update(blocks(lo - 1e-6, hi + 1.000001))
        scan = int(k != "previous")
        actual = sample(volumes[scan], rays, allowed[scan], seen[scan])
        require(
            np.array_equal(actual, data[k]), f"Trilinear samples differ in {name} / {k}"
        )
    used = seen[0] | seen[1]
    prior = sum(int(flags[k] > 0) for k in used)
    bound = sum(int(flags[k] > 0) for k in active)
    require(
        all(s == a.keys() for s, a in zip(seen, allowed, strict=True))
        and used <= active <= box
        and [bound, len(active)] == site["ray_counts"]
        and rec["prior_bound"] == bound
        and rec["prior"] == prior
        and rec["chunks"] == len(used),
        "Chunk inventory or exposure differs",
    )
    aligned = dict(data)
    for method, x in (
        ("native", "native"),
        ("cubic", "native"),
        ("measured", "measured"),
    ):
        aligned[method] = restore(data[x], axes[x], axes["aligned"], method == "cubic")
    scores = metrics(aligned)
    require(scores == rec["metrics"], f"Correlation mismatch at {name}")
    return {
        "ct_bytes": sum(a.size for k, a in data.items() if k != "reference"),
        "reference_bytes": data["reference"].size,
        "restored_bytes": sum(aligned[k].size for k in ("native", "cubic", "measured")),
        "original_chunks": len(seen[0]),
        "december_chunks": len(seen[1]),
        "distinct_positions": len(used),
        "prior": prior,
        "restored_sha256": {
            k: sha(aligned[k]) for k in ("native", "cubic", "measured")
        },
        "correlations": {k: v["reference"] for k, v in scores.items()},
    }


def audit(study=ROOT):
    require(digest(ROOT / "freeze.json") == FREEZE, "Different protocol snapshot")
    pins = read(ROOT / "freeze.json")
    for key, expected in pins.items():
        if key.endswith((".json", ".npz", ".zip", ".png")):
            require(digest(HERE / key) == expected, "Changed frozen asset " + key)
    history = read(ROOT / "history.json")
    with np.load(ROOT / "history.npz", allow_pickle=False) as f:
        flags = f["flags"]
    require(
        sha(flags) == history["sha256"]
        and np.count_nonzero(flags) == history["occupied"]
        and all(
            np.count_nonzero(flags & v) == history["counts"][k]
            for k, v in history["flags"].items()
        ),
        "Wrong exposure history",
    )
    # Check that the earlier published exposure inventory is a subset.
    # The frozen records cannot establish what existed outside those ledgers.
    with np.load(RESULTS / "continuous/history.npz", allow_pickle=False) as z:
        earlier = z["46527"]
    require(
        sha(earlier) == EARLIER_HISTORY and not (earlier & ~flags).any(),
        "Prior history lost",
    )
    layers = set(history["layer_keys"])
    occupied = set()
    report = read(study / "study.json")
    plan = read(ROOT / "plan.json")
    sources = read(ROOT / "sources.json")
    original = read(HERE / "mesh_sources.json")
    bundle = read(RESULTS / "selected" / (SAMPLE + ".json"))
    atlas = read(RESULTS / "coverage/masks.json")["samples"][SAMPLE]
    rows = {r["segment"]: r for r in atlas["grids"]}
    sites = {}
    with (
        patch.object(ct, "fetch", cached),
        ZipFile(RESULTS / "selected" / bundle["archive"]) as archive,
    ):
        volumes = [ct.Volume(SAMPLE, bundle[key]) for key in ("source", "target")]
        for segment, entry in plan["segments"].items():
            src = sources[segment]
            key = SAMPLE + "/" + segment
            old, meta = checked_source(CACHE / key, original[key]["sha256"])
            new, dest = zip_grid(archive, rows[segment])
            require(
                meta["scale"] == dest["scale"]
                and sha(old) == src["t2_xyz"]
                and sha(new) == entry["selected_xyz"]
                and old.shape == new.shape,
                "Wrong TIFXYZ input",
            )
            check_recipe(new, meta["scale"], entry["recipe"])
            codes = classify(new, load_mask(rows[segment]))
            level = entry["recipe"]["level"]
            desc = src["fine_layers"] + str(level) + "/.zarray"
            raw = cached(desc)
            z = json.loads(raw)
            require(
                sha256(raw).hexdigest() == src["pins"][desc]
                and z["chunks"] == [109, 128, 128]
                and z["dtype"] == "|u1"
                and z["order"] == "C"
                and not z["compressor"]
                and z["shape"] == [109, *[n * 20 // (2**level) for n in old.shape[:2]]],
                "Unexpected fine array",
            )
            for i, site in enumerate(entry["sites"], 1):
                name = f"{segment}-{i}"
                sites[name] = check_site(
                    study,
                    name,
                    entry,
                    site,
                    report["sites"][name],
                    src,
                    (old, new, codes),
                    volumes,
                    flags,
                    layers,
                    occupied,
                )
    summary = aggregation(sites)
    require(
        len(sites) == 21
        and sites.keys() == report["sites"].keys()
        and len(occupied) == plan["distinct_box_positions"]
        and summary == report["summary"],
        "Roster or summary mismatch",
    )
    totals = {
        k: sum(v[k] for v in sites.values())
        for k in (
            "ct_bytes",
            "reference_bytes",
            "restored_bytes",
            "original_chunks",
            "december_chunks",
            "distinct_positions",
            "prior",
        )
    }
    positions = {
        tuple(map(int, key.split(",")))
        for v in report["sites"].values()
        for stage in ("original", "december")
        for key in v[stage]
    }
    require(len(positions) == totals["distinct_positions"], "Shared chunk across sites")
    sampled = tuple(np.array(sorted(positions)).T)
    totals.update(
        prior_in_earlier_index=int(np.count_nonzero(earlier[sampled])),
        prior_by_flag={
            k: int(np.count_nonzero(flags[sampled] & bit))
            for k, bit in history["flags"].items()
        },
        sites=len(sites),
        correlations=len(sites) * len(METHODS) * 5,
        disjoint_box_positions=len(occupied),
        sites_without_prior_hits=sum(v["prior"] == 0 for v in sites.values()),
    )
    return {
        "freeze_sha256": FREEZE,
        "study_sha256": digest(study / "study.json"),
        "totals": totals,
        "summary": summary,
        "sites": sites,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT,
        help="Directory with study.json and site arrays",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--out", type=Path, help="Write a new receipt after checking all sites"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Compare with the released receipt"
    )
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("Choose an unused output file")
    try:
        report = audit(args.study)
    except FileNotFoundError as exc:
        p.error(
            f"{exc}. Use the mesh and SCROLL_CACHE directories from the study replay."
        )
    if args.verify:
        require(report == read(ROOT / "check.json"), "Numerical receipt differs")
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
