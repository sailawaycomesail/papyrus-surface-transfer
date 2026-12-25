"""Freeze reference addresses and paired CT footprints using released geometry only."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from continuous_plan import history, read
from cross_surface import DEPTH
from ink import digest
from inspect_surface import OPEN, grids
from replica_plan import REG

SAMPLE = "PHerc0814"
ROOT = Path(__file__).resolve().parent / "results" / "pitch"
TARGET = 9.596
PITCH = 9.362
SIDE = 128
LIMIT = 3
CONTROL = "20260226000000"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def spacing(xyz, scale):
    good = np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1)
    medians = []
    for axis in range(2):
        a = np.moveaxis(xyz, axis, 0).astype(float)
        v = np.moveaxis(good, axis, 0)
        d = np.linalg.norm(np.diff(a, axis=0)[v[1:] & v[:-1]], axis=-1)
        medians.append(np.median(d[d > 0]) * PITCH)
    measured = TARGET / np.array(medians)
    # The fine mesh has 20 output pixels per control interval at level zero.
    steps = 0.05 * (2.0 ** np.arange(3))
    errors = np.max(np.abs(np.log(steps[:, None] / measured)), axis=1)
    level = int(np.argmin(errors))
    return {
        "median_edges_rc_um": list(map(float, medians)),
        "native_step_rc": list(map(float, scale[::-1])),
        "native_pitch_rc_um": (medians * np.array(scale[::-1])).tolist(),
        "measured_step_rc": measured.tolist(),
        "level": level,
        "aligned_step": float(steps[level]),
        "aligned_pitch_rc_um": (np.array(medians) * steps[level]).tolist(),
    }


def axes(recipe, origin, size=SIDE):
    """Each value is a stored control coordinate. The comparison uses one common UV box."""
    direct = [
        (np.arange(size) + start + 0.5) * recipe["aligned_step"] for start in origin
    ]
    yield "aligned", direct
    for mode in ("native", "measured"):
        # Include one sample beyond each of the two bracketing values for cubic interpolation.
        step = recipe[mode + "_step_rc"]
        pos = [
            np.arange(int(np.floor(v[0] / s)) - 1, int(np.ceil(v[-1] / s)) + 2) * s
            for s, v in zip(step, direct, strict=True)
        ]
        yield mode, pos


def bounds(recipe, origin, size=SIDE):
    all_axes = list(axes(recipe, origin, size))
    lo = np.floor(
        np.min([[v[0] for v in pair] for _, pair in all_axes], axis=0)
    ).astype(int)
    hi = (
        np.floor(
            np.max([[v[-1] for v in pair] for _, pair in all_axes], axis=0)
        ).astype(int)
        + 1
    )
    return lo, hi


def sample(xyz, pair):
    """Bilinear interpolation in the unmodified control lattice, followed by signed unit normals."""
    idx = np.array(np.meshgrid(*pair, indexing="ij"))
    a = np.stack(
        [
            map_coordinates(
                ch,
                idx,
                output=np.float64,
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            )
            for ch in xyz.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    u, v = np.gradient(a, axis=(0, 1))
    n = np.cross(u, v)
    length = np.linalg.norm(n, axis=2)
    require(
        np.isfinite(a).all() and (a >= 0).all() and (length > 1e-5).all(),
        "Invalid interpolated grid",
    )
    n /= length[..., None]
    for k in (n, n.swapaxes(0, 1)):
        require(((k[1:] * k[:-1]).sum(-1) > 0).all(), "Normal reversal")
    return a, n


def footprint(old, new, lo, hi):
    """Convex hull bound for bilinear interpolation plus every depth and trilinear neighbor."""
    q = np.s_[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
    raw = np.vstack([g[q].reshape(-1, 3) for g in [old, new]]).astype(float)
    require(np.isfinite(raw).all() and (raw >= 0).all(), "Invalid paired input")
    margin = np.max(np.abs(DEPTH)) + 1e-5
    low = np.floor(raw.min(0)[::-1] - margin).astype(int)
    high = np.floor(raw.max(0)[::-1] + margin).astype(int) + 1
    if (low < 0).any() or (
        high >= np.minimum(REG["source_shape_zyx"], REG["target_shape_zyx"])
    ).any():
        return None
    return tuple(map(int, low // 64)), tuple(map(int, high // 64))


def chunks(box):
    return set(product(*(range(l, h + 1) for l, h in zip(*box, strict=True))))


def tables():
    from mesh import CACHE, FILES, load_grid

    src = read(ROOT / "sources.json")
    pins = read(ROOT.parent.parent / "mesh_sources.json")
    for info, xyz, _, codes in grids(SAMPLE):
        key = info["segment"]
        if key not in src:
            continue
        name = SAMPLE + "/" + key
        path = CACHE / name
        for f in FILES:
            require(
                sha256((path / f).read_bytes()).hexdigest() == pins[name]["sha256"][f],
                "Source grid hash mismatch",
            )
        old, meta = load_grid(path)
        require(
            meta["scale"] == info["scale"] and digest(old) == src[key]["t2_xyz"],
            "Historical surface changed",
        )
        yield key, info, old, xyz, codes


def candidates(key, old, new, codes, recipe, flags, seen_layers):
    counts = Counter()
    side = SIDE
    extent = [round(n / recipe["aligned_step"]) for n in old.shape[:2]]
    base = (
        read(ROOT / "sources.json")[key]["fine_layers"] + str(recipe["level"]) + "/0/"
    )
    for r, c in product(*(range(0, n + 1 - side, side) for n in extent)):
        origin = (r, c)
        lo, hi = bounds(recipe, origin)
        if (
            (lo < 0).any()
            or (hi > codes.shape).any()
            or not (codes[lo[0] : hi[0], lo[1] : hi[1]] == OPEN).all()
        ):
            counts["blocked"] += 1
            continue
        layer = base + str(r // side) + "/" + str(c // side)
        if layer in seen_layers:
            counts["cached_layer"] += 1
            continue
        box = footprint(old, new, lo, hi)
        if box is None:
            counts["out_of_bounds"] += 1
            continue
        mask = flags[tuple(slice(l, h + 1) for l, h in zip(*box, strict=True))]
        counts["eligible"] += 1
        yield (
            {
                "origin_rc": [r, c],
                "box_zyx": box,
                "layer": layer,
                "cells_rc": [lo.tolist(), hi.tolist()],
                "prior_in_box": int(np.count_nonzero(mask)),
                "positions": int(mask.size),
            },
            counts,
        )
    yield None, counts


def rays(old, new, recipe, origin):
    """Upper bound on all chunks touched by depth rays including trilinear neighbors."""
    covered = set()
    for name, pair in axes(recipe, origin):
        for g in [old, new] if name == "aligned" else [new]:
            p, n = sample(g, pair)
            a = p + n * DEPTH[0]
            b = p + n * DEPTH[-1]
            lo = np.floor((np.minimum(a, b) - 1e-6) / 64).astype(np.int32)
            hi = np.floor((np.maximum(a, b) + 1.000001) / 64).astype(np.int32)
            require((hi - lo <= 1).all(), "Unexpected ray length")
            for sel in product([0, 1], repeat=3):
                x, y, z = [(hi if k else lo)[..., j] for j, k in enumerate(sel)]
                for i in np.unique((z * 256 + y) * 256 + x):
                    covered.add((int(i // 65536), int(i // 256 % 256), int(i % 256)))
    return covered


def plan():
    h = read(ROOT / "history.json")
    with np.load(ROOT / "history.npz", allow_pickle=False) as ar:
        flags = ar["flags"]
    require(
        digest(flags) == h["sha256"]
        and np.array_equal(flags, history("46527", flags & 15)[0]),
        "History mismatch",
    )
    available = {}
    surfaces = {}
    report = {}
    for key, info, old, new, codes in tables():
        recipe = spacing(new, info["scale"])
        surfaces[key] = old, new
        options = []
        for opt, count in candidates(
            key, old, new, codes, recipe, flags, set(h["layer_keys"])
        ):
            if opt is not None:
                options.append(opt)
        report[key] = {
            "recipe": recipe,
            "selected_xyz": digest(new),
            "counts": dict(count),
            "sites": [],
        }
        available[key] = options
    occupied = set()
    # Allocate scarce surfaces first, then spread the sites across each lattice.
    for _ in range(LIMIT):
        for key in sorted(available, key=lambda k: (len(available[k]), k)):
            sites = report[key]["sites"]

            def order(o, sites=sites):
                r, c = o["origin_rc"]
                dist = min(
                    (
                        (r - i) ** 2 + (c - j) ** 2
                        for i, j in (a["origin_rc"] for a in sites)
                    ),
                    default=0,
                )
                return -dist, r, c

            best = None

            def priority(o):
                return (Fraction(o["prior_in_box"], o["positions"]), order(o))

            for opt in sorted(available[key], key=priority):
                blocks = chunks(opt["box_zyx"])
                if blocks.intersection(occupied):
                    continue
                if "ray_counts" not in opt:
                    active = rays(
                        *surfaces[key], report[key]["recipe"], opt["origin_rc"]
                    )
                    require(active <= blocks, "Ray box beyond planned bounds")
                    prior = sum(int(flags[i] > 0) for i in active)
                    opt["ray_counts"] = [prior, len(active)]
                prior, n = opt["ray_counts"]
                rank = (Fraction(prior, n), priority(opt))
                if best is None or rank < best[0]:
                    best = rank, opt
                if prior == 0:
                    break
            if best is not None:
                opt = best[1]
                occupied.update(chunks(opt["box_zyx"]))
                sites.append(opt)
    return {
        "size": SIDE,
        "limit": LIMIT,
        "distinct_box_positions": len(occupied),
        "segments": report,
    }


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    obj = plan()
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(text)
    else:
        require(text == (ROOT / "plan.json").read_text(), "Frozen roster differs")
    for k, r in obj["segments"].items():
        print(k, r["recipe"]["level"], r["counts"], len(r["sites"]))
    print("Reserved chunk positions", obj["distinct_box_positions"])


if __name__ == "__main__":
    main()
