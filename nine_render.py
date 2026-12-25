"""Matched PHerc0009B views at the published pooled label addresses."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates

import ct
from cross_render import pooled
from ink import digest
from mesh import valid_mask
from nine_grid import grids
from pitch_patch import pinned
from pitch_plan import require
from ray_fields import INNER, METHODS, crop_flags, frames, tangent
from ray_guard import bounds, certified
from ray_plan import HALO, SIDE
from reader_oracle import cached

ROOT = Path(__file__).resolve().parent / "results" / "nine"
VOLUME_HASH = "bcb177e6056972e1821bc0ed659f0c9ddc9d11db66535c5649c59ceca7b01c72"
META = pinned(ROOT / "volumes.json", VOLUME_HASH)
SAMPLE = "PHerc0009B"
FINE, OLD, DEC = "20250820154339", "20250521125136", "20261223152530"
DEPTH_UM = (np.arange(21) * 4 + 13 + 1.5 - 54) * 2.401
DEPTH = DEPTH_UM / 8.64
CANVAS = (6340, 5130)
NAMES = ("reference", "previous", "unchanged", "axial", *METHODS)
ORDER = (*NAMES, "raw")
SHAPES = {k: np.array(v["shape"]) for k, v in META["volumes"].items()}


def access(fetch):
    return nullcontext() if fetch else patch.object(ct, "fetch", cached)


def layer(origin):
    r, c = origin
    require(
        r % SIDE == 0
        and c % SIDE == 0
        and 0 <= r <= CANVAS[0] - SIDE
        and 0 <= c <= CANVAS[1] - SIDE,
        "Reference must be one complete level-2 layer tile",
    )
    folder = META["layers"]
    for name, h in META["pins"].items():
        require(
            sha256(ct.fetch(folder + name)).hexdigest() == h, "Changed surface metadata"
        )
    key = folder + f"2/0/{r // SIDE}/{c // SIDE}"
    b = ct.fetch(key)
    require(len(b) == 109 * SIDE**2, "Different layer shape")
    return pooled(b), {key: sha256(b).hexdigest()}


def interpolate(g, origin, side=SIDE):
    """One regridded pixel is exactly four fine pixels. Keep the same phase globally."""
    require(
        len(origin) == 2 and all(type(t) is int and 0 <= t < 2**31 for t in origin),
        "Bad canvas origin",
    )
    axes = [(x + np.arange(-HALO, side + HALO) + 0.5) / 5 for x in origin]
    (r, u), (c, v) = [(int(np.floor(a[0])), int(np.floor(a[-1])) + 1) for a in axes]
    require(
        r >= 0
        and c >= 0
        and u < len(g)
        and v < g.shape[1]
        and valid_mask(g[r : u + 1, c : v + 1]).all(),
        "Unsupported field or halo",
    )
    xy = np.array(np.meshgrid(*axes, indexing="ij"))
    pos = np.stack(
        [
            map_coordinates(
                a, xy, order=1, output=np.float64, prefilter=False, cval=np.nan
            )
            for a in np.moveaxis(g, -1, 0)
        ],
        axis=-1,
    )
    require(np.isfinite(pos).all() and (pos >= 0).all(), "Invalid control point")
    return pos


def baseline(x):
    p = x[4:-4, 4:-4]
    n = tangent(x, 1)
    ok, valid = crop_flags(certified(*bounds(p, n, DEPTH[0], DEPTH[-1])))
    return p[INNER], n[INNER], ok, valid


def geometry(g, origin):
    prev = baseline(interpolate(g["previous"], origin))
    axial = baseline(interpolate(g["axial"], origin))
    registered = dict(frames(interpolate(g["smooth"], origin), DEPTH))
    p, n, _, _ = registered["native"]
    raw = p, n, None, np.ones(p.shape[:2], bool)
    out = {
        "previous": prev,
        "unchanged": prev,
        "axial": axial,
        **registered,
        "raw": raw,
    }
    for name, (p, n, _, valid) in out.items():
        shape = SHAPES[OLD if name == "previous" else DEC][::-1]
        require(valid.any(), "All rays excluded")
        for z in DEPTH[[0, -1]]:
            x = p + n * z
            require(
                (x >= 0).all() and (x < shape - 1).all(), "Out-of-volume interpolation"
            )
    return out


def scan(key):
    src = META["volumes"][key]
    header = ct.fetch(src["path"] + "0/zarr.json")
    require(sha256(header).hexdigest() == src["sha256"], "Changed scan header")
    with patch.object(ct, "catalog", return_value={SAMPLE: {key: src}}):
        v = ct.Volume(SAMPLE, key)
    require(tuple(SHAPES[key]) == v.shape, "Different shape")
    return v


def box_limits(views, depth=DEPTH):
    """Every 64-cube in the closed bounding box of the trilinear stencils."""
    lo, hi = [], []
    for p, n, *_ in views:
        for d in depth[[0, -1]]:
            points = (p + d * n).reshape(-1, 3)[:, ::-1]
            lo.append(points.min(axis=0))
            hi.append(points.max(axis=0))
    a = np.floor(np.min(lo, axis=0)).astype(int) // 64
    b = (np.floor(np.max(hi, axis=0)).astype(int) + 1) // 64
    require(np.prod(b - a + 1) <= 192, "Excessive chunk box")
    return [a.tolist(), b.tolist()]


def chunks(box):
    return product(*(range(a, b + 1) for a, b in zip(*box, strict=True)))


def boxes(data):
    return {
        OLD: box_limits([data["previous"]]),
        DEC: box_limits([v for k, v in data.items() if k != "previous"]),
    }


def sample(block, xyz, depth=DEPTH):
    """Use float64 positions in a local uint8 volume, float32 interpolation, ties to even."""
    data, origin = block
    p, n, _, valid = xyz
    stack = np.zeros((len(depth), *valid.shape), np.uint8)
    a, b = p[valid], n[valid]
    for plane, d in zip(stack, depth, strict=True):
        y = (a + d * b)[:, ::-1] - origin
        require(
            (y >= 0).all() and (y < np.array(data.shape) - 1).all(),
            "Unplanned scan query",
        )
        values = map_coordinates(data, y.T, order=1, prefilter=False, output=np.float32)
        plane[valid] = np.rint(values).astype(np.uint8)
    return stack


def load_box(vol, box, workers=2):
    from concurrent.futures import ThreadPoolExecutor

    require(type(workers) is int and 1 <= workers <= 4, "Choose 1 to 4 workers")
    dims = (np.array(box[1]) - box[0] + 1) * 64
    require(min(dims) > 0 and np.prod(dims) <= 192 * 64**3, "Excessive box")
    data = np.empty(dims, np.uint8)
    base = np.array(box[0]) * 64
    keys = list(chunks(box))
    hashes = {}
    with ThreadPoolExecutor(workers) as pool:
        for k, b in zip(keys, pool.map(vol.chunk, keys), strict=True):
            loc = np.array(k) * 64 - base
            require(b.dtype == np.uint8 and b.shape == (64,) * 3, "Bad volume chunk")
            data[tuple(slice(v, v + 64) for v in loc)] = b
            hashes[",".join(map(str, k))] = digest(b)
    return (data, base), hashes


def case(g, origin, volumes, workers=2, plan=None):
    views = geometry(g, origin)
    regions = boxes(views)
    if plan is not None:
        require(regions == plan, "Scan footprint changed")
    stacks = {}
    support = {}
    inputs = {}
    stacks["reference"], inputs["layers"] = layer(origin)
    support["reference"] = np.ones((SIDE, SIDE), bool)
    for key in (OLD, DEC):
        block, inputs[key] = load_box(volumes[key], regions[key], workers)
        for method, view in views.items():
            if (method == "previous") != (key == OLD):
                continue
            if method == "native":
                continue
            stacks[method] = sample(block, view)
            support[method] = view[3]
    support["native"] = views["native"][3]
    stacks["native"] = stacks["raw"] * support["native"]
    return stacks, support, views, inputs


def main():
    from nine_export import export

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument(
        "--method",
        choices=(*METHODS, "previous", "axial", "unchanged"),
        default="guard",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true")
    group.add_argument("--cache-only", action="store_true")
    group.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    origin = [args.row, args.column]
    try:
        require(
            args.check == (args.out is None), "Omit the output folder only for --check"
        )
        if args.out:
            from pitch_patch import destination

            destination(args.out)
        g = grids(fetch=args.fetch)
        frame = geometry(g, origin)[args.method]
        box = box_limits([frame])
        key = OLD if args.method == "previous" else DEC
        report = {
            "volume": key,
            "method": args.method,
            "origin_rc": origin,
            "valid": int(frame[3].sum()),
            "chunks_zyx": box,
            "depth_um": DEPTH_UM.tolist(),
        }
        if args.check:
            print(json.dumps(report, indent=2))
            return
        with access(args.fetch):
            block, report["chunks"] = load_box(scan(key), box, args.workers)
        stack = sample(block, frame)
        export(args.out, report, stack, frame)
        print(
            f"Wrote {args.out} with {report['valid']} valid rays. Keep valid.tif with the stack."
        )
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
