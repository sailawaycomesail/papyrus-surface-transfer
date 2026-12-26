"""Confirm the direction and half-step convention away from evaluation fields."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from eight_data import read, write
from nine_render import access, box_limits, load_box, sample
from p2_grid import grids
from pitch_study import corr
from scipy.ndimage import map_coordinates

from p2_render import ROOT, digest, render, require, scan


def central(origin, grid, volume, workers):
    axes = [((o + 56) * 4 + np.arange(-1, 65) + 0.5) / 20 for o in origin]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"))
    x = np.stack(
        [
            map_coordinates(a, coords, order=1, output=np.float64, prefilter=False)
            for a in np.moveaxis(grid, -1, 0)
        ],
        axis=-1,
    )
    require((x >= 0).all(), "Missing fine position")
    p = x[1:-1, 1:-1]
    n = np.cross(x[2:, 1:-1] - x[:-2, 1:-1], x[1:-1, 2:] - x[1:-1, :-2])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    v = (p, n, None, np.ones((64, 64), bool))
    z = np.arange(84) - 41.5
    b, pins = load_box(volume, box_limits([v], z), workers)
    a = sample(b, v, z)
    return np.rint(a.reshape(21, 4, 16, 4, 16, 4).mean((1, 3, 5))).astype(
        np.uint8
    ), pins


def run(g, fetch, workers):
    plan = read(ROOT / "plan.json")
    rows = []
    with access(fetch), ThreadPoolExecutor(max_workers=workers) as pool:
        vols = {k: scan(k) for k in ("fine", "mid", "coarse")}
        for origin in plan["pilots"]:
            distance = np.max(
                abs(np.asarray([s["origin"] for s in plan["fields"]]) - origin), axis=1
            )
            require(distance.min() >= 384, "Pilot too close to study")
            x, m, r = render(g, origin, vols, pool)
            f, r["central_chunks"] = central(origin, g["fine"], vols["fine"], workers)
            r["central_sha256"] = digest(f)
            region = x[0, :, 56:72, 56:72]
            checks = {"fine": [corr(region, f), corr(region, f[::-1])]}
            for j, name in enumerate(plan["order"][1:], 1):
                keep = m[0] & m[j]
                a, b = x[0][:, keep], x[j][:, keep]
                checks[name] = [corr(a, b), corr(a, b[::-1])]
            print(origin, checks, flush=True)
            r["correlation"] = checks
            rows.append(r)
    return rows


def check(rows):
    require(
        len(rows) == 3
        and all(
            row["correlation"]["fine"][0] > 0.90
            and all(a > b for a, b in row["correlation"].values())
            for row in rows
        ),
        "Check depth direction before continuing",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid-cache", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run(grids(args.grid_cache), args.fetch, args.workers)
    if args.out:
        write(args.out, result)
    else:
        require(result == read(ROOT / "pilot.json"), "Pilot changed")
    check(result)
