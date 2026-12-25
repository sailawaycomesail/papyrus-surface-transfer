"""Check direction on separate fields without using any annotations."""

import argparse
import json

import numpy as np
from scipy.ndimage import map_coordinates

from nine_render import (
    DEC,
    FINE,
    OLD,
    ROOT,
    access,
    box_limits,
    case,
    digest,
    grids,
    load_box,
    require,
    sample,
    scan,
)
from pitch_study import corr

PILOTS = [[1024, 2048], [2944, 2048], [3584, 3072]]


def fine_check(origin, grid, scan, workers):
    # Independent fine-grid sampler. The middle 16 pooled pixels span 64 native pixels.
    axes = [((o + 56) * 4 + np.arange(-1, 65) + 0.5) / 20 for o in origin]
    xy = np.array(np.meshgrid(*axes, indexing="ij"))
    x = np.stack(
        [
            map_coordinates(a, xy, order=1, output=np.float64, prefilter=False)
            for a in np.moveaxis(grid, -1, 0)
        ],
        axis=-1,
    )
    p = x[1:-1, 1:-1]
    n = np.cross(x[2:, 1:-1] - x[:-2, 1:-1], x[1:-1, 2:] - x[1:-1, :-2])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    view = (p, n, None, np.ones((64, 64), bool))
    depths = np.arange(-41.0, 43.0)
    box = box_limits([view], depths)
    block, pins = load_box(scan, box, workers)
    a = sample(block, view, depths)
    fine = np.rint(a.reshape(21, 4, 16, 4, 16, 4).mean(axis=(1, 3, 5))).astype("u1")
    return fine, pins


def run(fetch, workers):
    g = grids(fetch)
    reports = []
    with access(fetch):
        volumes = {k: scan(k) for k in (FINE, OLD, DEC)}
        for origin in PILOTS:
            stacks, support, _, pins = case(g, origin, volumes, workers)
            ref = stacks["reference"]
            fine, pins[FINE] = fine_check(origin, g["fine"], volumes[FINE], workers)
            region = ref[:, 56:72, 56:72]
            stats = {"fine_central_16": [corr(region, fine), corr(region, fine[::-1])]}
            for name in ("previous", "unchanged", "axial", "native", "guard"):
                valid = support[name]
                a = stacks[name][:, valid]
                stats[name] = [corr(ref[:, valid], a), corr(ref[:, valid], a[::-1])]
            reports.append(
                {
                    "origin": origin,
                    "inputs": pins,
                    "correlation": stats,
                    "reference": digest(ref),
                    "central": digest(fine),
                }
            )
            print(origin, stats, flush=True)
    return {"pairs": ["forward", "depth_reversed"], "fields": reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = run(args.fetch, args.workers)
    if args.verify:
        require(
            result == json.loads((ROOT / "pilot.json").read_bytes()),
            "Changed pilot result",
        )
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
