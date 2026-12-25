"""Check depth direction on three prespecified fields outside the evaluation roster."""

import argparse
from pathlib import Path

import numpy as np

from eight_data import ROOT, check, digest, read, write
from eight_grid import SEGMENTS, grids
from eight_render import (
    DEPTH,
    access,
    box_limits,
    geometry,
    layer,
    load_box,
    require,
    sample,
    scan,
)
from pitch_study import corr

PILOTS = ([2048, 2304], [2176, 2432], [2048, 2432])


def run(fetch):
    check("freeze.json")
    g = grids(fetch)
    plan = read(ROOT / "plan.json")
    out = {}
    with access(fetch):
        vol = scan()
        for seg, origin in zip(SEGMENTS, PILOTS, strict=True):
            origins = np.array([q["origin"] for q in plan["segments"][seg]["fields"]])
            require(
                np.max(abs(origins - origin), axis=1).min() >= 384,
                "Pilot overlaps study",
            )
            ref, h = layer(seg, origin)
            raw = geometry(g[seg], origin)["raw"]
            block, pins = load_box(vol, box_limits([raw], DEPTH))
            donor = sample(block, raw, DEPTH)
            direct, reverse = corr(ref, donor), corr(ref, donor[::-1])
            out[seg] = {
                "origin": origin,
                "layer": h,
                "donor": pins,
                "stacks": [digest(ref), digest(donor)],
                "direct": direct,
                "reverse": reverse,
            }
            print(seg, origin, direct, reverse, flush=True)
            require(
                direct is not None and reverse is not None and direct > reverse,
                "Direction inconclusive, stop",
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run(args.fetch)
    if args.out:
        write(args.out, result)
    else:
        require(result == read(ROOT / "pilot.json"), "Pilot differs")
