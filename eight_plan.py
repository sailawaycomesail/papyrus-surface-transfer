"""Rebuild the PHerc0841 footprint without opening any CT or class payload."""

import argparse
from pathlib import Path

import numpy as np

from eight_grid import SEGMENTS, grids
from eight_labels import masks
from eight_render import DEPTH, ORDER, ROOT, box_limits, geometry, require
from ink import digest
from nine_overlap import windows
from nine_plan import roster, tiles
from nine_render import chunks
from nine_study import read, write
from ray_fields import METHODS


def support(directory, seg, fetch=False):
    v, s = masks(directory, seg, fetch)
    m = v & s
    require(np.array_equal(m, s), "Supervision outside validation")
    origins = roster(m, s)
    return origins, tiles(m, origins)


def build(directory, fetch=False):
    out = {"grid": "PHerc0841", "order": list(ORDER), "segments": {}}
    used = set()
    donors = grids(fetch)
    for seg in SEGMENTS:
        origins, masks2 = support(directory, seg, fetch)
        region = set()
        rows = []
        for origin, m in zip(origins, masks2, strict=True):
            views = geometry(donors[seg], origin)
            box = box_limits(list(views.values()), DEPTH)
            region.update(chunks(box))
            good = {k: views[k][-1] for k in METHODS}
            rows.append(
                {
                    "origin": origin,
                    "mask": digest(m),
                    "pixels": int(m.sum()),
                    "box": box,
                    "excluded": {k: int((m & ~a).sum()) for k, a in good.items()},
                    "shared": int(
                        (m & np.logical_and.reduce(list(good.values()))).sum()
                    ),
                    "restored": int((m & ~good["native"] & good["guard"]).sum()),
                    "lost": int((m & good["native"] & ~good["guard"]).sum()),
                    "mask_hashes": {k: digest(a) for k, a in good.items()},
                }
            )
        counts = {
            k: sum(x[k] for x in rows) for k in ("pixels", "shared", "restored", "lost")
        }
        counts["excluded"] = {k: sum(x["excluded"][k] for x in rows) for k in METHODS}
        counts.update(contexts=len(windows(origins)), chunks=len(region))
        out["segments"][seg] = {"summary": counts, "fields": rows}
        used.update(region)
        print(seg, counts, flush=True)
    out["chunks"] = len(used)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = build(args.cache, args.fetch)
    if args.out:
        write(args.out, data)
    else:
        require(data == read(ROOT / "plan.json"), "Different plan")
