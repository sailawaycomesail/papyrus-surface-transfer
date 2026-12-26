"""Reserve the full PHerc0500P2 roster before CT access. No mark values."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import p2_grid
import p2_labels
from eight_data import read, write
from nine_overlap import windows

from p2_render import ORDER, ROOT, digest, footprint, frame, require


def roster(directory):
    v, s = p2_labels.masks(directory)
    keep = v & s
    sites = read(p2_labels.ROOT / "support.json")["level2_tiling"]["sites"]
    origins = [tuple(k["origin_rc"]) for k in sites]
    require(
        sum(k["evaluation"] for k in sites) == int(keep.sum()) == 2830770
        and len(sites) == len(set(origins)) == 248
        and len(windows(origins)) == 842,
        "Incomplete roster",
    )
    return keep, sites


def build(g, directory):
    keep, sites = roster(directory)
    cover = {name: set() for name in ("mid", "coarse")}
    rows = []
    fields = [tuple(info["origin_rc"]) for info in sites]
    for info in sites:
        r, c = info["origin_rc"]
        m = keep[r : r + 128, c : c + 128]
        require(
            int(m.sum()) == info["evaluation"] and len(info["regions"]) == 1,
            "Different evaluation support",
        )
        row = {
            "origin": [r, c],
            "region": info["regions"][0],
            "n": int(m.sum()),
            "mask": digest(m),
        }
        good = m.copy()
        for name, covered in cover.items():
            v = frame(g[name], (r, c), name)
            keys = footprint(v, name)
            good &= v[2]
            covered.update(keys)
            row[name] = {
                "n_keys": len(keys),
                "keys": digest(np.asarray(keys, dtype="<i4")),
                "valid": digest(v[2]),
                "support": int((m & v[2]).sum()),
            }
        row["shared"] = int(good.sum())
        rows.append(row)
        if len(rows) % 40 == 0:
            print("Planned", len(rows), flush=True)
    chosen = [
        min(
            (x for x in rows if x["region"] == i),
            key=lambda x: (-x["shared"], x["origin"]),
        )["origin"]
        for i in range(1, 5)
    ]
    pilots = pilot_sites(g, fields)
    return {
        "order": list(ORDER),
        "grids": {k: digest(v) for k, v in g.items()},
        "fields": rows,
        "windows": len(windows(fields)),
        "keys": {k: len(v) for k, v in cover.items()},
        "totals": {k: sum(x[k]["support"] for x in rows) for k in cover},
        "shared": sum(x["shared"] for x in rows),
        "examples": chosen,
        "pilots": pilots,
    }


def pilot_sites(g, origins):
    # Fixed anchors, then nearest full geometry on the 128 lattice.
    selected = []
    for a, b in ((1024, 1664), (3072, 2816), (4992, 1536)):
        choices = sorted(
            product(range(128, 6017, 128), range(128, 3329, 128)),
            key=lambda t: ((t[0] - a) ** 2 + (t[1] - b) ** 2, t),
        )
        for r, c in choices:
            if np.max(abs(np.asarray(origins + selected) - [r, c]), axis=1).min() < 384:
                continue
            q = g["fine"][
                (r - 3) // 5 : (r + 132) // 5 + 2, (c - 3) // 5 : (c + 132) // 5 + 2
            ]
            if not (q >= 0).all():
                continue
            if all(frame(g[k], (r, c), k)[2].mean() >= 0.95 for k in ("mid", "coarse")):
                selected.append([r, c])
                break
    require(len(selected) == 3, "No supported direction check")
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid-cache", type=Path, required=True)
    p.add_argument("--label-cache", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = build(p2_grid.grids(args.grid_cache), args.label_cache)
    if args.out:
        write(args.out, data)
    else:
        require(data == read(ROOT / "plan.json"), "Different pre-CT plan")
    print({k: v for k, v in data.items() if k != "fields"})
