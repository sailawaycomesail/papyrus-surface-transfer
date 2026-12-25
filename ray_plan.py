"""Fix supported geometry windows and unused fine CT regions before ray tests."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

import ct
from inspect_surface import grids, summed
from mesh import FILES, load_grid
from pitch_plan import CONTROL, SAMPLE, read, require
from pitch_plan import ROOT as PRIOR

ROOT = PRIOR.parent / "rays"
SIDE, HALO = 128, 14
FINE_SHAPE = (74568, 23891, 23891)
SEED = "papyrus-surface-transfer/rays/2026-12-25/v1"


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), file=f)


def order(label, pair):
    return sha256(f"{SEED}/{label}/{pair[0]}/{pair[1]}".encode()).digest()


def rect(origin, step, side=SIDE, pad=HALO):
    """Closed range of control vertices read by bilinear interpolation."""
    lo = np.floor((np.array(origin) - pad + 0.5) * step).astype(int)
    hi = np.floor((np.array(origin) + side + pad - 0.5) * step).astype(int) + 1
    return [lo.tolist(), hi.tolist()]


def intersects(first, second):
    return all(a <= d and c <= b for a, b, c, d in zip(*first, *second, strict=True))


def allowed(prefix, box):
    (r, c), (u, v) = box
    return (
        r >= 0
        and c >= 0
        and u < prefix.shape[0]
        and v < prefix.shape[1]
        and prefix[u, v] + prefix[r, c] == prefix[r, v] + prefix[u, c]
    )


def fine_grid(key, *, fetch=False):
    row = read(PRIOR / "sources.json")[key]
    base = row["fine_grid"]
    for f in FILES:
        path = base + f
        data = ct.fetch(path) if fetch else (ct.CACHE / path).read_bytes()
        require(sha256(data).hexdigest() == row["pins"][path], "Fine input changed")
    g, meta = load_grid(ct.CACHE / base)
    require(meta["scale"] == [0.05, 0.05], "Different original scale")
    return g


def fine_keys(key, origin):
    """Level-zero layer objects for the central 64 × 64 aligned addresses."""
    base = read(PRIOR / "sources.json")[key]["fine_layers"] + "0/0/"
    s = 4 if key == CONTROL else 1
    start = np.array(origin) * s
    return [
        base + str(i) + "/" + str(j)
        for i, j in product(
            *(range(a // 128, (a + s * 64 - 1) // 128 + 1) for a in start)
        )
    ]


def fine_site(key, old, prefix, blocked, seen, used, fetch):
    g = fine_grid(key, fetch=fetch)
    step = old["recipe"]["aligned_step"]
    starts = product(*(range(0, round(n / step) - SIDE + 1, SIDE) for n in g.shape[:2]))
    for corner in sorted(starts, key=lambda o: order("fine/" + key, o)):
        origin = [v + 32 for v in corner]
        box = rect(origin, step, side=64, pad=4)
        if not allowed(prefix, box) or any(intersects(box, b) for b in blocked):
            continue
        layers = fine_keys(key, origin)
        if any(path in seen for path in layers):
            continue
        (r, c), (u, v) = box
        xyz = g[r : u + 1, c : v + 1].reshape(-1, 3).astype(float)
        if not np.isfinite(xyz).all() or not (xyz >= 0).all():
            continue
        # Convex hull of controls, normal reaches at most 10 voxels per axis.
        # Include trilinear neighbors and an additional rounding allowance.
        lo = np.floor(xyz.min(0)[::-1] - 12).astype(int)
        hi = np.ceil(xyz.max(0)[::-1] + 12).astype(int)
        if (lo < 0).any() or (hi >= FINE_SHAPE).any():
            continue
        chunks = [(lo // 64).tolist(), (hi // 64).tolist()]
        if any(intersects(chunks, b) for b in used):
            continue
        used.append(chunks)
        blocked.append(box)
        return {
            "origin_rc": origin,
            "layers": layers,
            "vertices_rc": box,
            "chunks_zyx": chunks,
        }
    raise ValueError("No eligible disjoint fine field for " + key)


def places(name, codes, step, blocked):
    """Select up to three disjoint footprints on a 32-pixel lattice."""
    prefix = summed(codes)
    axes = [
        range(32, int(n / s) - SIDE + 1, 32)
        for n, s in zip(codes.shape, step, strict=True)
    ]
    result = []
    # Vectorized integral-image query, then rank only supported positions.
    a, b = [np.array(list(v), dtype=np.int64) for v in axes]
    if not len(a) or not len(b):
        return result
    axis_bounds = []
    for x, s in zip((a, b), step, strict=True):
        y = np.floor((x + SIDE + HALO - 0.5) * s).astype(int) + 1
        axis_bounds.append((np.floor((x - HALO + 0.5) * s).astype(int), y))
    (r, u), (c, v) = axis_bounds
    i, j = u < prefix.shape[0], v < prefix.shape[1]
    a, r, u = a[i], r[i], u[i]
    b, c, v = b[j], c[j], v[j]
    ok = (
        prefix[np.ix_(u, v)] + prefix[np.ix_(r, c)]
        == prefix[np.ix_(r, v)] + prefix[np.ix_(u, c)]
    )
    origins = [(int(a[i]), int(b[j])) for i, j in zip(*np.where(ok), strict=True)]
    for start in sorted(origins, key=lambda o: order(name, o)):
        box = rect(start, step)
        if any(intersects(box, b) for b in blocked):
            continue
        require(allowed(prefix, box), "Unexpected atlas obstruction")
        result.append({"origin_rc": list(start), "vertices_rc": box})
        blocked.append(box)
        if len(result) == 3:
            break
    return result


def plan(fetch=False):
    previous = read(PRIOR / "plan.json")["segments"]
    villa = read(PRIOR / "villa.json")["grids"]
    seen = set(read(PRIOR / "history.json")["layer_keys"])
    seen.update(s["layer"] for g in previous.values() for s in g["sites"])
    used = [[p, p] for p in read(ROOT / "history.json")["pilot_fine_zyx"]]
    report = {"grids": {}, "fine": {}}
    for info, xyz, _, codes in grids():
        sample = info["sample"]
        key = info["segment"]
        name = sample + "/" + key
        row = villa[name]
        step = np.array(row["adjusted"]["scale_xy"][::-1])
        blocked = []
        if sample == SAMPLE and key in previous:
            old = previous[key]
            blocked.extend(s["cells_rc"] for s in old["sites"])
            report["fine"][key] = fine_site(
                key, old, summed(codes), blocked, seen, used, fetch
            )
        report["grids"][name] = {
            "step_rc": step.tolist(),
            "voxel_um": row["voxel_um"],
            "target": info["target"],
            "sites": places(name, codes, step, blocked),
        }
    require(
        len(report["fine"]) == 7 and len(report["grids"]) == 94, "Incomplete grid set"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--fetch", action="store_true", help="Retrieve missing March grids")
    args = p.parse_args()
    result = plan(args.fetch)
    if args.out:
        write(args.out, result)
    else:
        require(result == read(ROOT / "plan.json"), "Roster mismatch")
    print("December fields", sum(len(s["sites"]) for s in result["grids"].values()))
    print("March fields", len(result["fine"]))
