"""Rebuild the fixed UV and physical XY comparisons on the six known fields."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from continuous_region import ROOT as STUDY
from continuous_region import digest, footprint, geometry, read, released, sections
from earlier_grid import grid, r46527, scan, w016
from pooled_grid import points, sample_xyz

ROOT = STUDY.parent / "reader"
RADIUS = 80
LAYOUTS = ("previous", "unchanged", "axial", "smooth")


def fields():
    return [
        {k: v for k, v in item.items() if k in ("id", "case", "origin_rc", "shape_rc")}
        for item in read(STUDY / "index.json")
    ] + [
        {
            "id": "46527-edge",
            "case": "46527",
            "origin_rc": [1920, 640],
            "shape_rc": [128, 128],
        }
    ]


def trace(surface, ok, xyz, radius=RADIUS):
    """Intersect triangles with a single Z, using a half-open crossing rule."""
    corners = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, 1:] & ok[1:, :-1]
    # Reject cells that cannot cross the plane, before constructing triangles.
    z = surface[:, :, 2]
    a = z[:-1, :-1] < xyz[2]
    corners &= (
        (a != (z[:-1, 1:] < xyz[2]))
        | (a != (z[1:, :-1] < xyz[2]))
        | (a != (z[1:, 1:] < xyz[2]))
    )
    y, x = np.where(corners)
    tl, tr, bl, br = (
        surface[y, x],
        surface[y, x + 1],
        surface[y + 1, x],
        surface[y + 1, x + 1],
    )
    v = np.stack([tl, tr, br, tl, br, bl], axis=1).reshape(-1, 3, 3).astype(float) - xyz
    v = v[(v[:, :, 2].min(1) < 0) & (v[:, :, 2].max(1) >= 0)]
    nxt = np.roll(v, -1, axis=1)
    hit = (v[:, :, 2] < 0) != (nxt[:, :, 2] < 0)
    origin = v[hit]
    delta = nxt[hit] - origin
    line = origin[:, :2] - delta[:, :2] * origin[:, 2:3] / delta[:, 2:3]
    line = line.reshape(-1, 2, 2)
    take = (line.max(1) >= -radius).all(1) & (line.min(1) <= radius).all(1)
    take &= np.any(line[:, 0] != line[:, 1], axis=1)
    return (line[take].reshape(-1, 4) + radius).astype("<f4")


def correlation(a, b, mask):
    if not mask.any():
        return None
    x = a[..., mask].astype(float).ravel()
    y = b[..., mask].astype(float).ravel()
    x -= x.mean()
    y -= y.mean()
    product = np.linalg.norm(x) * np.linalg.norm(y)
    if product == 0:
        return None
    return round(float(x @ y / product), 9)


def assessment(stacks, mask):
    ref = stacks["previous"]
    out = {"common": int(mask.sum()), "total": mask.size}
    for method in LAYOUTS[1:]:
        x = stacks[method]
        out[method] = {
            "stack": correlation(ref, x, mask),
            "plane_10": correlation(ref[10], x[10], mask),
        }
    out["tiles"] = []
    for i in range(0, len(mask), 64):
        for j in range(0, mask.shape[1], 64):
            tile = mask[i : i + 64, j : j + 64]
            if tile.sum() < 2048:
                continue
            window = (slice(None), slice(i, i + 64), slice(j, j + 64))
            out["tiles"].append(
                {
                    "local_rc": [i, j],
                    "common": int(tile.sum()),
                    **{
                        m: correlation(ref[window], stacks[m][window], tile)
                        for m in LAYOUTS[1:]
                    },
                }
            )
    return out


def collect(surface, mask, volume, radius=RADIUS):
    entries = []
    images = []
    lines = {key: [] for key in LAYOUTS[1:]}
    counts = {key: 0 for key in lines}
    h, w = mask["smooth"].shape
    n = 2 * radius + 1
    for y in (h // 4, h // 2, 3 * h // 4):
        for x in (w // 4, w // 2, 3 * w // 4):
            entry = {"local_rc": [y, x], "index": None}
            entries.append(entry)
            if not mask["smooth"][y, x]:
                continue
            center = surface["smooth"][y, x]
            xyz = np.rint(center).astype(int)
            start = xyz[::-1] - [0, radius, radius]
            im = volume.box(start, (1, n, n))[0]
            entry.update(
                {
                    "index": len(images),
                    "center_xyz": xyz.tolist(),
                    "surface_xyz": center.tolist(),
                    "segments": {},
                }
            )
            images.append(im)
            for m, segments in lines.items():
                a = trace(surface[m], mask[m], xyz, radius)
                entry["segments"][m] = [counts[m], len(a)]
                counts[m] += len(a)
                segments.append(a)
    if not images:
        raise ValueError("No supported anchor")
    return entries, {
        "xy": np.stack(images),
        **{"trace_" + k: np.concatenate(v) for k, v in lines.items()},
    }


def compute(row, previous, smooth, workers):
    case = row["case"]
    axial = (w016.transform if case == "w016" else r46527.mapped)(
        previous, "axial"
    ).astype("<f4")
    surfaces = {}
    stacks = {}
    masks = {}
    notes = {"id": row["id"], "case": case, "radius": RADIUS, "inputs": {}}
    for m, g in zip(LAYOUTS, (previous, previous, axial, smooth), strict=True):
        vol = scan(case, m)
        center, normal, ok = geometry(g, row["origin_rc"], row["shape_rc"])
        chunks = footprint(center, normal, ok, vol.shape)

        def prime(key, vol=vol):
            vol.chunk(key)

        if workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                for _ in pool.map(prime, chunks):
                    pass
        data = np.zeros((21, *ok.shape), "u1")
        for sl in sections(ok):
            p = points(center[sl], normal[sl], ok[sl])
            data[(slice(None), *sl)] = sample_xyz(vol, p, ok[sl])
        stacks[m] = data
        masks[m] = ok
        surfaces[m] = center.astype("<f4")
        notes["inputs"][m] = {
            "stack": digest(data),
            "mask": digest(ok),
            "centers": digest(surfaces[m]),
            "supported": int(ok.sum()),
            "chunks_zyx": chunks,
        }
        print(row["id"], m, len(chunks), int(ok.sum()), flush=True)
    common = np.logical_and.reduce(list(masks.values()))
    notes["metrics"] = assessment(stacks, common)
    notes["anchors"], panels = collect(surfaces, masks, scan(case, "smooth"))
    panels.update({m: stacks[m][10] for m in LAYOUTS[:-1]})
    panels["common"] = common.astype("u1")
    notes["arrays"] = {k: digest(v) for k, v in panels.items()}
    return notes, panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New folder for reproduction")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Require exact correspondence with release",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for case in ("w016", "46527"):
        previous = grid(case)
        smooth = released(case)
        for row in fields():
            if row["case"] != case:
                continue
            name = row["id"]
            result, panels = compute(row, previous, smooth, args.workers)
            path = args.output / (name + "-sections.npz")
            with path.open("xb") as f:
                np.savez_compressed(f, **panels)
            records[name] = result
            if args.compare:
                with np.load(ROOT / path.name, allow_pickle=False) as f:
                    if set(f.files) != set(panels) or any(
                        not np.array_equal(f[k], v) for k, v in panels.items()
                    ):
                        raise ValueError("Section data changed for " + name)
    out = args.output / "sections.json"
    out.write_text(
        json.dumps(records, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    if args.compare and read(out) != read(ROOT / out.name):
        raise ValueError("Section metadata or measurements changed")
    print("Compared", len(records), "fields")


if __name__ == "__main__":
    main()
