"""A geometry-only, spatially distributed sample, separate from earlier CT reads."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cross_render import VIEWS, geometry, history, plan, pooled
from cross_surface import (
    DEPTH,
    EXTENT,
    LAYERS,
    METHODS,
    REG,
    ROOT,
    controls,
    positions,
    transform,
)
from ct import fetch
from ink import digest, render, separate
from ink_split import actual_chunks, lock_or_compare
from mesh import valid_mask
from probes import ncc

PLATES = ("previous", "unchanged", "smooth")
RADIUS = 40


def mapped(q, off, m, *, geometry_only=False):
    patch = transform(q, m).astype(float)
    if not valid_mask(patch).all():
        raise ValueError("Out of bounds")
    # At fixed UV, positions are linear in depth. Only endpoints can
    # determine a box extreme. Keep the middle pair for the XY camera.
    depths = DEPTH[[0, 10, 11, -1]] if geometry_only else DEPTH
    xyz = positions(patch, off, depths=depths)
    # Row 64, column 64, zero normal displacement. The center of the
    # archive's middle four-plane group has a small positive offset.
    k = 1 if geometry_only else 10
    center = xyz[k, 64, 64] - (xyz[k + 1, 64, 64] - xyz[k, 64, 64]) / 8
    yy, xx = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
    xy = center + np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
    return xyz, xy, patch


def windows(grid, origin, *, geometry_only=False):
    q, off = controls(grid, origin)
    for m in METHODS:
        yield m, mapped(q, off, m, geometry_only=geometry_only)


def footprint(grid, p):
    lo = []
    hi = []
    used = set()
    for m, (xyz, xy, _) in windows(grid, p, geometry_only=True):
        for a in [xyz, xy] if m in PLATES else [xyz]:
            used.update(actual_chunks(a))
            lo.append(a.reshape(-1, 3).min(0))
            hi.append(a.reshape(-1, 3).max(0))
    return {
        "origin_rc": p,
        "lo": np.floor(np.min(lo, axis=0)).astype(int).tolist(),
        "hi": np.ceil(np.max(hi, axis=0)).astype(int).tolist(),
        "footprint_zyx": sorted(map(list, used)),
    }


def candidates(i, j):
    """One stratum of complete 128-pixel lattice tiles, nearest midpoint first."""
    shape = np.array(EXTENT) // 128
    start = np.asarray([i, j]) * shape // 8
    stop = (np.asarray([i, j]) + 1) * shape // 8

    def key(rc):
        return (int(np.sum((np.asarray(rc) * 2 - start - stop + 1) ** 2)), rc)

    sites = [
        (r, c)
        for r in range(int(start[0]), int(stop[0]))
        for c in range(int(start[1]), int(stop[1]))
    ]
    return [[128 * r, 128 * c] for r, c in sorted(sites, key=key)]


def select(prev, validation):
    used, boxes = history()
    for row in validation:
        used.update(map(tuple, row["footprint_zyx"]))
        boxes.append(row)
    accepted = []
    rejected = {"incomplete": 0, "overlap": 0}
    empty = []
    for i, j in np.ndindex(8, 8):
        for p in candidates(i, j):
            try:
                controls(prev, p)
            except ValueError:
                rejected["incomplete"] += 1
                continue
            row = footprint(prev, p)
            chunk = set(map(tuple, row["footprint_zyx"]))
            if chunk & used or any(not separate(row, b) for b in boxes):
                rejected["overlap"] += 1
                continue
            boxes.append(row)
            used.update(chunk)
            accepted.append(dict(stratum=[i, j], **row))
            break
        else:
            empty.append([i, j])
    return {
        "sites": accepted,
        "empty_strata": empty,
        "rejections_before_acceptance": rejected,
    }


def correlation(a, b):
    value = ncc(a, b)
    return None if value is None else round(value, 8)


def measure(prev, row):
    origin = row["origin_rc"]
    path = LAYERS + "2/0/" + "/".join(str(i // 128) for i in origin)
    raw = fetch(path)
    stacks = {"pooled": pooled(raw)}
    layers = {}
    used = set()
    for m, (xyz, xy, patch) in windows(prev, origin):
        vol = REG["old_id" if m == "previous" else "new_id"]
        used.update(actual_chunks(xyz))
        if m in PLATES:
            used.update(actual_chunks(xy))
        if not used <= set(map(tuple, row["footprint_zyx"])):
            raise ValueError("Unplanned CT read")
        stacks[m] = render(vol, xyz)
        if m in PLATES:
            layers[m + "_xy"] = render(vol, xy)
            layers[m + "_center"] = xy[RADIUS, RADIUS]
            layers[m + "_controls"] = patch
    if sorted(map(list, used)) != row["footprint_zyx"]:
        raise ValueError("Wrong footprint")
    for m, a in stacks.items():
        layers[m + "_surface"] = np.rint(a[9:12].mean(0)).astype("u1")
    record = {
        "origin_rc": origin,
        "source_sha256": digest(np.frombuffer(raw, dtype="u1")),
        "stacks": {m: digest(a) for m, a in stacks.items()},
        "ncc": {
            ref: {m: correlation(stacks[ref], stacks[m]) for m in VIEWS}
            for ref in ["pooled", "previous"]
        },
        "reverse": {m: correlation(stacks["pooled"], stacks[m][::-1]) for m in METHODS},
        "nonzero": {m: int(np.count_nonzero(a)) for m, a in stacks.items()},
    }
    return record, layers


def summarize(records):
    summary = {}
    for ref in ["pooled", "previous"]:
        base = [r["ncc"][ref]["unchanged"] for r in records]
        summary[ref] = {}
        for m in VIEWS:
            xs = [r["ncc"][ref][m] for r in records]
            val = [v for v in xs if v is not None]
            paired = [
                (v, b)
                for v, b in zip(xs, base, strict=True)
                if v is not None and b is not None
            ]
            summary[ref][m] = {
                "n": len(val),
                "missing": len(xs) - len(val),
                "p10_median_p90": np.percentile(val, [10, 50, 90]).round(6).tolist()
                if val
                else None,
                "comparable": len(paired),
                "higher": sum(v > b for v, b in paired),
                "lower": sum(v < b for v, b in paired),
            }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--measure", type=Path, help="New output archive for the survey plates"
    )
    p.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    args = p.parse_args()
    prev = geometry()
    validation = plan(prev)
    lock_or_compare(ROOT / "plan.json", validation)
    survey = select(prev, validation)
    rows = survey["sites"]
    lock_or_compare(ROOT / "survey.json", survey)
    print(
        len(rows),
        "sites",
        sum(len(r["footprint_zyx"]) for r in rows),
        "chunk positions",
        survey["rejections_before_acceptance"],
        flush=True,
    )
    if args.measure is None:
        return
    if args.measure.exists():
        p.error("Choose a new output path")
    records = []
    layers = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row, (rec, images) in zip(
            rows, pool.map(lambda r: measure(prev, r), rows), strict=True
        ):
            records.append(rec)
            layers.append(images)
            print(len(records), row["origin_rc"], flush=True)
    # Crops of control grids differ in shape. Pad only their unused trailing edges.
    output = {"origin_rc": np.asarray([r["origin_rc"] for r in rows], dtype=np.int32)}
    for key in layers[0]:

        def size(a):
            if a.ndim == 3:
                return np.pad(
                    a,
                    ((0, 28 - len(a)), (0, 28 - a.shape[1]), (0, 0)),
                    constant_values=-1,
                )
            return a

        output[key] = np.stack([size(r[key]) for r in layers])
    result = {
        "sites": records,
        "summary": summarize(records),
        "arrays": {k: digest(v) for k, v in output.items()},
    }
    lock_or_compare(ROOT / "survey-results.json", result)
    with args.measure.open("xb") as f:
        np.savez_compressed(f, **output)
    print(result["summary"])


if __name__ == "__main__":
    main()
