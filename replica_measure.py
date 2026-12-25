"""Render the two prespecified PHerc0814 panels without loading any ink classes."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cross_predict import VIEWS
from cross_render import pooled
from cross_surface import DEPTH, METHODS
from cross_survey import PLATES, correlation, summarize
from ct import fetch
from ink import digest
from ink_split import actual_chunks, lock_or_compare, read
from mesh import valid_mask
from pooled_grid import lattice, patch, points, sample_xyz, volume
from replica_geometry import LAYERS, ROOT, SAMPLE
from replica_plan import REG, mapped, previous, windows
from replica_survey import build


def archive_crop(p, size):
    r, c = p
    a = np.empty((21, size, size), np.uint8)
    pins = {}
    for i in range(r // 128, (r + size - 1) // 128 + 1):
        for j in range(c // 128, (c + size - 1) // 128 + 1):
            key = LAYERS + f"2/0/{i}/{j}"
            raw = fetch(key)
            pins[key] = hashlib.sha256(raw).hexdigest()
            x = pooled(raw)
            u = max(r, i * 128)
            v = max(c, j * 128)
            h = min(r + size, (i + 1) * 128) - u
            w = min(c + size, (j + 1) * 128) - v
            a[:, u - r : u - r + h, v - c : v - c + w] = x[
                :, u - i * 128 : u - i * 128 + h, v - j * 128 : v - j * 128 + w
            ]
    return a, pins


def survey_windows(prev, p, size):
    q, off = patch(prev, p, (size, size))
    radius = size // 2
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    for m in METHODS:
        t = mapped(q, m)
        center, n, ok = lattice(t, off, (size, size))
        if not ok.all() or not valid_mask(t).all():
            raise ValueError("Incomplete survey")
        xy = None
        if m in PLATES:
            xy = center[radius, radius] + np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
        yield m, points(center, n, ok, DEPTH), ok, xy, t


def measure(prev, row, size, validation):
    p = row["origin_rc"]
    frames = windows(prev, p, False) if validation else survey_windows(prev, p, size)
    actual = set()
    allowed = set(map(tuple, row["footprint_zyx"]))
    arrays = {}
    for m, xyz, ok, xy, t in frames:
        actual.update(actual_chunks(xyz))
        if xy is not None:
            actual.update(actual_chunks(xy))
        if not actual <= allowed:
            raise ValueError("Unplanned scan read")
        vol = volume(SAMPLE, REG["old_id" if m == "previous" else "new_id"])
        arrays[m] = sample_xyz(vol, xyz, ok)
        if xy is not None:
            arrays[m + "_xy"] = sample_xyz(
                vol, xy.reshape(1, -1, 3), np.ones(xy.shape[:2], bool)
            )[0]
            arrays[m + "_center"] = xy[size // 2, size // 2]
            n = size // 5 + 3
            arrays[m + "_grid"] = np.pad(
                t, ((0, n - len(t)), (0, n - t.shape[1]), (0, 0)), constant_values=-1
            )
    if validation and (actual != allowed or digest(ok) != row["support_hash"]):
        raise ValueError("Changed support or measurement")
    arrays["support"] = ok
    reference, pins = archive_crop(p, size)
    reference[:, ~ok] = 0
    arrays["pooled"] = reference
    return arrays, pins, sorted(map(list, actual))


def stats(data):
    sites = []
    for i, p in enumerate(data["origin_rc"]):
        ok = data["support"][i]
        a = {m: data[m][i][:, ok] for m in VIEWS}
        sites.append(
            {
                "origin_rc": p.tolist(),
                "supported": int(ok.sum()),
                "ncc": {
                    ref: {m: correlation(a[ref], a[m]) for m in VIEWS}
                    for ref in ("previous", "pooled")
                },
                "reversed": {m: correlation(a["pooled"], a[m][::-1]) for m in METHODS},
            }
        )
    return {"sites": sites, "summary": summarize(sites)}


def render(panel, destination, workers):
    validation = panel == "validation"
    prev = previous()
    if digest(prev) != read(ROOT / "grid.json")["previous_xyz"]:
        raise ValueError("Changed historical lattice")
    if validation:
        size = 128
        rows = read(ROOT / "plan.json")["validation"]
    else:
        plan = build(prev)
        if plan != read(ROOT / "survey.json"):
            raise ValueError("Selection differs")
        size = plan["side"]
        rows = plan["sites"]
    runs = []
    sources = {}
    locations = []
    with ThreadPoolExecutor(workers) as pool:
        for r, (arrays, pins, used) in zip(
            rows,
            pool.map(lambda row: measure(prev, row, size, validation), rows),
            strict=True,
        ):
            if any(k in sources and sources[k] != v for k, v in pins.items()):
                raise ValueError("Changed archived layer")
            sources.update(pins)
            runs.append(arrays)
            locations.append(used)
            print(panel, len(runs), r["origin_rc"], flush=True)
    data = {k: np.stack([a[k] for a in runs]) for k in runs[0]}
    data["origin_rc"] = np.array([r["origin_rc"] for r in rows], np.int32)
    report = {
        **stats(data),
        "arrays": {m: digest(a) for m, a in data.items()},
        "layers": sources,
        "positions": locations,
    }
    lock_or_compare(
        ROOT / ("survey-ct.json" if panel == "survey" else "validation.json"), report
    )
    with destination.open("xb") as fp:
        np.savez_compressed(fp, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["validation", "survey"])
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    a = p.parse_args()
    if a.output.exists():
        p.error("Use a new output path")
    render(a.panel, a.output, a.workers)
