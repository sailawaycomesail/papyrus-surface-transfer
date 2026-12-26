# SPDX-License-Identifier: MIT
"""Create the offline follow-up viewer, including the native XY planes at each site."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from local_ct import volume
from local_eval import match
from local_source import SAMPLES, digest
from locator_view import lines
from shift_measure import METHODS, neighborhood, read, transfer
from shift_replay import document


def section(data, start, grid, methods, z):
    """Native, unresampled plane. Overlays may be clipped by the 64 × 64 frame."""
    if not start[0] <= z < start[0] + len(data):
        raise ValueError("Slice outside window")
    pixels = data[z - start[0]]
    traces = {}
    for key in methods:
        local = grid[key].astype(float) - start[::-1]
        traces[key] = [[u[2:] for u in line] for line in lines(local, z - start[0])]
    return {
        "z": int(z),
        "pixels": base64.b64encode(pixels.tobytes()).decode("ascii"),
        "traces": traces,
    }


def render_site(sample, site, ev, a, b):
    row = site["row"]
    if (
        digest(a.tobytes()) != ev["peak"]["src_sha256"]
        or digest(b.tobytes()) != ev["peak"]["dest_sha256"]
    ):
        raise ValueError("Wrong CT window")
    start = np.asarray(row["ijk"]) * 64
    g = neighborhood(sample, row)
    grids = {k: transfer(sample, k, g).astype("f4") for k in METHODS}
    grids["source"] = g
    centers = {k: v[1, 1].tolist() for k, v in grids.items()}
    z, zt = (round(centers[k][2]) for k in ("source", "profile"))
    m = match(row, ev["peak"])
    return {
        "i": site["index"],
        "rc": row["rc"],
        "seg": row["segment"],
        "group": row["group"],
        "origin": start[::-1].tolist(),
        "centers": centers,
        "source": section(a, start, grids, ["source"], z),
        "target": section(b, start - [64, 0, 0], grids, METHODS, zt),
        "ncc": m.get("peak_ncc"),
        "error": site["error"],
        "cube": site["cube"],
        "sheet": site["sheet"],
        "issues": site["issues"],
        "panels": ev["panels"],
    }


def build(cache):
    evidence, sites, pins = map(document, ("evidence", "sites", "payloads"))
    out = {}
    for s in SAMPLES:
        old, new = [volume(s, k, cache, pins=pins) for k in ("old", "new")]
        out[s] = [
            render_site(s, r, e, *read(r["row"], old, new))
            for r, e in zip(sites[s], evidence[s], strict=True)
        ]
    raw = json.dumps(out, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = (
        Path(__file__).with_name("shift_view.html.in").read_text(encoding="utf-8")
    )
    if template.count("__SITES__") != 1:
        raise ValueError("Invalid template")
    return template.replace("__SITES__", raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache", type=Path, required=True, help="completed shift_replay.py cache"
    )
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(build(args.cache))
