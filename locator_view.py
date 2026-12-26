# SPDX-License-Identifier: MIT
"""Build an offline control locator with paired surface and XY sections, from cached CT."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from field_locator import RESULTS, centers, choose, extent, get_grid
from field_project import acquire, check, checksum, read
from field_starter import ARCHIVE, PIN

HERE = Path(__file__).resolve().parent
STEP = 24


def surface(points, step=STEP):
    """Piecewise planar control interpolation, splitting each cell on the NW–SE diagonal."""
    y, x = (
        np.mgrid[: (len(points) - 1) * step + 1, : (points.shape[1] - 1) * step + 1]
        / step
    )
    r = np.minimum(y.astype(int), len(points) - 2)
    c = np.minimum(x.astype(int), points.shape[1] - 2)
    a, b = (y - r)[..., None], (x - c)[..., None]
    return (
        points[r, c] * (1 - np.maximum(a, b))
        + points[r + 1, c] * np.maximum(a - b, 0)
        + points[r, c + 1] * np.maximum(b - a, 0)
        + points[r + 1, c + 1] * np.minimum(a, b)
    )


def lines(points, z):
    """Intersect the exact same triangles with the center XY plane. No extrapolation."""
    segments = []
    for r, c in np.ndindex(len(points) - 1, points.shape[1] - 1):
        for mid in [(r + 1, c), (r, c + 1)]:
            triangle = [(r, c), mid, (r + 1, c + 1)]
            hits = []
            for i, p in enumerate(triangle):
                q = triangle[i - 1]
                a, b = points[p], points[q]
                if (a[2] < z) == (b[2] < z):
                    continue
                t = (z - a[2]) / (b[2] - a[2])
                rc = np.array(p) * (1 - t) + np.array(q) * t
                xy = a[:2] * (1 - t) + b[:2] * t
                hits.append([*rc[::-1], *xy])
            if len(hits) == 2 and not np.array_equal(hits[0], hits[1]):
                segments.append(np.round(hits, 4).tolist())
    return segments


def encode(data):
    return base64.b64encode(data).decode("ascii")


def image(a):
    # Contrast is for inspection only. No resampling in XY and no sharpening.
    lo, hi = np.percentile(a, [1, 99])
    check(hi > lo, "No usable contrast")
    pixels = np.clip(np.rint((a.astype(float) - lo) * 255 / (hi - lo)), 0, 255).astype(
        "u1"
    )
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG", compress_level=9)
    return {
        "png": encode(buf.getvalue()),
        "window": np.round([lo, hi], 2).tolist(),
        "shape": list(a.shape),
    }


def preview(row, xyz, cache):
    k, r, c = row["pick"]
    origin = np.array(row["origin_xyz"])
    ct = acquire(
        row["sample"], row["target"], origin, np.array(row["shape_zyx"]), cache, False
    )
    check(checksum(ct.tobytes()) == row["ct_sha256"], "Wrong CT")
    points = xyz[r - k : r + k + 1, c - k : c + k + 1].astype(np.float64) - origin
    pos = surface(points)
    check(np.array_equal(pos[::STEP, ::STEP], points), "Wrong mesh endpoints")
    flattened = map_coordinates(
        ct, np.moveaxis(pos[..., ::-1], -1, 0), order=1, output=np.float64
    )
    z = int(np.rint(points[k, k, 2]))
    return {
        "pick": row["pick"],
        "query": row.get("requested_rc", [r, c]),
        "origin": origin.tolist(),
        "z": int(z + origin[2]),
        "center": np.round(points[k, k, :2], 4).tolist(),
        "trace": lines(points, z),
        "flat": image(flattened),
        "xy": image(ct[z]),
        "hash": row["ct_sha256"],
    }


def pack(a):
    """Pairs of one value and a positive, little-endian variable-length run count."""
    v = a.ravel()
    edges = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    out = bytearray()
    for value, n in zip(v[edges[:-1]].tolist(), np.diff(edges).tolist(), strict=True):
        out.append(value)
        while n >= 128:
            out.append(128 | (n & 127))
            n >>= 7
        out.append(n)
    return encode(out)


def data(cache, probes):
    check(checksum(ARCHIVE.read_bytes()) == PIN, "Starter archive changed")
    with ZipFile(ARCHIVE) as z:
        docs = [
            json.loads(z.read(n)) for n in z.namelist() if n.endswith("/field.json")
        ]
    seeds = {(d["sample"], d["segment"]): d for d in docs}
    extra = {
        (d["sample"], d["segment"]): d for d in read(RESULTS / "native.json")["cases"]
    }
    check(len(seeds) == 94 and len(extra) == 5, "Incomplete project records")
    entries = []
    for item in read(RESULTS / "requests.json")["rows"]:
        key = (item["sample"], item["segment"])
        seed = seeds[key]
        info, xyz, flags, codes = get_grid(*key, cells=8)
        lattice = centers(xyz, flags, codes, extent(info))
        pick = item["starter"]
        check(
            pick[1:] == seed["center_rc"] and pick == choose(lattice, pick[1:]),
            "Starter disagrees with placement",
        )
        examples = [preview({**seed, "pick": pick}, xyz, cache)]
        if key in extra:
            d = extra[key]
            check(
                d["choice"] == choose(lattice, d["requested_rc"]),
                "Wrong shifted example",
            )
            examples.append(preview({**d, "pick": d["choice"]}, xyz, probes))
        entries.append(
            {
                "name": key[0],
                "id": key[1],
                "volume": info["target"],
                "shape": list(flags.shape),
                "runs": pack(lattice),
                "examples": examples,
                "pitch": seed["voxel_um"],
            }
        )
    return entries


def write(output, entries):
    template = (HERE / "locator_template.html").read_text(encoding="utf-8")
    token = "/*EMBED*/null"
    check(template.count(token) == 1, "Wrong placeholder")
    text = json.dumps(entries, separators=(",", ":"), allow_nan=False)
    check("<" not in text and ">" not in text, "Invalid data")
    with output.open("x", encoding="utf-8") as f:
        f.write(template.replace(token, text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True, help="All 94 starter CT caches")
    p.add_argument(
        "--probes", type=Path, required=True, help="Five shifted request cache"
    )
    args = p.parse_args()
    write(args.output, data(args.cache, args.probes))
