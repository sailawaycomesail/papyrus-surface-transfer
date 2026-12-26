# SPDX-License-Identifier: MIT
"""Assemble an editable local field from a published grid and level-zero CT."""

from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
import itertools

import numpy as np
import tifffile
import ct
from expand_measure import extra_catalog
from inspect_surface import get_grid, OPEN
from selected_support import BUNDLES, REQUIRED

SAMPLES = ("PHerc0009B", "PHerc0139", "PHerc0211", "PHerc0814", "PHerc1447")
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/projects"


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def write_doc(path, d):
    path.write_text(
        json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read(p):
    return json.loads(p.read_bytes())


def checksum(b):
    return sha256(b).hexdigest()


def source(sample, segment, center, radius):
    check(
        type(radius) is int and 2 <= radius <= 12,
        "Choose a radius from two to twelve cells",
    )
    info, grid, flags, codes = get_grid(sample, segment, cells=radius * 2, at=center)
    p = info["patch"]
    check(
        p and (center is None or p["start_rc"] == [v - radius for v in center]),
        "No complete patch at this address",
    )
    r, c = p["start_rc"]
    u, v = p["stop_rc_exclusive"]
    check(
        (flags[r:u, c:v] == REQUIRED).all()
        and (codes[r : u - 1, c : v - 1] == OPEN).all(),
        "Incomplete support",
    )
    points = grid[r:u, c:v].copy()
    lo = np.floor(points.min((0, 1))).astype(int) - 24
    hi = np.ceil(points.max((0, 1))).astype(int) + 25
    # Expand symmetrically to multiples of 16 for storage.
    size = ((hi - lo + 15) // 16) * 16
    lo -= (size - (hi - lo)) // 2
    check(
        (lo >= 0).all() and int(size.max()) <= 640 and np.prod(size) <= 64 * 1024**2,
        "Field too large or outside the volume",
    )
    offset = lo.astype("f4")
    local = points - offset
    check(np.array_equal(points, local + offset), "Inexact coordinate translation")
    return info, grid, local, lo, size[::-1]


def roster():
    items = read(BUNDLES.parent / "inspection" / "index.json")["rows"]
    picks = {}
    for row in items:
        if row["center_rc"] is not None and row["sample"] not in picks:
            picks[row["sample"]] = (row["segment"], row["center_rc"])
    check(set(picks) == set(SAMPLES), "Expected five released examples")
    return picks


def address(sample, volume):
    with extra_catalog():
        path = ct.catalog()[sample][volume]["path"]
    m = re.match(r"^(PHerc[0-9]+B?)/volumes/(\d+)-(\d+\.\d+)um-", path)
    check(m and m[1] == sample and m[2] == volume, "Unknown CT pitch")
    return path, float(m[3])


def acquire(sample, target, origin, shape, cache, fetch):
    def offline(key, byte_range=None, *, sparse=False):
        name = key if byte_range is None else key + "." + byte_range
        path = cache / name
        if not path.is_file() and not fetch:
            raise FileNotFoundError(
                "Supply a populated cache or opt in with --fetch: " + name
            )
        b = original(key, byte_range, sparse=sparse)
        check(len(b) > 0, "Missing source object in proposed field")
        return b

    original = ct.fetch
    with (
        patch.object(ct, "CACHE", cache),
        patch.object(ct, "fetch", offline),
        extra_catalog(),
    ):
        volume = ct.Volume(sample, target)
        return volume.box(origin[::-1], shape)


def write_volume(a, path, vid, pitch):
    path.mkdir()
    z, y, x = a.shape
    write_doc(
        path / "meta.json",
        {
            "type": "vol",
            "format": "zarr",
            "name": vid,
            "uuid": vid,
            "voxelsize": pitch,
            "width": x,
            "height": y,
            "slices": z,
            "min": 0,
            "max": 255,
        },
    )
    write_doc(
        path / ".zarray",
        {
            "zarr_format": 2,
            "shape": list(a.shape),
            "chunks": [64] * 3,
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
        },
    )
    write_doc(path / ".zattrs", {"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    for idx in itertools.product(*(range((n + 63) // 64) for n in a.shape)):
        region = a[tuple(slice(i * 64, i * 64 + 64) for i in idx)]
        block = np.zeros((64,) * 3, "u1")
        block[tuple(slice(n) for n in region.shape)] = region
        (path / ".".join(map(str, idx))).write_bytes(block.tobytes())


def grid_files(folder, points, scale, uid):
    folder.mkdir()
    for i, k in enumerate("xyz"):
        tifffile.imwrite(
            folder / (k + ".tif"), points[..., i].copy(), metadata=None, software=False
        )
    write_doc(
        folder / "meta.json",
        {
            "format": "tifxyz",
            "type": "seg",
            "uuid": uid,
            "scale": scale,
            "bbox": [points.min((0, 1)).tolist(), points.max((0, 1)).tolist()],
        },
    )


def files(folder):
    return {p.name: checksum(p.read_bytes()) for p in sorted(folder.iterdir())}


def build(sample, segment, center, radius, out, cache, fetch):
    check(not out.exists() and not out.is_symlink(), "Choose a new directory")
    info, grid, local, origin, shape = source(sample, segment, center, radius)
    target = info["target"]
    path, pitch = address(sample, target)
    volume = acquire(sample, target, origin, shape, cache, fetch)
    digest = checksum(volume.tobytes())
    start = info["patch"]["start_rc"]
    identity = (
        f"{sample}-{target}-{segment}-r{start[0]}-c{start[1]}-{radius}-{digest[:12]}"
    )
    vid = "field-" + identity
    uid = "local-" + identity
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "working"
        root.mkdir()
        loc = root / "local.tifxyz"
        parent = root / "parent.tifxyz"
        parent.mkdir()
        entry = next(
            g
            for g in read(BUNDLES / (sample + ".json"))["grids"]
            if g["directory"] == info["directory"]
        )
        with ZipFile(BUNDLES / info["archive"]) as archive:
            for name in ["x.tif", "y.tif", "z.tif", "meta.json"]:
                blob = archive.read(info["directory"] + "/" + name)
                check(checksum(blob) == entry["sha256"][name], "Changed parent grid")
                (parent / name).write_bytes(blob)
        grid_files(loc, local, info["scale"], uid)
        write_volume(volume, root / "ct.zarr", vid, pitch)
        manifest = {
            "format": "villa-field-1",
            "sample": sample,
            "target": target,
            "segment": segment,
            "source_url": ct.BASE + path,
            "level": 0,
            "origin_xyz": origin.tolist(),
            "shape_zyx": shape.tolist(),
            "voxel_um": pitch,
            "ct_sha256": digest,
            "parent_directory": info["directory"],
            "parent_files": files(parent),
            "parent_shape_rc": list(grid.shape[:2]),
            "local_files": files(loc),
            "local_shape_rc": list(local.shape[:2]),
            "grid_origin_rc": start,
            "center_rc": [v + radius for v in start],
            "scale": info["scale"],
            "volume": vid,
            "surface": uid,
            "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md.",
        }
        write_doc(root / "field.json", manifest)
        root.rename(out)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", choices=SAMPLES)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--fetch", action="store_true", help="Download missing public CT ranges"
    )
    p.add_argument("--segment")
    p.add_argument("--center", type=int, nargs=2, metavar=("ROW", "COLUMN"))
    p.add_argument("--radius", type=int, default=4)
    a = p.parse_args()
    if a.center is not None and not a.segment:
        p.error("Give a segment for custom coordinates")
    segment, center = (a.segment, a.center) if a.segment else roster()[a.sample]
    report = build(a.sample, segment, center, a.radius, a.output, a.cache, a.fetch)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
