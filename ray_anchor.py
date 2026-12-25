"""Check March CT at the original PHerc0814 level-zero layer addresses.

This independent path uses the study's source grid and low-level CT decoder.
No rescaling of the reference, smoothing of normals or image fitting is done.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from unittest.mock import patch

import numpy as np

import ct
from pitch_check import blocks, frame, pearson
from pitch_patch import ROOT as PRIOR
from pitch_patch import SOURCES_SHA, pinned
from ray_fine import HEADER_SHA, SHAPE, VOLUME, fine_grid, open_march
from ray_plan import CONTROL, ROOT, fine_keys, read, require
from reader_oracle import cached, quantize, sha, trilinear

DEPTHS = range(-10, 11)
TILE = (109, 128, 128)


def _address(key, row):
    """Convert the registered canvas origin to original level-zero layer pixels."""
    start = row["origin_rc"]
    require(
        len(start) == 2
        and all(type(v) is int and v >= 0 and v % 128 == 32 for v in start),
        "Unexpected registered layer origin",
    )
    factor = 4 if key == CONTROL else 1
    require(
        row["layers"] == fine_keys(key, start) and len(row["layers"]) == factor,
        "Unexpected layer keys or tile order",
    )
    return [factor * v for v in start], 64 * factor


def _layers(src, shape, origin, side, tiles):
    """Validate the pinned Zarr layout before interpreting uncompressed bytes."""
    folder = src["fine_layers"]
    meta = {}
    for suffix in (".zattrs", "0/.zarray"):
        key = folder + suffix
        raw = ct.fetch(key)
        require(sha256(raw).hexdigest() == src["pins"][key], "Layer metadata changed")
        meta[suffix] = json.loads(raw)
    attrs, spec = meta[".zattrs"], meta["0/.zarray"]
    rows, cols = (20 * v for v in shape)
    require(
        attrs["canvas_size"] == [cols, rows]
        and attrs["num_slices"] == 109
        and attrs["slice_step"] == 1
        and spec["zarr_format"] == 2
        and spec["chunks"] == list(TILE)
        and spec["shape"] == [109, rows, cols]
        and spec["dtype"] == "|u1"
        and spec["compressor"] is None
        and spec["filters"] is None
        and spec["order"] == "C"
        and spec["dimension_separator"] == "/"
        and origin[0] + side <= rows
        and origin[1] + side <= cols,
        "Unexpected layer layout or extent",
    )
    pieces, hashes = [], {}
    for key in tiles:
        raw = ct.fetch(key)
        require(len(raw) == 109 * 128**2, "Truncated or oversized layer tile")
        hashes[key] = sha256(raw).hexdigest()
        pieces.append(np.frombuffer(raw, np.uint8).reshape(TILE)[44:65])
    if side == 64:
        original = pieces[0][:, 32:96, 32:96].copy()
    else:
        original = np.block([pieces[:2], pieces[2:]])
    require(original.shape == (21, side, side), "Unexpected reference shape")
    return original, hashes


def _geometry(grid, origin, side, vertices):
    """At global centers, take tangents one original raster pixel either side."""
    axes = [(v + np.arange(-1, side + 1) + 0.5) * 0.05 for v in origin]
    lo, hi = vertices
    for a, l, h in zip(axes, lo, hi, strict=True):
        require(
            l <= np.floor(a[0]) and np.floor(a[-1]) + 1 <= h,
            "Outside planned control rectangle",
        )
    p, n = frame(grid, axes)
    return p[1:-1, 1:-1].copy(), n[1:-1, 1:-1].copy()


def _stencils(p, n, box):
    """Verify the entire closed chunk footprint before any volume access."""
    lo, hi = (np.asarray(v) for v in box)
    require(
        lo.shape == hi.shape == (3,)
        and lo.dtype.kind in "iu"
        and hi.dtype.kind in "iu"
        and (lo >= 0).all()
        and (hi >= lo).all()
        and (hi * 64 < SHAPE).all(),
        "Invalid chunk box",
    )
    keys = set()
    for d in DEPTHS:
        xyz = np.floor(p + d * n)
        require(
            (xyz >= 0).all() and (xyz + 1 < SHAPE[::-1]).all(),
            "Trilinear stencil outside March CT",
        )
        keys.update(blocks(xyz, xyz + 1))
    k = np.asarray(sorted(keys), dtype=int)
    require((k >= lo).all() and (k <= hi).all(), "Outside planned March chunk box")
    return [tuple(map(int, v)) for v in k]


def _direct(p, n, keys, workers):
    """Stitch only the required chunks and apply separable trilinear interpolation."""
    volume = open_march()
    base = np.min(keys, axis=0)
    extent = (np.max(keys, axis=0) - base + 1) * 64
    data = np.zeros(tuple(extent), dtype=np.uint8)
    hashes = {}
    with ThreadPoolExecutor(workers) as pool:
        for key, chunk in zip(keys, pool.map(volume.chunk, keys), strict=True):
            require(
                chunk.shape == (64,) * 3 and chunk.dtype == np.uint8,
                "Invalid March chunk",
            )
            hashes[",".join(map(str, key))] = sha(chunk)
            start = (np.array(key) - base) * 64
            data[tuple(slice(v, v + 64) for v in start)] = chunk
    stack = np.stack(
        [quantize(trilinear(data, p + d * n - base[::-1] * 64)) for d in DEPTHS]
    )
    return stack, hashes


def run(key, row, *, fetch=False, workers=2):
    """Return original and direct uint8 stacks and a JSON-ready provenance receipt."""
    require(type(fetch) is bool, "Fetch must be boolean")
    require(type(workers) is int and 1 <= workers <= 4, "Choose 1 to 4 workers")
    require(row == read(ROOT / "plan.json")["fine"][key], "Unexpected anchor plan")
    origin, side = _address(key, row)
    src = pinned(PRIOR / "sources.json", SOURCES_SHA)[key]
    with nullcontext() if fetch else patch.object(ct, "fetch", cached):
        grid, folder, mesh_hashes = fine_grid(key, fetch)
        p, n = _geometry(grid, origin, side, row["vertices_rc"])
        keys = _stencils(p, n, row["chunks_zyx"])
        original, layers = _layers(src, grid.shape[:2], origin, side, row["layers"])
        direct, chunks = _direct(p, n, keys, workers)
    receipt = {
        "segment": key,
        "volume": VOLUME,
        "volume_metadata_sha256": HEADER_SHA,
        "source_grid": folder,
        "source_files_sha256": mesh_hashes,
        "pitch_sources_sha256": SOURCES_SHA,
        "origin_rc": row["origin_rc"],
        "level0_origin_rc": origin,
        "shape_zyx": list(original.shape),
        "depth_voxels": list(DEPTHS),
        "layers": layers,
        "chunks": chunks,
        "arrays": {"original": sha(original), "direct": sha(direct)},
        "metrics": {
            "r": pearson(original, direct),
            "mae": round(float(np.abs(original.astype(np.int16) - direct).mean()), 9),
            "r_depth_reversed": pearson(original, direct[::-1]),
        },
    }
    return original, direct, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    plan = read(ROOT / "plan.json")["fine"]
    parser.add_argument("segment", choices=sorted(plan))
    parser.add_argument("--fetch", action="store_true", help="Download missing objects")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    try:
        _, _, receipt = run(
            args.segment, plan[args.segment], fetch=args.fetch, workers=args.workers
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
