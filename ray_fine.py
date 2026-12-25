"""Render a centered 256-square PHerc0814 patch in original March 2.399 µm CT."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import map_coordinates

import ct
import ray_guard
from continuous import save, write_json
from demo import Sampler
from inspect_surface import OPEN
from mesh import FILES, load_grid, save_grid
from pitch_patch import (
    CREDITS,
    PLAN_SHA,
    ROOT,
    SOURCES_SHA,
    destination,
    lattice,
    pinned,
    segments,
)
from pitch_plan import SAMPLE, digest, require
from pitch_study import Limited
from reader_oracle import cached

VOLUME = "20260309142202"
PREFIX = "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/"
HEADER_SHA = "b5ba80d6be25afdc56dfe3d032c422aa60fa4ae12bd5aec71b3005cb93cc7301"
SHAPE = (74568, 23891, 23891)
VOXEL = 2.399
SIDE = 256
FACTOR = 4
PAD = 10
HALO = PAD + 4
METHODS = ("native", "physical", "guard")


def fine_grid(segment, fetch=False):
    """Use the four original fine mesh objects only. No surface layers or CT."""
    src = pinned(ROOT / "sources.json", SOURCES_SHA)[segment]
    folder = src["fine_grid"]
    hashes = {name: src["pins"][folder + name] for name in FILES}
    cache = Path(os.environ.get("RAY_GRID_CACHE", ct.CACHE))
    with patch.object(ct, "CACHE", cache):
        for name, expected in hashes.items():
            try:
                raw = (ct.fetch if fetch else cached)(folder + name)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"Missing original March grid {segment}/{name}. Set RAY_GRID_CACHE or use --check --fetch."
                ) from exc
            require(
                sha256(raw).hexdigest() == expected,
                f"Changed March grid {segment}/{name}",
            )
        grid, header = load_grid(cache / folder)
    require(header["scale"] == [0.05, 0.05], "Unexpected original March scale")
    return grid, folder, hashes


def coordinates(origin_rc, step):
    """Global pixel centers. Compute the same operations for every overlapping crop."""
    return [
        (FACTOR * v + np.arange(-HALO, SIDE + HALO) + 0.5) * step for v in origin_rc
    ]


def interpolate(grid, codes, pair):
    lo = [int(np.floor(v[0])) for v in pair]
    hi = [int(np.floor(v[-1])) + 1 for v in pair]
    require(
        grid.shape[:2] == tuple(np.array(codes.shape) + 1), "Misaligned March lattice"
    )
    require(
        min(lo) >= 0 and (np.asarray(hi) <= codes.shape).all(),
        "Patch and 14-pixel halo must fit inside interpolable cells",
    )
    require(
        (codes[lo[0] : hi[0], lo[1] : hi[1]] == OPEN).all(),
        "Blocked atlas cell in patch or halo. Move the origin inward.",
    )
    control = grid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
    require(
        np.isfinite(control).all() and (control >= 0).all(),
        "Hole in original fine grid or halo",
    )
    idx = np.array(np.meshgrid(*pair, indexing="ij"))
    p = np.stack(
        [
            map_coordinates(
                a,
                idx,
                output=np.float64,
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
            )
            for a in np.moveaxis(grid, -1, 0)
        ],
        axis=-1,
    )
    return p, lo, hi


def tangents(extended, delta):
    """Two centered differences at a fixed dense-pixel radius, with no padding."""

    def size(offset):
        return slice(4 + offset, len(extended) - 4 + offset)

    main, a, b = size(0), size(delta), size(-delta)
    v = np.cross(
        extended[a, main] - extended[b, main], extended[main, a] - extended[main, b]
    )
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    require(
        np.isfinite(length).all() and (length > 1e-5).all(), "Degenerate March tangent"
    )
    return extended[main, main], v / length


def masks(quad_ok):
    """Keep a pixel only if all four adjacent quads, including exterior ones, pass."""
    q = np.asarray(quad_ok)
    require(
        q.dtype == np.bool_ and q.shape == (SIDE + 2 * PAD - 1,) * 2,
        "Wrong extended quad mask",
    )
    ring = q[PAD - 1 : -PAD + 1, PAD - 1 : -PAD + 1]
    valid = ring[:-1, :-1] & ring[1:, :-1] & ring[:-1, 1:] & ring[1:, 1:]
    require(
        valid.any(),
        "No valid rays remain. Try a smaller depth radius or another origin.",
    )
    return ring[1:-1, 1:-1].copy(), valid


def footprint(p, n, valid, depths):
    """Count exact trilinear chunk positions without opening any scan metadata."""
    for d in (depths[0], depths[-1]):
        q = p + d * n
        require(
            (q >= 0).all() and (q < np.asarray(SHAPE[::-1]) - 1).all(),
            "Depth interval leaves the March scan",
        )
    locations = set()
    dims = (np.array(SHAPE) + 63) // 64
    a, b = p[valid], n[valid]
    for d in depths:
        lo = np.floor(a + d * b).astype(np.int32)
        for offset in product((0, 1), repeat=3):
            block = (lo + np.array(offset, dtype=np.int32)) // 64
            ids = np.ravel_multi_index(block.T[::-1], dims)
            locations.update(np.unique(ids))
    return [list(map(int, np.unravel_index(i, dims))) for i in sorted(locations)]


def geometry(segment, origin_rc, *, method="guard", radius=10, fetch=False):
    """Return metadata, float64 P and N, certified interior quads and valid pixels."""
    table = segments()
    require(segment in table, "Unknown March segment. Use --list.")
    require(method in METHODS, "Choose native, physical or guard")
    require(
        type(radius) is int and 1 <= radius <= 54,
        "Use an integer radius from 1 through 54",
    )
    require(
        len(origin_rc) == 2 and all(type(v) is int and v >= 0 for v in origin_rc),
        "Use two nonnegative integer canvas coordinates",
    )
    row = table[segment]
    _, _, codes, canvas = lattice(segment, row)
    require(
        all(v + SIDE // FACTOR <= w for v, w in zip(origin_rc, canvas, strict=True)),
        f"Choose a full 64-square patch in the registered {canvas} canvas",
    )
    require(ray_guard.HALO == PAD - 1, "Guard support changed")
    recipe = row["recipe"]
    step = recipe["aligned_step"] / FACTOR
    uv = coordinates(origin_rc, step)
    grid, folder, hashes = fine_grid(segment, fetch)
    extended, lo, hi = interpolate(grid, codes, uv)
    delta = 4 if method == "physical" else 1
    p, n = tangents(extended, delta)
    depths = np.arange(-radius, radius + 1, dtype=np.float64)
    extra = {}
    if method == "guard":
        corrected, quad, stats = ray_guard.guard(p, n, depths, max_move=1.0)
        shifts = radius * np.linalg.norm(corrected - n, axis=-1)
        require(
            np.max(shifts) <= 1.0 + 1e-8, "Guard exceeded the one-voxel endpoint limit"
        )
        shifts = shifts[PAD:-PAD, PAD:-PAD]
        extra = {
            "guard_extended": stats,
            "max_move_voxels": float(shifts.max()),
            "changed_rays": int(np.count_nonzero(shifts > 1e-10)),
        }
        n = corrected
    else:
        quad = ray_guard.certified(*ray_guard.bounds(p, n, -radius, radius))
    require(
        np.allclose(np.linalg.norm(n, axis=-1), 1, rtol=0, atol=1e-8), "Non-unit ray"
    )
    quad_ok, valid = masks(quad)
    ring = quad[PAD - 1 : -PAD + 1, PAD - 1 : -PAD + 1].copy()
    ring[1:-1, 1:-1] = True
    exterior = (np.argwhere(~ring) - 1).tolist()
    p, n = [a[PAD:-PAD, PAD:-PAD].copy() for a in (p, n)]
    meta = {
        "sample": SAMPLE,
        "segment": segment,
        "volume": VOLUME,
        "voxel_um": VOXEL,
        "volume_url": ct.BASE + PREFIX + "0/",
        "volume_metadata_sha256": HEADER_SHA,
        "shape_zyx": list(SHAPE),
        "source_grid": folder,
        "source_files_sha256": hashes,
        "pitch_plan_sha256": PLAN_SHA,
        "pitch_sources_sha256": SOURCES_SHA,
        "canvas_rc": canvas,
        "origin_rc": list(origin_rc),
        "shape_rc": [SIDE, SIDE],
        "dense_origin_rc": [FACTOR * v for v in origin_rc],
        "fine_layer_level": recipe["level"],
        "aligned_step": recipe["aligned_step"],
        "dense_step": step,
        "control_rc": "(4 * origin_rc + local_rc + 0.5) * dense_step",
        "halo_pixels": HALO,
        "cells_start_rc": lo,
        "cells_stop_rc_exclusive": hi,
        "tangent_radius_pixels": delta,
        "method": method,
        "radius": radius,
        "depth_voxels": depths.astype(int).tolist(),
        "center_plane": radius,
        "ray": "March XYZ + depth_voxels[k] * unit direction (row tangent cross column tangent before guard)",
        "valid_pixels": int(valid.sum()),
        "certified_quads": int(quad_ok.sum()),
        "failed_exterior_quads_rc": exterior,
        "geometry_sha256": {
            "xyz": digest(p.astype("<f8")),
            "normal": digest(n.astype("<f8")),
            "quad_ok": digest(quad_ok),
            "valid": digest(valid),
        },
        "chunks_zyx": footprint(p, n, valid, depths),
        **extra,
    }
    return meta, p, n, quad_ok, valid


def open_march():
    """Provide the pinned March volume to the existing VCD3D decoder."""
    require(
        sha256(ct.fetch(PREFIX + "0/zarr.json")).hexdigest() == HEADER_SHA,
        "Unexpected March CT metadata",
    )
    catalog = {SAMPLE: {VOLUME: {"path": PREFIX}}}
    with patch.object(ct, "catalog", return_value=catalog):
        v = ct.Volume(SAMPLE, VOLUME)
    require(tuple(v.shape) == SHAPE, "Unexpected March CT dimensions")
    return v


def render(segment, origin_rc, *, method="guard", radius=10, fetch=False, workers=2):
    """Return metadata, uint8 ZYX stack, unmasked P and N, quad and ray masks."""
    require(type(workers) is int and 1 <= workers <= 4, "Choose 1 to 4 workers")
    meta, p, n, quad_ok, valid = geometry(
        segment, origin_rc, method=method, radius=radius, fetch=fetch
    )
    allowed = set(map(tuple, meta["chunks_zyx"]))
    with nullcontext() if fetch else patch.object(ct, "fetch", cached):
        try:
            volume = Limited(open_march(), allowed)
            sampler = Sampler(volume, workers)
            stack = np.zeros((len(meta["depth_voxels"]), SIDE, SIDE), dtype=np.uint8)
            a, b = p[valid], n[valid]
            for plane, d in zip(stack, meta["depth_voxels"], strict=True):
                plane[valid] = np.rint(sampler.get(a + d * b)).astype(np.uint8)
        except FileNotFoundError as exc:
            if fetch:
                raise
            raise ValueError(
                f"{exc}. Set SCROLL_CACHE or explicitly allow --fetch."
            ) from exc
    require(volume.seen == allowed, "Unexpected CT coverage")
    meta["chunk_sha256_zyx"] = sampler.digests
    meta["stack_sha256"] = digest(stack)
    meta["all_zero_valid_rays"] = int((valid & ~stack.any(axis=0)).sum())
    return meta, stack, p, n, quad_ok, valid


def export(out, data):
    """Stage verified TIFFs and an independent unit-scale dense grid in a new folder."""
    out = Path(out)
    destination(out)
    meta, stack, p, n, quad_ok, valid = data
    xyz = np.where(valid[..., None], p, -1).astype("<f4")
    normal = np.where(valid[..., None], n, 0).astype("<f4")
    images = {
        "stack": (stack, "ZYX"),
        "surface": (stack[meta["center_plane"]], "YX"),
        "xyz": (xyz.transpose(2, 0, 1), "CYX"),
        "normal": (normal.transpose(2, 0, 1), "CYX"),
        "quad_ok": (quad_ok.astype("u1"), "YX"),
        "valid": (valid.astype("u1"), "YX"),
    }
    r, c = meta["origin_rc"]
    uid = f"{meta['segment']}-on-{VOLUME}-r{r}-c{c}-{meta['method']}-d{meta['radius']}"
    inside = xyz[valid]
    box = [inside.min(axis=0).tolist(), inside.max(axis=0).tolist()]
    with TemporaryDirectory(dir=out.parent) as name:
        stage = Path(name)
        spec = {k + ".tif": save(stage, k, a, axis) for k, (a, axis) in images.items()}
        folder = stage / (uid + ".tifxyz")
        save_grid(
            folder,
            xyz,
            {"type": "seg", "format": "tifxyz", "scale": [1.0, 1.0]},
            {"bbox": box},
        )
        grid_hashes = {k: sha256((folder / k).read_bytes()).hexdigest() for k in FILES}
        sidecar = {
            **meta,
            "files": spec,
            "dense_grid": folder.name,
            "dense_grid_files_sha256": grid_hashes,
            "mask": "valid=1 requires all four incident quads, including the exterior ring. Zero CT can also be a valid masked-scan value.",
            "invalid": "All CT planes and direction components zero, XYZ (-1,-1,-1).",
            "components": "Tiff pages X,Y,Z. Float32 level-0 voxel positions and unit ray directions. Use the supplied directions for depth sampling.",
            "warning": "Local orientation test only. No guarantee of global separation, signal, correct sheet or writing.",
        }
        (stage / "DATA.md").write_bytes(CREDITS.read_bytes())
        write_json(stage / "map.json", sidecar)
        destination(out)
        stage.rename(out)
    return sidecar


def list_sites():
    print(
        "March PHerc0814    canvas H×W     dense step    example origins (row,column)"
    )
    for segment, row in segments().items():
        _, _, _, (h, w) = lattice(segment, row)
        step = row["recipe"]["aligned_step"] / FACTOR
        examples = "  ".join(
            f"{s['origin_rc'][0] + 32},{s['origin_rc'][1] + 32}" for s in row["sites"]
        )
        print(f"{segment}     {h}×{w}      {step:.4f}        {examples}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("segment", nargs="?")
    parser.add_argument(
        "row", nargs="?", type=int, help="Top row in the v2.8.0 aligned canvas"
    )
    parser.add_argument(
        "column", nargs="?", type=int, help="Left column in that canvas"
    )
    parser.add_argument("out", nargs="?", type=Path, help="New output folder")
    parser.add_argument("--method", choices=METHODS, default="guard")
    parser.add_argument(
        "--radius",
        type=int,
        default=10,
        help="Symmetric depth radius 1–54 in March voxels (default 10)",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--list",
        action="store_true",
        help="List seven canvases and example addresses offline",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print geometry and planned chunks without reading CT",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--fetch",
        action="store_true",
        help="Allow retrieval of missing March grid and CT objects",
    )
    modes.add_argument(
        "--cache-only", action="store_true", help="Read cached grid and CT, no network"
    )
    a = parser.parse_args()
    try:
        if a.list:
            require(
                a.segment is None and not (a.check or a.fetch or a.cache_only),
                "Run --list alone",
            )
            list_sites()
            return
        require(a.column is not None, "Supply SEGMENT ROW COLUMN. See --list.")
        origin = (a.row, a.column)
        args = {"method": a.method, "radius": a.radius, "fetch": a.fetch}
        if a.check:
            require(a.out is None, "Omit the output folder for --check")
            print(
                json.dumps(
                    geometry(a.segment, origin, **args)[0], indent=2, allow_nan=False
                )
            )
            return
        require(
            a.out is not None and (a.fetch or a.cache_only),
            "Supply NEW_FOLDER and --cache-only or --fetch",
        )
        destination(a.out)
        m = export(a.out, render(a.segment, origin, workers=a.workers, **args))
        print(
            f"Wrote {a.out} with {len(m['depth_voxels'])} planes and {m['valid_pixels']} of {SIDE**2} valid rays. Keep valid.tif with the stack."
        )
        if m["all_zero_valid_rays"]:
            print(
                f"{m['all_zero_valid_rays']} valid rays contain zero signal throughout."
            )
    except (ValueError, KeyError, OSError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
