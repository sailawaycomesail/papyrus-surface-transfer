"""Render paired native-resolution CT on matched patches of public TIFXYZ surfaces."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ct import Volume, catalog
from mesh import CACHE, RESULTS, load_grid, read_registration, save_grid, valid_mask
from PIL import Image
from probes import ncc
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from selection import choose, predictors
from transfer import move

OUT = RESULTS / "demo"
SAMPLES = ("PHerc0139", "PHerc0814", "PHerc0009B")
METHODS = ("source", "unchanged", "axial", "affine", "smooth")
VIEWS = ("surface", "row", "column", "xy")
CELLS = 24
STEP = 20
SIZE = CELLS * STEP + 1
HALF = SIZE // 2
DEPTH = 48


def json_out(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def nearest_complete(mask, center, cells=CELLS):
    """Select in UV only, before sampling CT. Resolve squared-distance ties row first."""
    if cells < 2 or cells % 2:
        raise ValueError("Expected a positive even number of cells")
    eligible = minimum_filter(mask.astype(np.uint8), cells + 1, mode="constant", cval=0)
    rc = np.argwhere(eligible)
    if not len(rc):
        raise ValueError("No complete grid of requested size")
    return rc[np.argmin(np.sum((rc - center) ** 2, axis=1))]


def interpolate_grid(grid, step=STEP):
    rr, cc = np.indices(tuple((np.array(grid.shape[:2]) - 1) * step + 1)) / step
    return np.stack(
        [
            map_coordinates(g, [rr, cc], order=1)
            for g in np.moveaxis(grid.astype(float), -1, 0)
        ],
        axis=-1,
    )


def native_grid(executable, folder, window=()):
    """Read a whole grid or rasterize a region via vcr::tifxyz::Surface."""
    data = subprocess.check_output([str(executable), str(folder), *map(str, window)])
    line, raw = data.split(b"\n", 1)
    header = json.loads(line)
    shape = tuple(header["raster" if window else "shape"])
    n = int(np.prod(shape))
    if len(raw) != (12 if window else 13) * n:
        raise ValueError("Unexpected byte count from Villa")
    xyz = np.frombuffer(raw, dtype=np.float32, count=n * 3).reshape(*shape, 3)
    valid = (
        None
        if window
        else np.frombuffer(raw, np.uint8, offset=n * 12).reshape(shape).astype(bool)
    )
    return xyz, valid, header


def geometry(grid):
    """UV row direction crossed from column direction, in level-0 voxel units."""
    dy, dx = np.gradient(np.asarray(grid, dtype=float), axis=(0, 1))
    normals = np.cross(dx, dy)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or length.min() < 1e-5:
        raise ValueError("Non-finite or collapsed surface patch")
    return normals / length


def coordinates(grid):
    """The two curved sections meet at the central vertex. XY is scanner-aligned."""
    center = grid[HALF, HALF]
    normal = geometry(grid)
    offsets = np.arange(-DEPTH, DEPTH + 1)[:, None, None]
    dz, dy, dx = np.mgrid[-1:2, -120:121, -HALF : HALF + 1]
    return {
        "surface": grid[None] + np.arange(-1, 2)[:, None, None, None] * normal,
        "row": grid[HALF] + offsets * normal[HALF],
        "column": grid[:, HALF] + offsets * normal[:, HALF],
        "xy": center + np.stack([dx, dy, dz], axis=-1),
    }


class Sampler:
    """Trilinear interpolation from exactly the 64-cubes touched by each view."""

    def __init__(self, vol, workers):
        self.vol, self.workers = vol, workers
        self.dims = (np.array(vol.shape) + 63) // 64
        self.blocks = {}
        self.digests = {}

    def get(self, points):
        xyz = np.asarray(points)
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite query point")
        p = xyz.reshape(-1, 3)[:, ::-1]
        lo = np.floor(p).astype(np.int32)
        if (lo < 0).any() or (lo + 1 >= self.vol.shape).any():
            raise ValueError("Trilinear stencil is outside scan")
        frac = p - lo
        # Determine exact chunk coverage, including stencils crossing chunk boundaries.
        corners = tuple(product((0, 1), repeat=3))

        def ids(d):
            z, y, x = ((lo + d) // 64).T
            return (z * self.dims[1] + y) * self.dims[2] + x

        active = sorted(set().union(*(set(np.unique(ids(d))) for d in corners)))
        missing = [k for k in active if k not in self.blocks]
        indices = [tuple(map(int, np.unravel_index(k, self.dims))) for k in missing]
        with ThreadPoolExecutor(self.workers) as pool:
            for key, idx, chunk in zip(
                missing, indices, pool.map(self.vol.chunk, indices)
            ):
                self.blocks[key] = chunk
                self.digests[",".join(map(str, idx))] = sha256(
                    chunk.tobytes()
                ).hexdigest()
        chunks = np.stack([self.blocks[k] for k in active])
        # Compact index range for the current view, not the whole scan.
        lookup = np.zeros(active[-1] - active[0] + 1, dtype=np.int32)
        lookup[np.asarray(active) - active[0]] = np.arange(len(active))
        values = np.zeros(len(lo), float)
        for d in corners:
            block = lookup[ids(d) - active[0]]
            z, y, x = ((lo + d) % 64).T
            weights = np.prod(np.where(d, frac, 1.0 - frac), axis=1)
            values += weights * chunks[block, z, y, x]
        return values.reshape(xyz.shape[:-1]).astype(np.float32)


def normal_lags(source, image):
    """Diagnostic offsets only. No score or offset modifies the transfer."""
    lags = range(-24, 25)
    ref = source[DEPTH - 16 : DEPTH + 17]
    scores = [ncc(ref, image[DEPTH - 16 + k : DEPTH + 17 + k]) for k in lags]
    if all(v is None for v in scores):
        return {"best_offset": None, "ncc": scores}
    best = max(
        (i for i, v in enumerate(scores) if v is not None),
        key=lambda i: (scores[i], -abs(lags[i])),
    )
    return {"best_offset": lags[best], "ncc": scores}


def describe(images, out):
    views = {}
    for view in VIEWS:
        data = [images[f"{view}_{method}"] for method in METHODS]
        source = data[0]
        lo, hi = np.percentile(np.stack(data), [0.5, 99.5])
        if not hi > lo:
            raise ValueError("No visible contrast across views")
        scores = {}
        for method, a in zip(METHODS, data):
            gray = np.clip(np.rint((a - lo) * 255.0 / (hi - lo)), 0, 255).astype(
                np.uint8
            )
            Image.fromarray(gray).save(out / f"{view}-{method}.png")
            item = {
                "ncc": ncc(source, a),
                "mean_ct": float(a.mean()),
                "sd_ct": float(a.std()),
            }
            if view == "surface":

                def detail(x):
                    return x - gaussian_filter(x, 3)

                item["detail_ncc"] = ncc(detail(source), detail(a))
                item["tile_ncc"] = [
                    [
                        ncc(source[r : r + 80, c : c + 80], a[r : r + 80, c : c + 80])
                        for c in range(0, 480, 80)
                    ]
                    for r in range(0, 480, 80)
                ]
            if view in ("row", "column"):
                item["offset_check"] = normal_lags(source, a)
            scores[method] = item
        views[view] = {
            "shape": list(source.shape),
            "window": [float(lo), float(hi)],
            "methods": scores,
        }
    return views


def location(sample):
    report = json.loads((RESULTS / f"mesh-probes-{sample}.json").read_text())
    probe = report["probes"][0]
    source = CACHE / sample / probe["segment"]
    old, meta = load_grid(source)
    rc = nearest_complete(valid_mask(old), probe["row_col"])
    r, c = map(int, rc - CELLS // 2)
    section = np.s_[r : r + CELLS + 1, c : c + CELLS + 1]
    return source, meta, probe, [r, c], section, old[section]


def run(sample, workers, villa, raw):
    reg = read_registration(sample)
    selected = choose(reg)["method"]
    source, meta, probe, top, section, original = location(sample)
    segment = probe["segment"]
    dst = RESULTS / "meshes" / sample / f"{segment}-on-{reg['new_id']}.tifxyz"
    affine, _ = load_grid(dst)
    maps = predictors(reg)
    methods = {
        "source": original,
        **{name: fn(original).astype(np.float32) for name, fn in maps.items()},
    }
    np.testing.assert_array_equal(methods["affine"], affine[section])
    methods["affine"] = affine[section]
    out = OUT / sample
    out.mkdir(parents=True, exist_ok=True)
    samplers = {
        k: Sampler(Volume(sample, reg[k]), workers) for k in ("old_id", "new_id")
    }
    record = {
        "sample": sample,
        "segment": segment,
        "old_id": reg["old_id"],
        "new_id": reg["new_id"],
        "pixel_size_um": catalog()[sample][reg["old_id"]]["pixel_size_um"],
        "selected": selected,
        "original_probe_rc": probe["row_col"],
        "top_left_rc": top,
        "center_rc": [v + CELLS // 2 for v in top],
        "cells": CELLS,
        "samples_per_cell": STEP,
        "geometry_reader": "vcr::tifxyz::read and Surface::resample"
        if villa
        else "tifffile and SciPy",
        "methods": {},
    }
    images = {}
    print(sample, segment, top, selected, flush=True)
    for name, controls in methods.items():
        if not valid_mask(controls).all():
            raise ValueError("Missing control within region")
        grid = interpolate_grid(controls)
        audit = {"center_xyz": controls[CELLS // 2, CELLS // 2].tolist()}
        if villa:
            # Source, unchanged and affine use the full on-disk TIFXYZ files.
            # Serialize the full alternative grids separately for the native reader.
            with TemporaryDirectory() as temp:
                if name in ("source", "unchanged", "affine"):
                    path = dst if name == "affine" else source
                    r, c = top
                else:
                    path = Path(temp) / f"{segment}-{name}.tifxyz"
                    mapped, info = move(load_grid(source)[0], reg, maps[name])
                    np.testing.assert_array_equal(mapped[section], controls)
                    save_grid(path, mapped, meta, info)
                    r, c = top
                native, _, _ = native_grid(villa, path, (r, c, CELLS, STEP))
            diff = np.linalg.norm(grid - native, axis=-1)
            audit["max_raster_gap_voxels"] = float(diff.max())
            if not (diff < 0.005).all():
                raise ValueError(
                    f"Villa raster mismatch {sample}, {name}: {diff.max()}"
                )
            grid = native.astype(float)
        if name == "source":
            record["surface_span_voxels"] = [
                float(np.linalg.norm(np.diff(axis, axis=0), axis=1).sum())
                for axis in (grid[HALF], grid[:, HALF])
            ]
        record["methods"][name] = audit
        sampler = samplers["old_id" if name == "source" else "new_id"]
        for view, coords in coordinates(grid).items():
            a = sampler.get(coords)
            images[f"{view}_{name}"] = a.mean(axis=0) if a.ndim == 3 else a
        print(" ", name, len(sampler.blocks), "blocks", flush=True)
    if raw:
        raw.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw / f"{sample}.npz", **images)
    record["views"] = describe(images, out)
    record["n_read_chunks"] = {k: len(s.blocks) for k, s in samplers.items()}
    json_out(
        out / "decoded-sha256.json",
        {reg[k]: dict(sorted(s.digests.items())) for k, s in samplers.items()},
    )
    json_out(out / "metrics.json", record)
    print(
        sample,
        {
            v: [
                round(m["ncc"], 4) if m["ncc"] is not None else None
                for m in record["views"][v]["methods"].values()
            ]
            for v in VIEWS
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=SAMPLES)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    parser.add_argument(
        "--villa", type=Path, help="Optional compiled demo-villa reader bridge"
    )
    parser.add_argument(
        "--raw", type=Path, help="Optional directory for float32 arrays"
    )
    args = parser.parse_args()
    for sample in [args.sample] if args.sample else SAMPLES:
        run(
            sample, args.workers, args.villa.resolve() if args.villa else None, args.raw
        )
