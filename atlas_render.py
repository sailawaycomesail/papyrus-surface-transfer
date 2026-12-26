# SPDX-License-Identifier: MIT
"""Reproduce the clipped PHerc0343 surface atlas. Network access is opt-in only."""

from __future__ import annotations

import hashlib
import json
import tempfile
from functools import lru_cache
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from local_source import ROOT as LOCAL
from local_source import checked, digest, grid
from scipy.ndimage import label, map_coordinates

RESULTS = Path(__file__).resolve().parent / "results" / "atlas"
INPUTS = "8fd467327f507854fd5e31fa45f81047bafd9c6b3ab1aefc85e6ea856d9c00be"
SAMPLES = ("PHerc0343", "PHerc0343P")
METHODS = ("source", "identity", "axial", "affine", "profile")
DEPTHS = np.arange(-6, 7, 3, dtype=float)
Q = 20


def manifest():
    return json.loads(checked(RESULTS / "inputs.json", INPUTS))


def complete(valid, *, largest):
    """All four corners are required. Components share edges, not just corners."""
    cells = np.lib.stride_tricks.sliding_window_view(valid, (2, 2)).all((2, 3))
    if largest and cells.any():
        components, _ = label(cells)
        cells = components == 1 + np.argmax(np.bincount(components.ravel())[1:])
    return cells


def geometry(sample):
    """Return full-size native grids and the exact measured complete-cell mask."""
    if sample not in SAMPLES:
        raise ValueError("Unknown sample")
    spec = manifest()["samples"][sample]
    segment = spec["segment"]
    original = grid(sample, segment)
    grids = {"source": original, "identity": original}
    archive = sample + "-local.zip"
    body = checked(LOCAL.parent / "region" / archive, spec["archives"][archive])
    target = spec["volumes"]["new"]
    with ZipFile(BytesIO(body)) as z:
        for method in METHODS[2:]:
            folder = f"input/{segment}-{method}-clipped-on-{target}.tifxyz/"
            xyz = np.stack(
                [tifffile.imread(BytesIO(z.read(folder + k + ".tif"))) for k in "xyz"],
                -1,
            )
            if (
                xyz.shape != original.shape
                or xyz.dtype != np.float32
                or not np.isfinite(xyz).all()
            ):
                raise ValueError("Invalid clipped geometry")
            grids[method] = xyz
    valid = (grids["profile"] >= 0).all(2)
    for name, points in grids.items():
        present = (points >= 0).all(2)
        if (valid & ~present).any() or (
            name in METHODS[2:] and not np.array_equal(present, valid)
        ):
            raise ValueError("Clipped grid masks disagree")
    cells = complete(valid, largest=sample == SAMPLES[1])
    if (
        cells.sum() != spec["cells"]
        or digest(cells.astype("u1").tobytes()) != spec["mask_sha256"]
    ):
        raise ValueError("Selected cells differ from the recorded footprint")
    return grids, cells


def triangles(g, mask):
    """Return NW anchor, local tangents, unit normals and areas of both triangles."""
    r, c = np.where(mask)
    a, b, d, e = [
        g[r + i, c + j].astype(float) for i, j in [(0, 0), (1, 0), (0, 1), (1, 1)]
    ]
    # Lower: a + (e-b)*u + (b-a)*v. Upper: a + (d-a)*u + (e-d)*v.
    u = np.stack([e - b, d - a], 1)
    v = np.stack([b - a, e - d], 1)
    n = np.cross(u, v)
    norm = np.linalg.norm(n, axis=-1)
    if (
        not np.isfinite(norm).all()
        or (norm <= 1e-5).any()
        or (np.einsum("ij,ij->i", n[:, 0], n[:, 1]) <= 0).any()
    ):
        raise ValueError("Degenerate cell or inconsistent orientation")
    return a, u, v, n / norm[..., None], 0.5 * norm


def points(basis, ids):
    """Map 20×20 pixel centers per cell to physical XYZ at the five offsets."""
    a, u, v, n, _ = basis
    v0, u0 = (np.indices((Q, Q), dtype=float) + 0.5) / Q
    which = (ids[:, None, None], (u0 > v0).astype(int))
    xyz = a[ids, None, None, :] + u[which] * u0[..., None] + v[which] * v0[..., None]
    return xyz[:, None] + DEPTHS[None, :, None, None, None] * n[which][:, None]


def windows(g, mask):
    """Group cells sharing a padded 64-cube window for bounded-memory replay."""
    r, c = np.where(mask)
    p = np.stack([g[r + i, c + j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))], axis=1)
    low = np.floor((p.min(1)[:, ::-1].astype(float) - 8) / 64).astype(int)
    high = np.floor((p.max(1)[:, ::-1].astype(float) + 8) / 64).astype(int)
    if (low < 0).any() or (high - low > 2).any():
        raise ValueError("Unexpected cell extent")
    groups = {}
    for i, (a, b) in enumerate(zip(low.tolist(), high.tolist(), strict=True)):
        groups.setdefault((tuple(a), tuple(b)), []).append(i)
    return groups


def addresses(groups):
    return {
        idx
        for a, b in groups
        for idx in product(*(range(i, j + 1) for i, j in zip(a, b, strict=True)))
    }


def _prepare(volume, rows, f):
    """Verify every planned decoded cube before interpolation. Keep at most one side on disk."""
    offsets = {}
    for z, y, x, nonzero, expected in rows:
        key = (z, y, x)
        cube = volume.chunk(key)
        if (
            cube.dtype != np.uint8
            or cube.shape != (64,) * 3
            or int(np.count_nonzero(cube)) != nonzero
            or digest(cube.tobytes()) != expected
        ):
            raise OSError(f"Decoded cube differs from reference at {key}")
        offsets[key] = f.tell()
        f.write(cube.tobytes())
    f.flush()

    @lru_cache(maxsize=96)
    def read(key):
        f.seek(offsets[key])
        return np.frombuffer(f.read(64**3), np.uint8).reshape((64,) * 3)

    return read


def window(read, lo, hi):
    """Fill the small dense box exactly. Omitted or missing data is not zero fill."""
    extent = tuple(b - a + 1 for a, b in zip(lo, hi, strict=True))
    if extent == (1, 1, 1):
        return read(lo)
    block = np.empty(tuple(v * 64 for v in extent), np.uint8)
    for k in np.ndindex(extent):
        box = tuple(slice(i * 64, (i + 1) * 64) for i in k)
        key = tuple(i + j for i, j in zip(lo, k, strict=True))
        block[box] = read(key)
    return block


def _raster(path, g, mask, groups, read, dims):
    """Trilinear native CT. Batches have a matching, fully authenticated stencil."""
    basis = triangles(g, mask)
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype="<f4", shape=(len(basis[0]), len(DEPTHS), Q, Q)
    )
    n = 0
    for (lo, hi), items in sorted(groups.items()):
        img = window(read, lo, hi)
        for first in range(0, len(items), 96):
            ids = np.asarray(items[first : first + 96])
            xyz = points(basis, ids)
            p = xyz[..., ::-1] - np.array(lo) * 64
            if (
                not np.isfinite(p).all()
                or (p < 0).any()
                or (p >= np.asarray(img.shape) - 1).any()
                or (xyz[..., ::-1] >= np.asarray(dims) - 1).any()
            ):
                raise ValueError("Trilinear footprint escaped the planned scan or cube")
            out[ids] = map_coordinates(
                img,
                np.moveaxis(p, -1, 0),
                order=1,
                prefilter=False,
                mode="constant",
                cval=np.nan,
                output="f4",
            )
            n += len(ids)
    if n != len(out) or not 0 <= out.min() <= out.max() <= 255:
        raise ValueError("Incomplete native raster")
    out.flush()
    del out


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1024 * 1024):
            h.update(data)
    return h.hexdigest()


def render(sample, grids, mask, readers, folder):
    """Rebuild and byte-check all five [cell,depth,row,column] float32 arrays."""
    spec = manifest()["samples"][sample]
    for side, methods in (("old", METHODS[:1]), ("new", METHODS[1:])):
        jobs = {m: windows(grids[m], mask) for m in methods}
        expected = {tuple(row[:3]) for row in spec["cubes"][side]}
        if set().union(*(addresses(groups) for groups in jobs.values())) != expected:
            raise ValueError("The rendered footprint differs from the recorded set")
        with tempfile.TemporaryFile(dir=folder) as scratch:
            read = _prepare(readers[side], spec["cubes"][side], scratch)
            for method, groups in jobs.items():
                path = folder / (method + ".npy")
                _raster(path, grids[method], mask, groups, read, readers[side].shape)
                if filehash(path) != spec["arrays"][method]:
                    raise OSError(f"Unexpected float32 CT at {sample} {method}")
                print(f"{sample} {method} verified", flush=True)
            read.cache_clear()


def build(cache, folder, *, fetch=False, all_depths=False, keep_arrays=False):
    """Make a new, independently checked atlas. Never replace a user's directory."""
    from atlas_sections import _read, anchors, footprints
    from atlas_stats import measure, pack
    from atlas_verify import images, inspect_cells, inspect_sections, probes
    from local_ct import volume

    meta = manifest()
    pins = meta["ranges"]
    scans = {}
    records = {}
    cells = {}
    files = {}
    proof = {
        "ranges": len(pins),
        "bytes": sum(n for n, _ in pins.values()),
        "samples": {},
    }
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "inputs.json").write_bytes(checked(RESULTS / "inputs.json", INPUTS))
    for s in SAMPLES:
        spec = meta["samples"][s]
        grids, mask = geometry(s)
        output = folder / s
        output.mkdir()
        readers = {
            k: volume(s, k, cache, fetch=fetch, pins=pins) for k in ("old", "new")
        }
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            arrays = output if keep_arrays else Path(tmp)
            render(s, grids, mask, readers, arrays)
            stats, detail = measure(
                s, grids, mask, arrays, output, all_depths=all_depths
            )
            selection = anchors(s, mask, stats)
            required = footprints(s, selection)
            if any(
                [list(i) for i in rows] != spec["sections"][k]
                for k, rows in required.items()
            ):
                raise ValueError("XY section addresses differ from the pilot")
            sections = _read(grids, mask, selection, readers)
            records[s] = pack(stats, detail, grids, sections)
            scans[s] = stats
            cells.update({s + "_" + k: v for k, v in detail.items()})
            inspect_cells(s, records[s], grids, mask, cells)
            proof["samples"][s] = {
                "cells": int(mask.sum()),
                "sections": inspect_sections(records[s], grids, mask, readers),
                "image_values_sha256": images(output, mask, arrays),
                "trilinear": probes(grids, mask, arrays, readers),
            }
            print(s, "paired planes and interpolation probes verified", flush=True)
        for reader in readers.values():
            files.update({name: h for name, h in reader.reads.items() if h != "absent"})
    if files != {name: v[1] for name, v in pins.items()}:
        raise OSError("The observed byte ledger differs from the expected manifest")
    np.savez_compressed(folder / "cells.npz", **cells)
    (folder / "index.json").write_text(
        json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (folder / "scores.json").write_text(
        json.dumps(scans, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    proof["sha256"] = {
        k: filehash(folder / k)
        for k in ("inputs.json", "index.json", "scores.json", "cells.npz")
    }
    (folder / "proof.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return proof


def main():
    import argparse

    from atlas_verify import verify

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Directory for pinned Vesuvius CT byte ranges and objects",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Retrieve missing manifest entries from the official public S3 archive",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Create a new output directory")
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild in temporary storage and verify against this release",
    )
    p.add_argument(
        "--all-depths",
        action="store_true",
        help="Also save the four off-surface PNGs per placement",
    )
    p.add_argument(
        "--keep-arrays",
        action="store_true",
        help="Retain full-precision float32 .npy arrays with --output",
    )
    args = p.parse_args()
    if args.verify and args.keep_arrays:
        p.error("--keep-arrays requires --output")
    opts = {
        "fetch": args.fetch,
        "all_depths": args.all_depths,
        "keep_arrays": args.keep_arrays,
    }
    if args.verify:
        verify()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "atlas"
            build(args.cache, folder, **opts)
            verify(folder)
    else:
        build(args.cache, args.output, **opts)
    print(
        "Both surfaces, five depths, five placements and all selected sections checked."
    )


if __name__ == "__main__":
    main()
