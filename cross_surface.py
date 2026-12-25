"""Transfer the w016 high-resolution lattice without changing its pooled UV canvas."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from cross_geometry import Revision2
from ct import CACHE, fetch
from ink import digest
from ink_split import AXIAL, HERE, REG, SMOOTH, lock_or_compare, read
from mesh import load_grid, project, save_grid, valid_mask

ROOT = HERE / "results" / "cross"
SEG = "PHerc0139/segments/20250108000004-w029_2025010827/"
GRID = SEG + "mesh/20250108000004-on-20260102150214-2.399um.tifxyz/"
LAYERS = SEG + "surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/"
WARP = "PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json"
META = "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0/.zarray"
METHODS = ("previous", "unchanged", "axial", "affine", "smooth")
GRID_NAME = "PHerc0139-w016-20261223220525.tifxyz"
SHAPE = (1404, 1444)
EXTENT = (7020, 7220)
DEPTH = (np.arange(21) * 4 + 13 + 1.5 - 54) * (2.399 / 9.362)


def original():
    for key, h in read(ROOT / "sources.json").items():
        if hashlib.sha256(fetch(key)).hexdigest() != h:
            raise ValueError(f"Changed original file {key}")
    g, m = load_grid(CACHE / GRID)
    dims = read(CACHE / META)["shape"]
    lay = read(CACHE / LAYERS / "2/.zarray")
    attrs = read(CACHE / LAYERS / ".zattrs")
    if not (
        g.shape == (*SHAPE, 3)
        and np.allclose(m["scale"], [0.05, 0.05])
        and attrs["canvas_size"] == [EXTENT[1] * 4, EXTENT[0] * 4]
        and lay["shape"] == [109, *EXTENT]
        and lay["chunks"] == [109, 128, 128]
        and lay["compressor"] is None
        and lay["dtype"] == "|u1"
        and lay["order"] == "C"
        and lay["dimension_separator"] == "/"
        and (g[valid_mask(g)] < np.asarray(dims)[::-1]).all()
    ):
        raise ValueError("Unexpected w016 lattice or layer metadata")
    return g, Revision2(read(CACHE / WARP))


def move(g, transform, shape):
    """Transform only finite in-bounds vertices, leaving holes at the Villa sentinel."""
    good = valid_mask(g)
    moved = np.asarray(transform(g[good].astype(np.float64)), np.float32)
    if moved.shape != (int(good.sum()), 3) or not np.isfinite(moved).all():
        raise ValueError("Invalid transformation output")
    take = valid_mask(moved) & (moved < np.asarray(shape)[::-1]).all(-1)
    out = np.full(g.shape, -1, np.float32)
    good[good] = take
    out[good] = moved[take]
    return out


def axial(x):
    y = x.copy()
    y[..., :2] += AXIAL["xy_shift"]
    y[..., 2] = x[..., 2] * AXIAL["z_scale"] + AXIAL["z_shift"]
    return y


def transform(g, method):
    """From previous XYZ to one specific December alternative."""
    if method == "previous":
        return g
    op = {
        "unchanged": lambda x: x,
        "axial": axial,
        "affine": lambda x: project(x, REG["matrix"]),
        "smooth": SMOOTH,
    }[method]
    return move(g, op, REG["target_shape_zyx"])


def export(folder):
    orig, warp = original()
    historical = move(orig, warp, REG["source_shape_zyx"])
    mapped = transform(historical, "smooth")
    good = valid_mask(mapped)
    xyz = mapped[good]
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    metadata = {"format": "tifxyz", "type": "seg", "scale": [0.2, 0.2]}
    save_grid(folder, mapped, metadata, {"bbox": [lo.tolist(), hi.tolist()]})
    # The round trip concerns the historical warp only. It is not a CT error.
    sample = np.flatnonzero(good)[::128]
    a = orig.reshape(-1, 3)[sample]
    b = historical.reshape(-1, 3)[sample]
    loss = np.linalg.norm(warp.inverse(b) - a, axis=1)
    result = {
        "shape_rc": list(SHAPE),
        "canvas_rc": list(EXTENT),
        "scale": metadata["scale"],
        "original": int(valid_mask(orig).sum()),
        "previous": int(valid_mask(historical).sum()),
        "december": int(good.sum()),
        "original_xyz": digest(orig),
        "previous_xyz": digest(historical),
        "december_xyz": digest(mapped),
        "bbox": [lo.tolist(), hi.tolist()],
        "sampled_inverse_n": len(sample),
        "sampled_inverse_error_source_voxels_p50_p95_max": np.percentile(
            loss, [50, 95, 100]
        )
        .round(6)
        .tolist(),
    }
    print(json.dumps(result, indent=2))
    return result


def controls(g, origin, size=128):
    """Fetch the exact complete interpolation cells for a crop at pooled resolution."""
    p = np.asarray(origin)
    if (
        p.shape != (2,)
        or p.dtype.kind not in "iu"
        or (p < 0).any()
        or not 2 <= size <= 512
    ):
        raise ValueError(
            "Expected a nonnegative integer origin and a side from 2 to 512"
        )
    start = p // 5
    stop = (p + size - 1) // 5 + 2
    q = g[start[0] : stop[0], start[1] : stop[1]]
    if q.shape != (*tuple(stop - start), 3) or not valid_mask(q).all():
        raise ValueError("Window touches a hole or an incomplete boundary cell")
    if any(np.linalg.norm(np.diff(q, axis=i), axis=-1).max() > 8 for i in (0, 1)):
        raise ValueError("Surface jump greater than eight voxels per control edge")
    return q.astype(np.float64), p - start * 5


def positions(q, off, size=128, depths=DEPTH):
    """Return depth × row × column × XYZ at the original pooled pixel centers."""
    idx = (np.mgrid[:size, :size] + off[:, None, None] + 0.5) / 5.0
    center = np.stack(
        [
            map_coordinates(
                a, idx, order=1, prefilter=False, mode="constant", cval=np.nan
            )
            for a in q.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    dy, dx = np.gradient(center, axis=(0, 1))
    n = np.cross(dy, dx)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length < 1e-5).any():
        raise ValueError("Collapsed cell or incomplete window")
    return center[None] + depths[:, None, None, None] * (n / length)[None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local .tifxyz directory")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".tifxyz":
        parser.error("Supply a new folder ending in .tifxyz")
    record = export(args.output)
    lock_or_compare(ROOT / "grid.json", record)
