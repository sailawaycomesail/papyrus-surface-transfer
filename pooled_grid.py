"""Sample pooled annotation coordinates, keeping incomplete regions explicitly masked."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from cross_surface import DEPTH
from ct import Volume
from ink import digest
from ink_split import HERE, read
from mesh import load_grid, valid_mask
from probes import interpolate

CASES = {
    "46527": ("replica", "PHerc0814", "20261223201937"),
    "w016": ("cross", "PHerc0139", "20261223220525"),
}


def cells(q):
    """A supported pixel needs four valid corners and no long edge."""
    ok = valid_mask(q)
    row = ok[:-1] & ok[1:] & (np.linalg.norm(np.diff(q, axis=0), axis=-1) <= 8)
    col = ok[:, :-1] & ok[:, 1:] & (np.linalg.norm(np.diff(q, axis=1), axis=-1) <= 8)
    return row[:, :-1] & row[:, 1:] & col[:-1] & col[1:]


def patch(grid, origin, shape):
    p = np.asarray(origin)
    dims = np.asarray(shape)
    if (
        p.shape != (2,)
        or dims.shape != (2,)
        or p.dtype.kind not in "iu"
        or dims.dtype.kind not in "iu"
        or (p < 0).any()
        or (dims < 2).any()
        or (dims > 2048).any()
        or (p >= np.array(grid.shape[:2]) * 5).any()
        or (p + dims > np.array(grid.shape[:2]) * 5).any()
    ):
        raise ValueError("Choose an integer crop inside the pooled canvas")
    start = p // 5
    stop = (p + dims - 1) // 5 + 2
    q = np.full((*tuple(stop - start), 3), -1, dtype=float)
    src = grid[start[0] : stop[0], start[1] : stop[1]]
    q[: len(src), : src.shape[1]] = src
    return q, p - 5 * start


def tangent(center, mask, axis):
    """Central inside a region, one-sided at its edges. Never cross a missing cell."""
    a = np.roll(center, 1, axis=axis)
    b = np.roll(center, -1, axis=axis)
    before = np.roll(mask, 1, axis=axis)
    after = np.roll(mask, -1, axis=axis)
    before.swapaxes(0, axis)[0] = False
    after.swapaxes(0, axis)[-1] = False
    delta = np.where(
        (before & after)[..., None],
        (b - a) * 0.5,
        np.where(before[..., None], center - a, b - center),
    )
    return delta, before | after


def lattice(q, off, shape=(128, 128)):
    """Compute XYZ and a signed depth direction only at supported UV locations."""
    idx = (np.indices(shape) + np.asarray(off)[:, None, None] + 0.5) / 5
    use = cells(q)[tuple(np.floor(idx).astype(int))]
    center = np.stack(
        [
            map_coordinates(a, idx, order=1, prefilter=False)
            for a in q.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    row, has_row = tangent(center, use, 0)
    col, has_col = tangent(center, use, 1)
    cross = np.cross(row, col)
    length = np.linalg.norm(cross, axis=-1)
    keep = use & has_row & has_col & np.isfinite(length) & (length >= 1e-5)
    unit = np.zeros_like(center)
    unit[keep] = cross[keep] / length[keep, None]
    center[~keep] = 0
    return center, unit, keep


def points(center, unit, keep, depths=DEPTH):
    if not keep.any():
        raise ValueError("No supported samples")
    return center[keep][None] + depths[:, None, None] * unit[keep][None]


@lru_cache(maxsize=4)
def volume(sample, ident):
    return Volume(sample, ident)


def sample_xyz(vol, xyz, mask):
    values = interpolate(vol, xyz)
    if not np.isfinite(values).all():
        raise ValueError("Outside CT")
    a = np.zeros((len(xyz), *mask.shape), dtype=np.uint8)
    a[:, mask] = np.rint(values).clip(0, 255).astype("u1")
    return a


def read_surface(case, folder):
    root, sample, ident = CASES[case]
    g, meta = load_grid(folder)
    pins = read(HERE / "results" / root / "grid.json")
    if (
        meta.get("scale") != [0.2, 0.2]
        or digest(g) != pins["december_xyz"]
        or list(g.shape[:2]) != pins["shape_rc"]
    ):
        raise ValueError("Grid differs from the selected pooled release")
    return g, sample, ident


def crop(grid, vol, origin, shape):
    """Reuse adjacent UV context across internal 128-square I/O boundaries."""
    q, off = patch(grid, origin, shape)
    center, unit, ok = lattice(q, off, shape)
    if not ok.any():
        raise ValueError("Crop is entirely outside the supported mesh")
    result = np.zeros((len(DEPTH), *shape), np.uint8)
    for r in range(0, shape[0], 128):
        for c in range(0, shape[1], 128):
            sl = np.s_[r : r + 128, c : c + 128]
            mask = ok[sl]
            if mask.any():
                xyz = points(center[sl], unit[sl], mask)
                result[:, sl[0], sl[1]] = sample_xyz(vol, xyz, mask)
    return result, ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("grid", type=Path, help="Unpacked .tifxyz directory")
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument(
        "--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=[128, 128]
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory")
    g, sample, ident = read_surface(args.case, args.grid)
    stack, keep = crop(
        g, volume(sample, ident), (args.row, args.column), tuple(args.size)
    )
    args.output.mkdir(parents=True)
    for name, a, axes in [
        ("stack", stack, "ZYX"),
        ("support", keep.astype("u1") * 255, "YX"),
    ]:
        path = args.output / (name + ".tif")
        with path.open("xb") as f:
            tifffile.imwrite(f, a, metadata={"axes": axes}, photometric="minisblack")
        if not np.array_equal(tifffile.imread(path), a):
            raise ValueError("TIFF readback failed")
    print(
        f"{int(keep.sum())}/{keep.size} usable rays. Mask 255 = sampled, 0 = missing."
    )


if __name__ == "__main__":
    main()
