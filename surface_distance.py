# SPDX-License-Identifier: MIT
"""Exclude training centers near reserved TIFXYZ samples in a shared scan frame."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import tifffile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pair(v, low=0):
    check(
        isinstance(v, (list, tuple))
        and len(v) == 2
        and all(type(x) is int and low <= x <= 2**31 - 1 for x in v),
        "Expected two bounded integer coordinates",
    )
    return tuple(v)


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def read_tiff(p, mask=False):
    with tifffile.TiffFile(p) as f:
        page = f.pages[0]
        check(
            len(f.pages) == 1
            and len(page.shape) == 2
            and page.samplesperpixel == 1
            and int(page.photometric) == 1
            and int(page.tags.valueof("Orientation", 1)) == 1,
            "Expected a single upright grayscale TIFF",
        )
        a = page.asarray(maxworkers=1)
    if mask:
        check(
            a.dtype in (np.uint8, np.bool_)
            and np.isin(a, [0, 1, 255]).all()
            and a.any(),
            "Use a nonempty binary support TIFF with 0 and either 1 or 255",
        )
        return a.astype(bool)
    check(
        a.dtype == np.float32 and min(a.shape) >= 2,
        "Use float32 TIFXYZ components with at least two controls on each axis",
    )
    return a


def parse(p):
    def unique(pairs):
        check(len(dict(pairs)) == len(pairs), "Repeated JSON key")
        return dict(pairs)

    return json.loads(p.read_bytes(), object_pairs_hook=unique)


@dataclass
class Surface:
    name: str
    volume: str
    pitch: float
    stride: int
    canvas: tuple
    origin: tuple
    control_origin: tuple
    step: int
    grid: np.ndarray
    mask: np.ndarray

    @classmethod
    def load(cls, path):
        p = Path(path)
        spec = parse(p)
        check(
            set(spec)
            == {
                "name",
                "volume",
                "voxel_um",
                "stride",
                "canvas",
                "origin",
                "control_origin",
                "grid",
                "mask",
            },
            "Unexpected descriptor keys",
        )
        for key in ("name", "volume", "grid", "mask"):
            check(
                type(spec[key]) is str and spec[key].strip(), "Empty or missing " + key
            )
        folder = p.parent / spec["grid"]
        meta = parse(folder / "meta.json")
        if "volume" in meta:
            check(
                str(meta["volume"]) == spec["volume"],
                "Grid and descriptor volume conflict",
            )
        scale = meta["scale"]
        check(
            isinstance(scale, list)
            and len(scale) == 2
            and all(
                type(x) in (float, int) and np.isfinite(x) and 1e-6 <= x <= 1
                for x in scale
            ),
            "Expected a two-component grid scale",
        )
        step = round(1 / scale[0])
        check(
            all(abs(s * step - 1) < 1e-6 for s in scale),
            "Need equal scales with an integral reciprocal",
        )
        stride = spec["stride"]
        check(type(stride) is int and 1 <= stride <= 65536, "Invalid pooling stride")
        pitch = spec["voxel_um"]
        check(
            type(pitch) in (int, float) and np.isfinite(pitch) and 0 < pitch < 1e6,
            "Invalid isotropic voxel pitch in micrometers",
        )
        canvas = pair(spec["canvas"], 1)
        origin = pair(spec["origin"])
        co = pair(spec["control_origin"])
        mask = read_tiff(p.parent / spec["mask"], True)
        check(
            all(
                i + n <= end
                for i, n, end in zip(origin, mask.shape, canvas, strict=True)
            ),
            "Mask outside declared canvas",
        )
        grid = np.stack([read_tiff(folder / (k + ".tif")) for k in "xyz"], axis=-1)
        return cls(
            spec["name"],
            spec["volume"],
            float(pitch),
            stride,
            canvas,
            origin,
            co,
            step,
            grid,
            mask,
        )

    def info(self):
        return {
            "name": self.name,
            "volume": self.volume,
            "voxel_um": self.pitch,
            "stride": self.stride,
            "grid_step": self.step,
            "canvas": list(self.canvas),
            "origin": list(self.origin),
            "mask_shape": list(self.mask.shape),
            "control_origin": list(self.control_origin),
            "grid_shape": list(self.grid.shape),
            "grid_sha256": digest(self.grid),
            "mask_sha256": digest(self.mask),
            "points": int(self.mask.sum()),
        }

    def xyz(self, rc):
        # Zero-based pooled centers, not the centers of grid cells.
        uv = (rc + 0.5) * self.stride / self.step - self.control_origin
        ij = np.floor(uv).astype("i8")
        good = ((ij >= 0) & (ij < np.array(self.grid.shape[:2]) - 1)).all(1)
        i, j = ij[good].T
        a, b = (uv[good] - ij[good]).T
        out = np.zeros((len(i), 3), "f8")
        usable = np.ones(len(i), bool)
        for dy, dx, w in [
            (0, 0, (1 - a) * (1 - b)),
            (1, 0, a * (1 - b)),
            (0, 1, (1 - a) * b),
            (1, 1, a * b),
        ]:
            v = self.grid[i + dy, j + dx]
            known = (np.isfinite(v) & (v >= 0)).all(1)
            usable &= known
            out[known] += v[known] * w[known, None]
        good[good] = usable
        return out[usable] * self.pitch, good


def inflate(mask, r, offset, step):
    # Two positions share a window iff their absolute step-cell indices differ by
    # at most window // step - 1 on both axes. Include partial boundary cells.
    if step > 1:
        top = offset % step
        end = (-top - mask.shape) % step
        a = np.pad(mask, tuple(zip(top, end, strict=True)))
        h, w = a.shape
        active = a.reshape(h // step, step, w // step, step).any((1, 3))
        radius = (r + 1) // step - 1
        grown = inflate(active, radius, offset, 1)
        i, j = top
        return grown.repeat(step, 0).repeat(step, 1)[
            i : i + mask.shape[0], j : j + mask.shape[1]
        ]
    return maximum_filter(mask, size=2 * r + 1, mode="constant", cval=0) if r else mask


def expand(surface, block, offset, r, step):
    lo = np.minimum(offset, r)
    hi = np.minimum(np.array(surface.canvas) - offset - block.shape, r)
    padded = np.pad(block, tuple(zip(lo, hi, strict=True)))
    return (
        inflate(padded, r, offset - lo, step),
        offset - lo,
        tuple(slice(int(i), int(i + n)) for i, n in zip(lo, block.shape, strict=True)),
    )


def batch_xyz(surface, bits, offset):
    for y in range(0, len(bits), 128):
        rc = np.column_stack(np.nonzero(bits[y : y + 128]))
        if not len(rc):
            continue
        rc[:, 0] += y
        for start in range(0, len(rc), 65536):
            local = rc[start : start + 65536]
            addr = local + offset
            xyz, ok = surface.xyz(addr)
            yield local, addr, xyz, ok


def reserved(surface, r, step):
    m, off, _ = expand(surface, surface.mask, np.array(surface.origin), r, step)
    n = int(m.sum())
    coords = np.empty((n, 2), dtype="i8")
    points = np.empty((n, 3), dtype="f8")
    offset = 0
    for _, addr, xyz, ok in batch_xyz(surface, m, off):
        check(
            ok.all(),
            "Incomplete reserved geometry. Supply full valid quads including the context or correct the mask before screening.",
        )
        coords[offset : offset + len(addr)] = addr
        points[offset : offset + len(addr)] = xyz
        offset += len(addr)
    check(offset == n and n, "Missing reserved input")
    return coords, cKDTree(points)


def screen(train, hold, radius, window=1, step=1):
    check(
        train.volume == hold.volume and train.pitch == hold.pitch,
        "Use the same volume and physical frame on both sides",
    )
    check(
        type(radius) in (int, float) and np.isfinite(radius) and 0 < radius < 1e9,
        "Invalid positive distance",
    )
    check(
        type(window) is int and 1 <= window <= 1024,
        "Use a square window between 1 and 1024",
    )
    check(
        type(step) is int and 1 <= step <= window and window % step == 0,
        "Grid step must be a positive divisor of window size",
    )
    r = window - 1
    targets, tree = reserved(hold, r, step)
    lo, hi = tree.mins - radius, tree.maxes + radius
    status = np.zeros(train.mask.shape, "u1")
    best = None
    # Work on halo-padded blocks. Every query label belongs to exactly one core.
    for y in range(0, len(train.mask), 512):
        for x in range(0, train.mask.shape[1], 512):
            core = np.s_[y : y + 512, x : x + 512]
            labels = train.mask[core]
            if not labels.any():
                continue
            active, off, center = expand(
                train, labels, np.array(train.origin) + (y, x), r, step
            )
            near = np.zeros_like(active)
            bad = np.zeros_like(active)
            for local, addr, xyz, ok in batch_xyz(train, active, off):
                bad[tuple(local[~ok].T)] = True
                select = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
                if not select.any():
                    continue
                # One guard ULP beyond the radius, then explicitly test the inclusive limit.
                z = xyz[select]
                ds, ids = tree.query(
                    z, distance_upper_bound=np.nextafter(float(radius), np.inf)
                )
                hit = ds <= radius
                if not hit.any():
                    continue
                uv = local[ok][select]
                near[tuple(uv[hit].T)] = True
                k = int(ds.argmin())
                witness = (
                    float(ds[k]),
                    tuple(map(int, uv[k] + off)),
                    tuple(map(int, targets[ids[k]])),
                )
                if best is None or witness < best:
                    best = witness
            inside = labels & inflate(near, r, off, step)[center]
            unresolved = labels & inflate(bad, r, off, step)[center]
            status[core] = labels.astype("u1") + inside + 2 * unresolved
    # Codes 0 outside, 1 retained, 2 near, 3 missing geometry, 4 both.
    counts = [int(np.count_nonzero(status == i)) for i in range(5)]
    check(sum(counts[1:]) == int(train.mask.sum()), "Mask accounting failed")
    report = {
        "format": "surface-distance-1",
        "train": train.info(),
        "reserve": hold.info(),
        "radius_um": float(radius),
        "window": window,
        "step": step,
        "halo": r,
        "reserved_inputs": len(targets),
        "retained": counts[1],
        "near_only": counts[2],
        "unknown_only": counts[3],
        "both": counts[4],
        "excluded": sum(counts[2:]),
        "closest_hit": None
        if best is None
        else {
            "um": best[0],
            "train_input_rc": list(best[1]),
            "reserve_input_rc": list(best[2]),
        },
    }
    return status, report


def write_json(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def villa(folder, surface, retained):
    """Sparse level 0, aligned 21-layer convention, no ink values or CT."""
    from numcodecs import Blosc

    codec = Blosc(cname="zstd", clevel=5, shuffle=2)
    folder.mkdir()
    base = folder / "0"
    base.mkdir()
    write_json(folder / ".zgroup", {"zarr_format": 2})
    write_json(
        folder / ".zattrs",
        {
            "annotation_center_channel": 10,
            "output_channels": 21,
            "output_resolution_um_zyx": [surface.stride * surface.pitch] * 3,
        },
    )
    write_json(
        base / ".zarray",
        {
            "zarr_format": 2,
            "shape": [21, *surface.canvas],
            "chunks": [21, 128, 128],
            "order": "C",
            "dtype": "|u1",
            "fill_value": 0,
            "filters": None,
            "dimension_separator": ".",
            "compressor": codec.get_config(),
        },
    )
    write_json(base / ".zattrs", {"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    top, left = surface.origin
    for row in range(top // 128, (top + len(retained) + 127) // 128):
        for col in range(left // 128, (left + retained.shape[1] + 127) // 128):
            a, b = row * 128 - top, col * 128 - left
            u, v = max(a, 0), max(b, 0)
            block = retained[u : a + 128, v : b + 128]
            if not block.any():
                continue
            tile = np.zeros((21, 128, 128), "u1")
            tile[10, u - a : u - a + block.shape[0], v - b : v - b + block.shape[1]] = (
                block
            )
            (base / f"0.{row}.{col}").write_bytes(codec.encode(tile))


def save(destination, train, status, report, as_zarr=False):
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp) / "mask"
        scratch.mkdir()
        retained = status == 1
        files = {"status.tif": status, "retained.tif": retained.astype("u1")}
        for name, arr in files.items():
            tifffile.imwrite(
                scratch / name,
                arr,
                photometric="minisblack",
                compression="zlib",
                metadata=None,
                software=False,
                maxworkers=1,
            )
            check(
                np.array_equal(tifffile.imread(scratch / name), arr),
                "Failed to recover saved mask",
            )
        if as_zarr:
            villa(scratch / "supervision_mask.zarr", train, retained)
        write_json(
            scratch / "report.json",
            {
                **report,
                "zarr": as_zarr,
                "status_sha256": digest(status),
                "retained_sha256": digest(retained),
            },
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        scratch.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--radius-um", required=True, type=float)
    p.add_argument(
        "--window",
        type=int,
        default=1,
        help="Maximum unaugmented square footprint in pooled pixels",
    )
    p.add_argument(
        "--step",
        type=int,
        default=1,
        help="Window origins are multiples of this step from canvas zero. Must divide window.",
    )
    p.add_argument(
        "--villa",
        action="store_true",
        help="Also write a new aligned 21-channel level-0 supervision mask",
    )
    args = p.parse_args()
    train = Surface.load(args.training)
    status, report = screen(
        train, Surface.load(args.reserve), args.radius_um, args.window, args.step
    )
    save(args.out, train, status, report, args.villa)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
