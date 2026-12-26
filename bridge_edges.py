"""Check narrow rasters, partial CT rays and missing mesh edges using a local kit."""

import argparse
import json
import os
import subprocess
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

REVISION = "54e1f07ad8097953035351f4b1db834ee1d59c99"
PITCH = 2.403 / 9.366


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def command(volume, grid, out, crop, mode, layers, step, flip):
    return [
        os.environ["BRIDGE_VILLA_BINARY"],
        str(volume),
        str(grid),
        *map(str, crop),
        mode,
        str(layers),
        str(step),
        "flip" if flip else "keep",
        str(out),
    ]


def render(volume, grid, out, crop, mode, layers, step, flip):
    args = command(volume, grid, out, crop, mode, layers, step, flip)
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    require(result.returncode == 0, result.stderr)
    meta = read(out / "meta.json")
    r, c, h, w = crop
    require(
        meta["villa_commit"] == REVISION
        and meta["level"] == 0
        and meta["order"] == 1
        and meta["interpolation"] == mode
        and meta["flip"] == flip
        and meta["shape_chw"] == [layers, h, w]
        and meta["origin_rc"] == [r, c]
        and meta["step"] == float(np.float32(step))
        and meta["dtype"] == "<f4",
        "Unexpected native request",
    )
    offsets = ((np.arange(layers) - (layers - 1) / 2) * float(np.float32(step))).astype(
        "<f4"
    )
    require(
        np.array_equal(offsets, meta["offsets"])
        and np.array_equal(-offsets if flip else offsets, meta["request_offsets"]),
        "Wrong depth order or phase",
    )

    def array(name, shape):
        file = out / (name + ".f32")
        require(
            file.stat().st_size == int(np.prod(shape)) * 4, "Incorrect raw file size"
        )
        return np.fromfile(file, "<f4").reshape(shape)

    xyz = array("xyz", (h, w, 3))
    normal = array("normal", (h, w, 3))
    ct = array("slices", (layers, h, w))
    good = np.isfinite(xyz).all(axis=-1)
    require(
        np.isnan(xyz[~good]).all()
        and np.isnan(normal[~good]).all()
        and np.isnan(ct[:, ~good]).all()
        and np.allclose(np.linalg.norm(normal[good], axis=1), 1.0, atol=2e-6, rtol=0),
        "Missing ray or normal changed",
    )
    require(
        meta["missing_rays"] == int((~good).sum())
        and meta["missing_samples"] == int(np.isnan(ct).sum())
        and not np.isinf(ct).any()
        and (not meta["missing_samples"] or "warning" in result.stderr),
        "Incomplete missing-data report",
    )
    return ct, xyz, normal, meta


def read_volume(folder):
    """Decode just the explicit uncompressed v2 chunks supplied with the kit."""
    meta = read(folder / ".zarray")
    require(
        meta["zarr_format"] == 2
        and meta["dtype"] == "|u1"
        and meta["order"] == "C"
        and meta["compressor"] is None
        and meta["filters"] is None
        and meta.get("dimension_separator", ".") == ".",
        "Unexpected example volume",
    )
    side = np.array(meta["chunks"])
    shape = np.array(meta["shape"])
    a = np.empty(tuple(shape), "u1")
    for ijk in product(*(range(n) for n in (shape + side - 1) // side)):
        dst = tuple(
            slice(i, i + j) for i, j in zip(np.array(ijk) * side, side, strict=True)
        )
        block = np.fromfile(folder / ".".join(map(str, ijk)), "u1").reshape(side)
        a[dst] = block[tuple(slice(0, v) for v in a[dst].shape)]
    return a


def trilinear(volume, points):
    """Independent eight-corner float64 interpolation at in-bounds ZYX points."""
    lo = np.floor(points).astype(np.int64)
    hi = np.minimum(lo + 1, np.array(volume.shape) - 1)
    fraction = points - lo
    out = np.zeros(len(points), float)
    for corner in product((0, 1), repeat=3):
        index = np.where(corner, hi, lo)
        weight = np.prod(np.where(corner, fraction, 1 - fraction), axis=1)
        out += volume[tuple(index.T)] * weight
    return out


def compare(volume, ct, xyz, normal, meta):
    """Check support and trilinear CT, including the native float32 level map."""
    d = np.asarray(meta["offsets"], dtype="f4")
    points = (xyz[None] + normal[None] * d[:, None, None, None])[..., ::-1]
    valid = (
        np.isfinite(points).all(-1)
        & (points >= 0).all(-1)
        & (points <= np.array(volume.shape) - 1).all(-1)
    )
    require(
        np.array_equal(valid, np.isfinite(ct)) and valid.any(),
        "Unexpected sample footprint",
    )
    # grid/level_map.hpp uses the middle raster point to avoid large indices
    # in float32. Its integer origin can be restored exactly in float64.
    h, w = xyz.shape[:2]
    ref = np.nan_to_num(xyz[h // 2, w // 2, ::-1])
    base = np.floor(ref)
    local = (points[valid] - ref) + (ref - base)
    oracle = trilinear(volume, local.astype(float) + base)
    error = np.abs(oracle - ct[valid])
    rounded_changes = int(np.count_nonzero(np.rint(oracle) != np.rint(ct[valid])))
    require(error.max() < 5e-5 and not rounded_changes, "Trilinear CT mismatch")
    return {
        "valid": int(valid.sum()),
        "missing": meta["missing_samples"],
        "outside": meta["outside_samples"],
        "max_abs_error": float(error.max()),
        "rounded_changes": rounded_changes,
    }


def check_site(folder, temp):
    volume = folder / "crop.zarr" / "0"
    grid = folder / "surface.tifxyz"
    a = read_volume(volume)
    require(
        sha256(a).hexdigest() == read(folder / "crop.json")["donor_sha256"],
        "Changed CT data",
    )
    require(read(grid / "meta.json")["scale"] == [0.2, 0.2], "Changed mesh scale")
    h, w = (int(v) * 5 for v in tifffile.imread(grid / "x.tif").shape)
    report = {}
    for mode in ("linear", "bicubic"):
        for name, crop, layers, step in [
            ("corner", (h - 15, w - 17, 15, 17), 82, PITCH),
            ("extreme", (0, 1, 13, 21), 21, 7.5),
            ("narrow", (9, 12, 9, 1), 21, 4 * PITCH),
        ]:
            key = mode + "-" + name
            output = render(
                volume,
                grid,
                temp / (folder.name + "-" + key),
                crop,
                mode,
                layers,
                step,
                True,
            )
            record = compare(a, *output)
            report[key] = record
            if name == "corner":
                # The last five rows or columns have no enclosing patch.
                require(
                    record["missing"] == layers * (15 * 17 - 10 * 12)
                    and record["outside"] == 0,
                    "Mesh boundary changed",
                )
            if name == "extreme":
                require(
                    record["outside"] == record["missing"] > 0,
                    "Expected partial CT support",
                )
            if name == "narrow":
                require(record["missing"] == 0, "Invalid single-column raster")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="directory containing the A, B and C example folders",
    )
    parser.add_argument("--out", type=Path, help="optional new JSON file")
    args = parser.parse_args()
    if not os.environ.get("BRIDGE_VILLA_BINARY"):
        parser.error("set BRIDGE_VILLA_BINARY to the compiled executable")
    with TemporaryDirectory() as tmp:
        report = {s: check_site(args.root / s, Path(tmp)) for s in "ABC"}
    rows = [r for item in report.values() for r in item.values()]
    if args.out:
        with args.out.open("x") as out:
            print(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=out
            )
    print(
        f"Verified {len(rows)} rasters, {sum(r['valid'] for r in rows)} finite samples, "
        f"{sum(r['missing'] for r in rows)} missing. Maximum absolute error {max(r['max_abs_error'] for r in rows):.7g}."
    )


if __name__ == "__main__":
    main()
