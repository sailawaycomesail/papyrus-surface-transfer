# SPDX-License-Identifier: MIT
"""Render your own 64³ CT and 65×65 global XYZ surface offline.

Local input and coordinates are unverified. Inputs are single numeric NPY
arrays. The NPZ stores nine CT planes at offsets -4 through +4, each with a
boolean support mask. Use the masks to distinguish real zeros from missing data.
"""

import argparse
from io import BytesIO
from numbers import Integral
from pathlib import Path

import bounded_edit as be
import bounded_render as br
import numpy as np
import range_recovery as rr

CT_SHAPE = (64, 64, 64)
XYZ_SHAPE = (65, 65, 3)
MAX_COORD = 1_000_000
MAX_ORIGIN = MAX_COORD - 63
SOURCE = "Unverified local CT, surface and origin supplied by the user."


def _validate(shape, dtype, *, ct):
    if ct:
        rr.require(
            shape == CT_SHAPE and dtype == np.uint8,
            "CT must be a 64 x 64 x 64 uint8 array in ZYX order.",
        )
    else:
        rr.require(
            shape == XYZ_SHAPE and dtype.kind in "fiu" and dtype.itemsize <= 8,
            "Surface must be a 65 x 65 x 3 real numeric array of global XYZ voxels.",
        )


def read(path, *, ct):
    """Read one bounded numeric NPY. Never evaluate pickles or allocate from its header."""
    path = rr.safe(path)
    limit = (64**3 if ct else 65 * 65 * 3 * 8) + 16384
    rr.require(
        path.suffix.lower() == ".npy"
        and path.is_file()
        and path.stat().st_size <= limit,
        "Expected one small .npy file for each input.",
    )
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    rr.require(len(raw) <= limit, "Oversized NPY.")
    f = BytesIO(raw)
    fmt = np.lib.format
    version = fmt.read_magic(f)
    rr.require(version in ((1, 0), (2, 0), (3, 0)), "Unsupported NPY version.")
    # Scalar numeric dtypes use ASCII descriptors. Versions 2 and 3 have the
    # same length encoding. Structured dtypes are refused below.
    reader = (
        fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    )
    shape, fortran, dtype = reader(f)
    _validate(shape, dtype, ct=ct)
    count = 64**3 if ct else 65 * 65 * 3
    rr.require(
        len(raw) == f.tell() + count * dtype.itemsize,
        "Truncated input or extra bytes after the NPY array.",
    )
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=f.tell())
    return data.reshape(shape, order="F" if fortran else "C").copy(order="C")


def _origin(origin_zyx):
    try:
        values = tuple(origin_zyx)
    except TypeError:
        raise rr.Refused(
            "Supply the three integer coordinates of CT voxel [0,0,0]."
        ) from None
    rr.require(
        len(values) == 3
        and all(
            isinstance(i, Integral)
            and not isinstance(i, bool)
            and 0 <= int(i) <= MAX_ORIGIN
            for i in values
        ),
        f"CT origin must be three integers in 0..{MAX_ORIGIN}, ordered Z Y X.",
    )
    return np.array(values, dtype=np.int64)


def _stack(data, xyz, origin):
    # Use the same geometry and complete eight-tap footprint as the pinned renderer.
    good = np.isfinite(xyz).all(axis=-1) & (xyz >= 0).all(axis=-1)
    rr.require(
        not (xyz[good] > MAX_COORD).any(),
        "Expected global XYZ voxel coordinates up to 1000000.",
    )
    vertices, normals = br.geometry(xyz)
    local = vertices - origin[::-1]
    shape = (len(br.OFFSETS), *XYZ_SHAPE[:2])
    image = np.empty(shape, dtype=np.float32)
    valid = np.empty(shape, dtype=bool)
    for i, offset in enumerate(br.OFFSETS):
        image[i], valid[i] = br._trilinear(data, local + offset * normals)
    return {"image": image, "valid": valid, "xyz": vertices, "normals": normals}


def render(data, xyz, origin_zyx, brush=None):
    """Render local arrays. brush is (row, column, height_voxels, radius_pixels).

    A surface with no complete footprints returns empty support masks and NaNs.
    Local arrays never enter the authenticated recovery path.
    """
    rr.require(
        isinstance(data, np.ndarray) and isinstance(xyz, np.ndarray),
        "Supply numeric NumPy arrays.",
    )
    _validate(data.shape, data.dtype, ct=True)
    _validate(xyz.shape, xyz.dtype, ct=False)
    origin = _origin(origin_zyx)
    original = _stack(data, xyz, origin)
    if brush is None:
        after = original
    else:
        rr.require(
            isinstance(brush, (list, tuple)) and len(brush) == 4,
            "Supply brush row, column, height and radius.",
        )
        edited = be.shift(original, *brush)
        after = _stack(data, edited, origin)
    return {
        **after,
        **{"original_" + k: v for k, v in original.items()},
        "origin_zyx": origin,
        "offsets": np.array(br.OFFSETS, dtype=np.int16),
        "edited": np.array(brush is not None),
        "brush": np.array([] if brush is None else brush, dtype=np.float64),
        "authenticated": np.array(False),
        "source": np.array(SOURCE),
        "input_ct_sha256": np.array(rr.sha(data.tobytes(order="C"))),
    }


def _new(path, suffix):
    target = rr.safe(path)
    rr.require(
        target.suffix.lower() == suffix
        and not target.exists()
        and target.parent.is_dir(),
        f"Choose a new {suffix} file in an existing directory.",
    )
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ct", type=Path, required=True, help="64³ uint8 ZYX .npy")
    parser.add_argument(
        "--xyz",
        type=Path,
        required=True,
        help="65×65×3 original global XYZ voxels, .npy. Negative or nonfinite marks a hole",
    )
    parser.add_argument(
        "--origin-zyx",
        nargs=3,
        type=int,
        required=True,
        metavar=("Z", "Y", "X"),
        help=f"Global coordinates of CT[0,0,0], integers 0..{MAX_ORIGIN}",
    )
    parser.add_argument(
        "--brush",
        nargs=4,
        metavar=("ROW", "COL", "HEIGHT", "RADIUS"),
        help="Optional edit. Center 0..64, height -4..4 in half voxels, integer radius 4..28",
    )
    parser.add_argument("--out", required=True, type=Path, help="New .npz file")
    parser.add_argument(
        "--viewer",
        type=Path,
        help="New self-contained .html displaying the input surface before brush edits",
    )
    a = parser.parse_args(argv)
    try:
        output = _new(a.out, ".npz")
        viewer = _new(a.viewer, ".html") if a.viewer else None
        brush = None
        if a.brush:
            row, col, height, radius = a.brush
            brush = (int(row), int(col), float(height), int(radius))
        data = read(a.ct, ct=True)
        result = render(data, read(a.xyz, ct=False), a.origin_zyx, brush)
        for label, mask in (
            ("input", result["original_valid"]),
            ("edited", result["valid"]),
        ):
            rr.require(
                mask.any(),
                f"No supported samples on the {label} surface. Check ZYX origin, global XYZ order, overlap and valid normals.",
            )
        stream = BytesIO()
        np.savez_compressed(stream, **result)
        if viewer:
            import bounded_view

            html = bounded_view.local_page(
                data, result["original_xyz"], tuple(a.origin_zyx)
            )
            rr.require(isinstance(html, bytes) and html, "Viewer generation failed.")
        rr.deposit(output, stream.getvalue())
        if viewer:
            rr.deposit(viewer, html)
        before, after = result["original_valid"], result["valid"]
        print(SOURCE)
        print(
            f"Supported samples across nine layers: {before.sum()} before, {after.sum()} after, {after.size} possible."
        )
    except (ValueError, OSError, OverflowError, EOFError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
