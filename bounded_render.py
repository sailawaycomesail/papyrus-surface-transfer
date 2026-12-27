# SPDX-License-Identifier: MIT
"""Render a 9-plane normal stack inside one verified PHerc0343P training cube.

Run: python bounded_render.py --out patch.npz
Edit: save the 'xyz' array with numpy.save, modify it in original XYZ voxels,
then pass --xyz edited.npy. A negative or nonfinite vertex marks a hole.
The separate 'valid' array identifies complete trilinear footprints in each
layer. Never interpret NaN as CT zero or paste this patch into a native store.
"""

import argparse
import json
from io import BytesIO
from pathlib import Path

import bounded_ct as bc
import numpy as np
import range_recovery as rr

MESH = Path(__file__).resolve().parent / "results/bounded/mesh.json"
MESH_PIN = "f1ee0f9fc428585f7e505e747ce22e78d07e5a9fda5ea4d9139057f24ec347be"
OFFSETS = tuple(range(-4, 5))
MAX_EDGE = 512


def mesh():
    """Pinned 5×5 TIFXYZ windows. See the included sources for credit and paths."""
    raw = MESH.read_bytes().replace(b"\r\n", b"\n")
    rr.require(rr.sha(raw) == MESH_PIN, "Changed mesh.json. Use the matching release.")
    return json.loads(raw)


def surface(key=bc.EXAMPLE):
    """Evaluate the central 65×65 pixels on a 0.05-scale stored TIFXYZ grid."""
    window = mesh()["windows"].get(key)
    rr.require(window is not None, "No mesh for this key.")
    patch = np.array(window["xyz"], dtype=np.float64)
    patch[(patch < 0).any(axis=-1)] = np.nan
    # Stored coordinates [0.4, 3.6] within the cutout. Require all four
    # corners of the selected cell, even on an exact grid line.
    index, rem = np.divmod(np.arange(-32, 33) + 40, 20)
    r, c = index[:, None], index[None, :]
    dr, dc = rem[:, None, None] / 20, rem[None, :, None] / 20
    top = (1 - dc) * patch[r, c] + dc * patch[r, c + 1]
    bottom = (1 - dc) * patch[r + 1, c] + dc * patch[r + 1, c + 1]
    return (1 - dr) * top + dr * bottom


def geometry(xyz):
    """Column tangent × row tangent. Centered interior, one-sided edges."""
    a = np.asarray(xyz)
    rr.require(
        a.ndim == 3
        and a.shape[-1] == 3
        and min(a.shape[:2]) >= 2
        and max(a.shape[:2]) <= MAX_EDGE
        and a.dtype.kind in "fiu",
        f"Expected a numeric H×W×3 XYZ array, 2–{MAX_EDGE} per side.",
    )
    a = a.astype(np.float64, copy=True)
    # Mark holes before differencing so the stencil cannot bridge one.
    ok = np.isfinite(a).all(axis=-1) & (a >= 0).all(axis=-1)
    rr.require(not (a[ok] > 1e6).any(), "Expected native voxel coordinates.")
    a[~ok] = np.nan
    row, col = np.gradient(a, axis=(0, 1))
    cross = np.cross(col, row)
    length = np.linalg.norm(cross, axis=-1)
    ok &= np.isfinite(length) & (length > 1e-10)
    unit = np.full_like(cross, np.nan)
    unit[ok] = cross[ok] / length[ok, None]
    return a, unit


def _trilinear(data, local_xyz):
    """Gather only if floor(t) and floor(t)+1 are inside on every axis."""
    valid = ((local_xyz >= 0) & (local_xyz < bc.SIDE - 1)).all(axis=-1)
    image = np.full(valid.shape, np.nan, dtype=np.float32)
    p = local_xyz[valid]
    base = np.floor(p).astype(np.intp)
    x, y, z = base.T
    dx, dy, dz = (p - base).T

    def plane(k):
        a = (1 - dx) * data[k, y, x] + dx * data[k, y, x + 1]
        b = (1 - dx) * data[k, y + 1, x] + dx * data[k, y + 1, x + 1]
        return (1 - dy) * a + dy * b

    image[valid] = (1 - dz) * plane(z) + dz * plane(z + 1)
    return image, valid


def render(cube, xyz=None):
    """Return a dict ready for np.savez. image and valid are [offset,row,column].

    xyz may replace the sampled grid with a local edit in *original* XYZ
    voxels. The returned rc and segment identify the source anchor only.
    Normals are recomputed. Orientation is geometric, with no ink-side claim.
    """
    row = bc.cases().get(cube.key)
    rr.require(
        row is not None
        and row["available"]
        and tuple(row["origin_zyx"]) == tuple(cube.origin_zyx),
        "Wrong cube or origin.",
    )
    data = rr.check(cube.data, bc.N, row["sha256"])
    volume = np.frombuffer(data, dtype=np.uint8).reshape((bc.SIDE,) * 3)
    edited = xyz is not None
    xyz, normals = geometry(xyz if edited else surface(cube.key))
    origin = np.array(cube.origin_zyx, dtype=np.int64)
    local = xyz - origin[::-1]
    shape = (len(OFFSETS), *xyz.shape[:2])
    image = np.empty(shape, dtype=np.float32)
    valid = np.empty(shape, dtype=bool)
    for i, offset in enumerate(OFFSETS):
        image[i], valid[i] = _trilinear(volume, local + offset * normals)
    return {
        "image": image,
        "valid": valid,
        "offsets": np.array(OFFSETS, dtype=np.int16),
        "xyz": xyz,
        "normals": normals,
        "origin_zyx": origin,
        "rc": np.array(row["rc"]),
        "segment": np.array(row["segment"]),
        "key": np.array(cube.key),
        "edited": np.array(edited),
        "cube_sha256": np.array(row["sha256"]),
    }


def read_xyz(path):
    """Read a single bounded, unpickled NPY, never an archive or object array."""
    path = rr.safe(path)
    limit = MAX_EDGE * MAX_EDGE * 3 * 8 + 16384
    rr.require(
        path.is_file() and path.stat().st_size <= limit, "Missing or oversized NPY."
    )
    with path.open("rb") as f:
        rr.require(f.read(6) == b"\x93NUMPY", "Expected an NPY file.")
    # Map instead of allocating a header-declared shape before validation.
    return np.load(path, allow_pickle=False, mmap_mode="r")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "cube",
        type=Path,
        nargs="?",
        help="Directory with cube.json and cube.u8",
    )
    source.add_argument(
        "--key", default=bc.EXAMPLE, help="Packed key, default 26/16/26"
    )
    parser.add_argument(
        "--xyz", type=Path, help="Optional edited H×W×3 native XYZ .npy"
    )
    parser.add_argument("--out", required=True, type=Path, help="New .npz file")
    args = parser.parse_args()
    try:
        cube = bc.load(args.cube) if args.cube else bc.fixture(args.key)
        stack = render(cube, None if args.xyz is None else read_xyz(args.xyz))
        rr.require(
            stack["valid"].any(),
            "No supported samples. Check the key, origin and XYZ coordinate order.",
        )
        rr.require(args.out.suffix.lower() == ".npz", "Choose an .npz output.")
        stream = BytesIO()
        np.savez_compressed(stream, **stack)
        rr.deposit(args.out, stream.getvalue())
        valid = stack["valid"]
        print(
            json.dumps(
                {
                    "key": cube.key,
                    "edited": bool(stack["edited"]),
                    "shape": list(valid.shape),
                    "offsets": list(OFFSETS),
                    "supported": int(valid.sum()),
                    "unsupported": int((~valid).sum()),
                    "supported_by_layer": valid.sum(axis=(1, 2)).tolist(),
                }
            )
        )
    except (ValueError, OSError, OverflowError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
