# SPDX-License-Identifier: MIT
"""Export one verified PHerc0343P cube as a calibrated TIFF stack and offset.json."""

import argparse
import json
from pathlib import Path
from struct import pack

import bounded_ct as bc
import range_recovery as rr


def _stack(voxels):
    """Classic little-endian TIFF. One uncompressed grayscale strip per Z page."""
    n = bc.SIDE
    # All pixel planes must be contiguous, including for readers that only
    # consult ImageJ's first-page description. The IFD chain also stands alone.
    desc = (
        f"ImageJ=1.54\nimages={n}\nslices={n}\nunit=um\nspacing=8.64\nloop=false\n\x00"
    ).encode("ascii")
    header = pack("<2sHI", b"II", 42, 8)
    # Each IFD has a 2-byte count, 12-byte entries and a 4-byte link.
    # Page zero has one extra entry for the null-terminated description.
    entry_count = 13
    size = 6 + 12 * entry_count
    resolution = len(header) + n * size + 12
    description = resolution + 8
    pixels = (description + len(desc) + 3) & ~3
    out = bytearray(header)
    for z in range(n):
        # Tag, field type, count, value or offset. SHORT=3, LONG=4, RATIONAL=5.
        fields = [
            (256, 4, 1, n),
            (257, 4, 1, n),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, pixels + z * n * n),
            (277, 3, 1, 1),
            (278, 4, 1, n),
            (279, 4, 1, n * n),
            (282, 5, 1, resolution),
            (283, 5, 1, resolution),
            (296, 3, 1, 1),
            (339, 3, 1, 1),
        ]
        if z == 0:
            fields.insert(5, (270, 2, len(desc), description))
        out += pack("<H", len(fields))
        for field in fields:
            out += pack("<HHII", *field)
        out += pack("<I", len(out) + 4 if z + 1 < n else 0)
    rr.require(len(out) == resolution, "Invalid TIFF directory size.")
    out += pack("<II", 25, 216)  # 25/216 pixels per micron = 8.64 microns per pixel
    out += desc
    out += bytes(pixels - len(out))
    return bytes(out) + voxels


def _pair(cube):
    """Recheck both the immutable bytes and the coordinate frame."""
    row = bc.cases().get(cube.key)
    rr.require(
        row is not None
        and row["available"]
        and tuple(row["origin_zyx"]) == tuple(cube.origin_zyx)
        and cube.sha256 == row["sha256"],
        "Wrong cube or origin.",
    )
    cube = bc.Cube(cube.key, cube.data)
    stack = _stack(cube.data)
    point = row["xyz"][::-1]
    local = cube.local_zyx(point)

    def pixel(global_zyx):
        z, y, x = cube.local_zyx(global_zyx)
        return {
            "page": z + 1,
            "x": x,
            "y": y,
            "global_zyx": global_zyx,
            "raw": cube.value(global_zyx),
        }

    meta = {
        "file": "cube.tif",
        "sha256": rr.sha(stack),
        "sha256_zyx_c_uint8": cube.sha256,
        "level_zero": rr.BASE,
        "native_key": cube.key,
        "training_index": row["train_index"],
        "origin_zyx": list(cube.origin_zyx),
        "shape_zyx": [bc.SIDE] * 3,
        "last_zyx_inclusive": [i + bc.SIDE - 1 for i in cube.origin_zyx],
        "spacing_um_zyx": [8.64] * 3,
        "dtype": "uint8",
        "coordinates": "Global ZYX = origin_zyx + [page - 1, y, x]. Pages start at 1. Pixels start at 0.",
        "readout": "pixel is nearest to the vertex. lower_corner starts the 2 x 2 x 2 interpolation window.",
        "pixel": pixel([int(p + 0.5) for p in point]),
        "lower_corner": pixel([int(p) for p in point]),
        "vertex": {
            "segment": row["segment"],
            "row_column": row["rc"],
            "global_xyz": row["xyz"],
            "local_zyx": list(local),
            "trilinear": cube.sample(point),
        },
        "scope": "Historical training crop only. Never install as a native Zarr block.",
        "credit": bc.CREDIT,
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
    }
    encoded = (
        json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return stack, encoded


def tiff(cube):
    """TIFF bytes ending in the exact input voxels (the final 262144 bytes)."""
    return _pair(cube)[0]


def sidecar(cube):
    """UTF-8 JSON bytes for the corresponding cube.tif."""
    return _pair(cube)[1]


def export(cube, folder):
    """Validate before creating a new folder. Return the offset record."""
    stack, encoded = _pair(cube)
    target = rr.safe(folder)
    target.mkdir()
    rr.deposit(target / "cube.tif", stack)
    rr.deposit(target / "offset.json", encoded)
    return json.loads(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cube", type=Path, help="Directory with cube.json and cube.u8")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        result = export(bc.load(args.cube), args.out)
        print(
            json.dumps({"file": str(args.out / "cube.tif"), "pixel": result["pixel"]})
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
