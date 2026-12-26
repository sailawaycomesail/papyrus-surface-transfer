# SPDX-License-Identifier: MIT
"""Inspect a control in an extracted local placement kit. No CT or network."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from math import dist
from pathlib import Path

import numpy as np
import tifffile


def verify(root):
    """Check the pristine archive contents without opening the object store."""
    entries = {}
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if (
            len(digest) != 64
            or name in entries
            or not path.resolve().is_relative_to(root.resolve())
            or not path.is_file()
        ):
            raise ValueError("Invalid entry or missing file in SHA256SUMS")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file {name}")
        entries[name] = digest
    if not {"region_point.py", "surfaces.vcobj", "manifest.json"}.issubset(entries):
        raise ValueError("Incomplete checksum list")
    return len(entries)


def plane(folder, name, digest, shape, dtype):
    raw = (folder / name).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed file {name}")
    value = tifffile.imread(BytesIO(raw), maxworkers=1)
    if value.shape != shape or value.dtype != dtype:
        raise ValueError("Unexpected image dimensions or type")
    return value


def inspect(root, segment, row, column):
    """Read the original export only, independent of any later VC3D edits."""
    data = json.loads((root / "manifest.json").read_bytes())
    if not segment.isdecimal() or len(segment) != 14 or segment not in data["segments"]:
        raise ValueError("Unknown segment. Run --list for available IDs.")
    rec = data["segments"][segment]
    shape = tuple(rec["shape_rc"])
    if not (0 <= row < shape[0] and 0 <= column < shape[1]):
        raise ValueError(f"Use rows 0..{shape[0] - 1} and columns 0..{shape[1] - 1}")
    here = row, column

    def mask(name):
        return plane(
            root / "masks" / segment, name, rec["mask_sha256"][name], shape, np.uint8
        )

    status = int(mask("support.tif")[here])
    clip = bool(mask("clipped.tif")[here])
    topology = mask("topology.tif")
    bits = int(topology[here])
    if clip != bool(bits & 1):
        raise ValueError("Inconsistent clipped mask")
    r, c = np.nonzero(topology & 128)
    i = np.argmin((r - row) ** 2 + (c - column) ** 2)
    target = data["target"]
    if len(target) != 14 or not target.isdecimal():
        raise ValueError("Bad scan identity")
    names = {item["directory"]: item for item in data["grids"]}
    positions = {}
    for model in ("axial", "affine", "profile"):
        name = f"{segment}-{model}-full-on-{target}.tifxyz"
        entry = names[name]
        folder = root / "input" / name
        values = [
            float(plane(folder, k, entry["sha256"][k], shape, np.float32)[here])
            for k in ("x.tif", "y.tif", "z.tif")
        ]
        if bool(status) != all(x >= 0 for x in values) or (
            not status and values != [-1.0] * 3
        ):
            raise ValueError("Point and hole mask disagree")
        positions[model] = values if status else None
    return {
        "sample": data["sample"],
        "target": target,
        "segment": segment,
        "rc": list(here),
        "status": status,
        "meaning": data["legend"]["support.tif"][str(status)],
        "clipped_retained": clip,
        "topology": [
            v
            for k, v in data["legend"]["topology.tif"]["bits"].items()
            if bits & int(k)
        ],
        "nearest_clipped_9x9_center_rc": [int(r[i]), int(c[i])],
        "full_xyz_voxels": positions,
        "separation_um": {
            a + "_" + b: round(data["pitch_um"] * dist(positions[a], positions[b]), 4)
            for a, b in combinations(positions, 2)
        }
        if status
        else None,
        "scope": "Unedited full export. The clipped versions have the same XYZ where retained and holes elsewhere. No signal or sheet check.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Extracted kit directory",
    )
    operation = p.add_mutually_exclusive_group()
    operation.add_argument(
        "--verify",
        action="store_true",
        help="Check all files listed in SHA256SUMS before opening the project",
    )
    operation.add_argument(
        "--list",
        action="store_true",
        help="List segment IDs and example clipped 9x9 centers",
    )
    p.add_argument("segment", nargs="?")
    p.add_argument("row", nargs="?", type=int)
    p.add_argument("column", nargs="?", type=int)
    args = p.parse_args()
    try:
        if (args.list or args.verify) and args.segment is not None:
            p.error("Use --list or --verify alone")
        if args.verify:
            print(verify(args.root), "listed files match SHA256SUMS")
        elif args.list:
            data = json.loads((args.root / "manifest.json").read_bytes())
            print(
                data["sample"], "on", data["target"], "· segment, example row, column"
            )
            for segment, rec in sorted(data["segments"].items()):
                print(segment, *rec["review_center_rc"])
        else:
            if args.column is None:
                p.error("Supply SEGMENT ROW COLUMN or --list")
            print(
                json.dumps(
                    inspect(args.root, args.segment, args.row, args.column),
                    indent=2,
                    allow_nan=False,
                )
            )
    except (OSError, KeyError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
