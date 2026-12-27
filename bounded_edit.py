# SPDX-License-Identifier: MIT
"""Replay a brush edit from inspect.html on its original dense surface."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import bounded_ct as bc
import bounded_render as br
import range_recovery as rr

FORMAT = "papyrus-surface-edit-1"
EXAMPLE = {
    "format": FORMAT,
    "key": bc.EXAMPLE,
    "center_rc": [32, 32],
    "height_voxels": 1,
    "radius_pixels": 12,
}


def shift(original, row, col, height, radius):
    """Return an edited XYZ grid. All displacements use the original unit normals."""
    xyz, unit = original["xyz"], original["normals"]
    rr.require(
        xyz.shape == unit.shape == (65, 65, 3),
        "Expected the original 65 by 65 surface.",
    )
    rr.require(
        all(type(t) is int and 0 <= t < 65 for t in (row, col))
        and type(radius) is int
        and 4 <= radius <= 28
        and type(height) in (int, float)
        and -4 <= height <= 4
        and (height * 2) % 1 == 0,
        "Expected integer row/column 0..64, integer radius 4..28 and half-voxel steps within ±4.",
    )
    good = np.isfinite(unit).all(axis=-1) & np.isfinite(xyz).all(axis=-1)
    rr.require(good[row, col], "No valid normal at brush center.")
    y, x = np.ogrid[:65, :65]
    weight = np.maximum(0, 1 - ((y - row) ** 2 + (x - col) ** 2) / radius**2)
    delta = height * weight**2
    moved = good & (delta != 0)
    edited = xyz.copy()
    edited[moved] += delta[moved, None] * unit[moved]
    return edited


def replay(recipe):
    rr.require(
        type(recipe) is dict
        and recipe.keys() == EXAMPLE.keys()
        and recipe["format"] == FORMAT
        and isinstance(recipe["key"], str)
        and type(recipe["center_rc"]) is list
        and len(recipe["center_rc"]) == 2,
        "Unrecognized edit. Use Save edit in the offline viewer.",
    )
    cube = bc.fixture(recipe["key"])
    original = br.render(cube)
    row, col = recipe["center_rc"]
    xyz = shift(original, row, col, recipe["height_voxels"], recipe["radius_pixels"])
    after = br.render(cube, xyz)
    after.update(
        original_image=original["image"],
        original_valid=original["valid"],
        edit_json=np.array(json.dumps(recipe, sort_keys=True, allow_nan=False)),
    )
    return after


def read(path):
    path = rr.safe(path)
    rr.require(
        path.is_file() and path.stat().st_size <= 4096, "Expected a small edit JSON."
    )

    def unique(pairs):
        rr.require(len(dict(pairs)) == len(pairs), "Duplicate field.")
        return dict(pairs)

    with path.open("rb") as stream:
        return json.loads(stream.read(4097), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recipe", nargs="?", type=Path, help="Save edit JSON. Default is Try +1 voxel."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New NPZ with before and after surfaces.",
    )
    args = parser.parse_args()
    try:
        recipe = read(args.recipe) if args.recipe else EXAMPLE
        result = replay(recipe)
        rr.require(args.out.suffix.lower() == ".npz", "Choose an .npz output.")
        stream = BytesIO()
        np.savez_compressed(stream, **result)
        rr.deposit(args.out, stream.getvalue())
        r, c = recipe["center_rc"]
        valid = result["valid"]
        was = result["original_valid"]

        def center(name):
            v = result[name][4, r, c]
            return f"{v:.4f}" if np.isfinite(v) else "unsupported"

        print(
            f"Key {recipe['key']}, brush center ({r}, {c}) at offset 0: {center('original_image')} -> {center('image')}"
        )
        print(
            f"Nine layers, gained {(valid & ~was).sum()} samples, lost {(was & ~valid).sum()}."
        )
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
