# SPDX-License-Identifier: MIT
"""Independent geometry and interpolation check of the single-Y-row repair.

Coordinates come from the pinned original mesh. The utility never imports
the scripts which produce the modified volume or render the comparison.
"""

import argparse
import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile
from marker_geometry import check, read_archive, read_json, truth, xyz_hash
from scipy.ndimage import map_coordinates

ROW_SHA = "57491363ff644014c8f05bc7e335d8c5e924b85f02789ab2d7ddb578906cd2c7"
CT_SHA = "9c93352e0d8025506e3361cf77a367a1c8cb42256da88ad308a7dea959f19140"
ORIGINAL_SHA = "38b3b8e4de86ce0bf2ffd003ab0dcf77f31807367bb4d9a8e5ad0cf352f3892f"
GLOBAL = np.array([4602, 2770, 22225])
LOWER = np.array([4602, 2769, 22225])


def actual(expanded, orig, volume, ct):
    # Independently decode the raw 64-cubed blocks and compare every voxel.
    store = expanded / "ct.zarr"
    mesh = expanded / "local.tifxyz"
    raw = read_json(store / ".zarray")
    check(
        raw["chunks"] == [64] * 3 and raw["shape"] == [144, 113, 144],
        "unexpected layout",
    )
    shadow = np.empty((192, 128, 192), np.uint8)
    for block in itertools.product(range(3), range(2), range(3)):
        key = ".".join(map(str, block))
        shadow[tuple(slice(64 * i, 64 * (i + 1)) for i in block)] = np.fromfile(
            store / key, np.uint8
        ).reshape(64, 64, 64)
    check(np.array_equal(shadow[:144, :113, :144], ct), "expanded source disagreement")
    coords = read_json(mesh / "meta.json")
    meta = read_json(store / "meta.json")
    check(
        meta["uuid"] != volume
        and coords["coordinates"] == {"volume_uuid": meta["uuid"], "scale_factor": 1.0},
        "binding",
    )
    check(
        coords["uuid"] != "381b1dae-4fc3-5cf4-9768-13dae2b56eb4",
        "same surface identity",
    )
    new = np.stack([tifffile.imread(mesh / f"{k}.tif") for k in "xyz"], axis=-1).astype(
        float
    )
    check(np.array_equal(orig + GLOBAL, new + LOWER), "shifted parent locations")
    return new


def corners(raw, xyz, intensity, scan_y):
    # Four ZX corner values and the interpolated intensity on a specific native Y plane.
    x, _, z = xyz
    x0, z0 = math.floor(x), math.floor(z)
    found = [[int(raw[k, j]) for j in (x0, x0 + 1)] for k in (z0, z0 + 1)]
    weights = [
        (1 - abs(x - j)) * (1 - abs(z - k)) for k in (z0, z0 + 1) for j in (x0, x0 + 1)
    ]
    plane = math.fsum(
        a * b
        for a, b in zip(weights, itertools.chain.from_iterable(found), strict=True)
    )
    return {"y": scan_y, "zx": found, "weight": intensity, "interpolated": plane}


def assess(archive, rowfile, expanded, complete, base):
    grid, _, volume, ct = read_archive(archive)
    check(sha256(ct.tobytes()).hexdigest() == ORIGINAL_SHA, "original coverage")
    row = rowfile.read_bytes()
    check(sha256(row).hexdigest() == ROW_SHA, "wrong supplement")
    extension = np.frombuffer(row, np.uint8).reshape(144, 144)
    full = np.concatenate((extension[:, None, :], ct), axis=1)
    check(sha256(full.tobytes()).hexdigest() == CT_SHA, "wrong reconstruction")
    new = actual(expanded, grid, volume, full)
    _surface, rays, flags, old = truth(grid, ct, False)
    expanded_xyz = rays + GLOBAL - LOWER
    # Avoid double-rounding vertices by using local translation instead of a
    # parent-index round trip in the actual intensity calculation.
    local = rays + (GLOBAL - LOWER)
    check(np.max(abs(expanded_xyz - local)) < 5e-12, "parent-coordinate disagreement")
    ref = map_coordinates(
        full.astype(float),
        np.moveaxis(local[..., ::-1], -1, 0),
        order=1,
        mode="constant",
        cval=np.nan,
    )
    (d, valid, states) = [
        tifffile.imread(complete / "strip" / (v + ".tif")).reshape(ref.shape)
        for v in ("depth", "valid", "status")
    ]
    check(
        np.all(valid == 1) and np.all(states == 2) and np.isfinite(d).all(),
        "repair incomplete",
    )
    check(
        not (complete / "markers.json").exists()
        and not read_json(complete / "sites.json")["issues"],
        "stale repaired markers",
    )
    err = abs(ref - d)
    check(np.max(err) <= 1 / 65536, "SciPy error")
    check(np.isfinite(ref).all(), "non-finite reference")
    original = tifffile.imread(base / "strip" / "depth.tif").reshape(ref.shape)
    check(np.array_equal(np.isfinite(original), flags == 2), "wrong baseline support")
    check(np.nanmax(abs(original - old)) <= 1 / 65536, "unexpected baseline values")
    check(
        original[flags == 2].tobytes() == d[flags == 2].tobytes(),
        "previous values changed",
    )
    recovered = []
    for i, r, c in np.argwhere(flags == 3).tolist():
        xyz = rays[i, r, c]
        check(i == 2 and -1 < xyz[1] < 0, "expected depth +34, low Y")
        weight = float(-xyz[1])
        a = corners(extension, xyz, weight, 2769)
        b = corners(ct[:, 0], xyz, 1 - weight, 2770)
        predicted = weight * a["interpolated"] + (1 - weight) * b["interpolated"]
        check(abs(predicted - ref[i, r, c]) <= 1e-9, "eight-corner disagreement")
        recovered.append(
            {
                "offset": 34,
                "row": r,
                "column": c,
                "scan_xyz": (xyz + GLOBAL).tolist(),
                "xyz_original": xyz.tolist(),
                "xyz_extended": local[i, r, c].tolist(),
                "corners": [a, b],
                "calculated": predicted,
                "rendered": float(d[i, r, c]),
                "zero_pad": (1 - weight) * b["interpolated"],
                "edge_repeat": b["interpolated"],
                "scipy_abs_delta": float(abs(predicted - ref[i, r, c])),
            }
        )
    check(len(recovered) == 14, "expected 14 new samples")
    data = {
        "old_xyz_sha256": xyz_hash(grid),
        "new_xyz_sha256": xyz_hash(new),
        "parent_coordinates_exact": True,
        "unchanged_bytes": int((flags == 2).sum()) * 4,
        "unchanged_positions": int((flags == 2).sum()),
        "new_samples": len(recovered),
        "expanded_samples": int(ref.size),
        "max_abs_scipy": float(err.max()),
        "max_abs_scipy_new": float(err[flags == 3].max()),
        "max_abs_corner_to_scipy": max(r["scipy_abs_delta"] for r in recovered),
    }
    for name in ["zero_pad", "edge_repeat"]:
        a = np.array([abs(q[name] - q["calculated"]) for q in recovered])
        data[name] = {
            "changed": int(np.count_nonzero(a.astype("f4"))),
            "min_abs": float(a.min()),
            "median_abs": float(np.median(a)),
            "max_abs": float(a.max()),
            "at_least_one": int(np.sum(a >= 1)),
        }
    data["new_min"] = min(q["rendered"] for q in recovered)
    data["new_max"] = max(q["rendered"] for q in recovered)
    data["new_points"] = recovered
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "rowfile", "expanded", "complete", "base"):
        parser.add_argument(name, type=Path)
    result = assess(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
