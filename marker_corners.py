# SPDX-License-Identifier: MIT
"""Check the 14 newly supported PHerc1447 samples without the strip renderer.

After marker_replay.py --output trial, run python marker_corners.py trial.
Data from the Vesuvius Challenge and contributors under CC BY-NC 4.0.
See DATA.md. Prepared with OpenAI Codex.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import tifffile

GRID = "362bce055f38c091accb03b0547671d6e569dd108176de37d98299b81e5eb546"
CT = "9c93352e0d8025506e3361cf77a367a1c8cb42256da88ad308a7dea959f19140"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arrays(folder):
    mesh = folder / "source" / "inputs" / "local.tifxyz"
    g = np.stack([tifffile.imread(mesh / f"{k}.tif") for k in "xyz"], axis=-1)
    require(
        hashlib.sha256(g.astype("<f4").tobytes()).hexdigest() == GRID, "Wrong geometry"
    )
    data = np.empty((192, 128, 192), np.uint8)
    for index in itertools.product(range(3), range(2), range(3)):
        key = ".".join(map(str, index))
        path = folder / "extended" / "ct.zarr" / key
        tile = np.frombuffer(path.read_bytes(), np.uint8).reshape(64, 64, 64)
        data[tuple(slice(64 * i, 64 * i + 64) for i in index)] = tile
    crop = data[:144, :113, :144]
    require(hashlib.sha256(crop.tobytes()).hexdigest() == CT, "Wrong extended volume")
    return g.astype(float), crop


def check(folder):
    g, ct = arrays(folder)
    # Finite differences at every original control. A full grid with unit spacing.
    dr, dc = np.gradient(g, axis=(0, 1))
    normal = np.cross(dc, dr)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # Independent tensor-product linear basis on the original 5-by-5 grid.
    basis = np.maximum(0, 1 - abs(np.arange(81)[:, None] / 20 - np.arange(5)))

    def expand(grid):
        return np.einsum("ia,jb,abk->ijk", basis, basis, grid)

    unit = expand(normal)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    xyz = expand(g) + 34 * unit
    affected = xyz[..., 1] < 0
    old, new = (
        tifffile.imread(folder / m / "strip" / "depth.tif")[2]
        for m in ("full", "expanded")
    )
    require(
        np.array_equal(affected, ~np.isfinite(old)) and affected.sum() == 14,
        "Different coverage",
    )
    require(
        np.isfinite(new).all() and new[~affected].tobytes() == old[~affected].tobytes(),
        "Earlier data changed",
    )
    rows = []
    for r, c in np.argwhere(affected).tolist():
        x, y, z = xyz[r, c]
        require(
            -1 < y < 0 and 0 <= x < 143 and 0 <= z < 143,
            "Expected only a lower Y crossing",
        )
        x0, z0 = int(x), int(z)
        # The translated coordinate is y+1. The new row receives weight -y.
        wx, wz = x - x0, z - z0
        weights = np.outer([1 - wz, wz], [1 - wx, wx])
        extra, edge = [
            float((weights * ct[z0 : z0 + 2, j, x0 : x0 + 2]).sum()) for j in (0, 1)
        ]
        real = -y * extra + (1 + y) * edge
        observed = float(new[r, c])
        require(
            abs(real - observed) <= 1 / 65536,
            "New sample differs from its eight-corner calculation",
        )
        rows.append(
            {
                "row_col": [r, c],
                "original_xyz": [x, y, z],
                "extra_row_weight": -y,
                "trilinear": real,
                "float32": observed,
                "zero_row": (1 + y) * edge,
                "repeated_edge_row": edge,
            }
        )
    result = {
        "checked": len(rows),
        "max_render_error": max(abs(v["trilinear"] - v["float32"]) for v in rows),
    }
    for key in ("zero_row", "repeated_edge_row"):
        error = np.array([abs(v[key] - v["trilinear"]) for v in rows])
        result[key] = {
            "median_abs": float(np.median(error)),
            "max_abs": float(np.max(error)),
            "changed": int(np.count_nonzero(error)),
            "at_least_one": int((error >= 1).sum()),
        }
    return {**result, "samples": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    print(json.dumps(check(parser.parse_args().replay), indent=2, allow_nan=False))
