"""Check the December w016 grid and pooled pixel centers with Villa's CPU bridge.

Run python cross_native.py /path/to/demo-villa from the project environment.
Only local geometry is read. No CT or ink inputs are needed.
"""

import argparse
import json
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from cross_surface import DEPTH, EXTENT, GRID_NAME, REG, ROOT, controls, positions
from demo import native_grid
from mesh import FILES, load_grid, valid_mask

# Fixed, widely separated control origins. Sweep all five subcell phases.
ORIGINS = tuple(product((200, 685, 1150), (200, 700, 1190)))
CELLS = 27
STEP = 10
SIDE = 128


def patch(reader, folder, grid, header, index, origin):
    r, c = origin
    area = grid[r : r + CELLS + 1, c : c + CELLS + 1]
    if not valid_mask(area).all():
        raise ValueError("Incomplete native interpolation patch")
    xyz, _, meta = native_grid(reader, folder, (*origin, CELLS, STEP))
    n = CELLS * STEP + 1
    if meta != {**header, "raster": [n, n]} or not np.isfinite(xyz).all():
        raise ValueError("Unexpected native raster")
    if not np.array_equal(xyz[::STEP, ::STEP], area):
        raise ValueError("Native integer samples differ from vertices")
    # A 1/10-cell raster includes both k/5 and the desired (k+0.5)/5.
    phase = np.array([index % 5, (2 * index + 1) % 5])
    start = 5 * np.array(origin) + phase
    y, x = 2 * phase
    center = xyz[y + 1 : y + 1 + SIDE * 2 : 2, x + 1 : x + 1 + SIDE * 2 : 2].astype(
        float
    )
    corner = xyz[y : y + SIDE * 2 : 2, x : x + SIDE * 2 : 2].astype(float)
    q, offset = controls(grid, start, size=SIDE)
    line = positions(q, offset, size=SIDE)
    # The 21 planes bracket zero depth. Interpolate at zero to recover
    # the production renderer's actual surface coordinates.
    k = int(np.searchsorted(DEPTH, 0))
    if not 0 < k < len(DEPTH):
        raise ValueError("Depth stack does not bracket the surface")
    target = (DEPTH[k] * line[k - 1] - DEPTH[k - 1] * line[k]) / (
        DEPTH[k] - DEPTH[k - 1]
    )
    error = np.linalg.norm(center - target, axis=-1)
    wrong = np.linalg.norm(corner - target, axis=-1)
    if not np.isfinite(error).all() or error.max() >= 0.003 or np.median(wrong) <= 0.25:
        raise ValueError("Unexpected interpolation error or pixel phase")
    return {
        "control_origin_rc": list(origin),
        "pixel_origin_rc": start.tolist(),
        "xyz_distance_voxels_p50_p95_max": np.percentile(error, [50, 95, 100])
        .round(8)
        .tolist(),
        "corner_instead_of_center_p50_voxels": round(float(np.median(wrong)), 8),
    }


def check(reader):
    folder = ROOT / GRID_NAME
    info = json.loads((ROOT / "grid.json").read_text())
    grid, meta = load_grid(folder)
    xyz, ok, header = native_grid(reader, folder)
    expected = {"shape": info["shape_rc"], "scale": [0.2, 0.2], "uuid": folder.stem}
    if not (
        header == expected
        and header["shape"] == list(grid.shape[:2])
        and meta["scale"] == info["scale"] == header["scale"]
        and meta["uuid"] == header["uuid"]
        and meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and np.array_equal(np.asarray(header["shape"]) * 5, EXTENT)
        and info["canvas_rc"] == list(EXTENT)
    ):
        raise ValueError("Wrong grid identity, scale or output canvas")
    digest = sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest()
    if not (
        digest == info["december_xyz"]
        and np.array_equal(xyz, grid)
        and np.array_equal(ok, valid_mask(grid))
        and (xyz[~ok] == -1).all()
        and int(ok.sum()) == info["december"]
    ):
        raise ValueError("Unexpected vertices, validity or missing sentinel")
    retained = xyz[ok]
    bbox = [retained.min(0).tolist(), retained.max(0).tolist()]
    if not (
        bbox == meta["bbox"] == info["bbox"]
        and (retained < np.asarray(REG["target_shape_zyx"])[::-1]).all()
    ):
        raise ValueError("Incorrect bounding box or target extent")
    patches = [
        patch(reader, folder, grid, header, i, rc) for i, rc in enumerate(ORIGINS)
    ]
    return {
        "reader": "vcr::tifxyz::read + Surface::resample (Linear)",
        "documented_villa_revision": "54e1f07ad8097953035351f4b1db834ee1d59c99",
        "bridge_source_sha256": sha256(
            (ROOT.parents[1] / "demo_villa.cpp").read_bytes()
        ).hexdigest(),
        "metadata": header,
        "bbox_xyz": bbox,
        "canvas_rc": list(EXTENT),
        "file_sha256": {
            name: sha256((folder / name).read_bytes()).hexdigest() for name in FILES
        },
        "xyz_float32_le_sha256": digest,
        "exact_xyz_and_validity": True,
        "valid_vertices": int(ok.sum()),
        "missing_triplets_minus_one": int((~ok).sum()),
        "native_grid_coordinates": "(pixel_rc + 0.5) / 5, sampled on a 0.1-cell native raster",
        "exact_integer_anchors": len(patches) * (CELLS + 1) ** 2,
        "patch_side_pixels": SIDE,
        "minimum_origin_distance_pixels": round(
            min(
                float(
                    np.linalg.norm(
                        np.subtract(a["pixel_origin_rc"], b["pixel_origin_rc"])
                    )
                )
                for a, b in combinations(patches, 2)
            ),
            4,
        ),
        "pixel_centers": len(patches) * SIDE**2,
        "max_xyz_distance_voxels": max(
            t["xyz_distance_voxels_p50_p95_max"][-1] for t in patches
        ),
        "patches": patches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    print(
        json.dumps(
            check(parser.parse_args().reader.resolve()), indent=2, allow_nan=False
        )
    )
