"""Offline verification of the December PHerc0814 grid with Villa's demo-villa CPU bridge.

Pass --from-t2 to compare against a fresh transfer of the pinned, cached 9.362 µm
grid. The default needs only the public result and the reader built as in DEMO.md.
"""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from cross_native import CELLS, SIDE, patch
from ct import CACHE
from demo import native_grid
from mesh import FILES, RESULTS, load_grid, read_registration, valid_mask
from replica_geometry import EXTENT, ROOT, SAMPLE, SHAPE, T2

NAME = "PHerc0814-46527-20261223201937.tifxyz"
# Generated independently by the selected model applied directly to the published t2.
XYZ_SHA = "b15ba74d4346668c3bf96b85398a17cfb44707f58134ff48ccd92c0aec0dd9db"
ORIGINS = (
    (104, 102),
    (46, 331),
    (60, 591),
    (196, 71),
    (196, 331),
    (161, 567),
    (341, 71),
    (311, 316),
    (259, 485),
)


def from_t2():
    from transfer import mapping, move

    sources = json.loads((ROOT / "sources.json").read_text())
    for k in FILES:
        if sha256((CACHE / T2 / k).read_bytes()).hexdigest() != sources[T2 + k]:
            raise ValueError("Changed t2 geometry")
    source, _ = load_grid(CACHE / T2)
    reg, method, f = mapping(SAMPLE)
    if (reg["old_id"], reg["new_id"], method) != (
        "20250804134230",
        "20261223201937",
        "smooth",
    ):
        raise ValueError("Different registration")
    return move(source, reg, f)[0]


def check(reader, folder=ROOT / NAME, recompute=False):
    grid, meta = load_grid(folder)
    xyz, ok, header = native_grid(reader, folder)
    if not (
        header == {"shape": list(SHAPE), "uuid": Path(NAME).stem, "scale": [0.2, 0.2]}
        and meta["scale"] == header["scale"]
        and meta["uuid"] == header["uuid"]
        and meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and np.array_equal(np.asarray(SHAPE) * 5, EXTENT)
    ):
        raise ValueError("Wrong December surface or pooled canvas")
    digest = sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest()
    if not (
        digest == XYZ_SHA
        and np.array_equal(grid, xyz)
        and np.array_equal(ok, valid_mask(grid))
        and int(ok.sum()) == 175568
        and (grid[~ok] == -1).all()
    ):
        raise ValueError("Invalid vertices, missing sentinel or grid digest")
    reg = read_registration(SAMPLE)
    retained = xyz[ok]
    if not (
        reg["new_id"] == "20261223201937"
        and (retained < np.array(reg["target_shape_zyx"])[::-1]).all()
        and [retained.min(0).tolist(), retained.max(0).tolist()] == meta["bbox"]
    ):
        raise ValueError("Wrong volume or surface bounds")
    if recompute and not np.array_equal(xyz, from_t2()):
        raise ValueError("Fresh t2 transfer mismatch")
    cuts = [patch(reader, folder, grid, header, i, rc) for i, rc in enumerate(ORIGINS)]
    return {
        "reader": "vcr::tifxyz::read + Surface::resample (Linear)",
        "documented_villa_revision": "54e1f07ad8097953035351f4b1db834ee1d59c99",
        "bridge_source_sha256": sha256(
            (RESULTS.parent / "demo_villa.cpp").read_bytes()
        ).hexdigest(),
        "metadata": header,
        "bbox_xyz": meta["bbox"],
        "canvas_rc": list(EXTENT),
        "file_sha256": {
            name: sha256((folder / name).read_bytes()).hexdigest() for name in FILES
        },
        "xyz_float32_le_sha256": digest,
        "exact_xyz_and_validity": True,
        "fresh_t2_readback_checked": recompute,
        "valid_vertices": int(ok.sum()),
        "missing_triplets_minus_one": int((~ok).sum()),
        "native_grid_coordinates": "(pixel_rc + 0.5) / 5, sampled on a 0.1-cell native raster",
        "exact_integer_anchors": len(cuts) * (CELLS + 1) ** 2,
        "patch_side_pixels": SIDE,
        "pixel_centers": len(cuts) * SIDE**2,
        "minimum_origin_distance_pixels": round(
            min(
                float(
                    np.linalg.norm(
                        np.subtract(a["pixel_origin_rc"], b["pixel_origin_rc"])
                    )
                )
                for a, b in combinations(cuts, 2)
            ),
            4,
        ),
        "max_xyz_distance_voxels": max(
            t["xyz_distance_voxels_p50_p95_max"][-1] for t in cuts
        ),
        "patches": cuts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("--grid", type=Path, default=ROOT / NAME)
    parser.add_argument("--from-t2", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.reader.resolve(), args.grid, args.from_t2),
            indent=2,
            allow_nan=False,
        )
    )
