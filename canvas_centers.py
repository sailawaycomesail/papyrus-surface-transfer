"""Compare continuous UV interpolation to Villa's native lookup at 78 PHerc0009B sites.

From the project root, see CANVAS_VILLA.md for usage. No label or CT files
are needed. OpenAI Codex agents implemented this check. Vesuvius Challenge
geometry and its derivatives are CC BY-NC 4.0. See DATA.md and LICENSE.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from canvas_villa import (
    ARRAYS,
    PIN,
    array_digest,
    check,
    verified_meshes,
    verify_python,
)

PLAN = "6a4829502ca08da77519fc6ab09d740f72076ba0f1d9444660e181f2a6c5933e"
INDICES = "b71ec8dd158305c809c42ae42703ddd5a3f6dc5bab523da767994e0de3887676"


def interpolate(field, position):
    """Continuous source stored-grid row and column from the four t2 vertices."""
    r, c = np.floor(position).astype(int)
    y, x = position - [r, c]
    valid = field["valid"][r : r + 2, c : c + 2]
    check(valid.shape == (2, 2) and valid.all(), "Missing correspondence corner")
    return np.array(
        [
            np.array([1 - y, y])
            @ field[key][r : r + 2, c : c + 2]
            @ np.array([1 - x, x])
            for key in ("rows", "cols")
        ]
    )


def evaluate(field, origins, src, dst):
    from vc_reader.resident import sample_field_tile
    from vesuvius.tifxyz_label_transfer.core import SurfaceMapper
    from vesuvius.tifxyz_label_transfer.native import NativeRasterizer

    sf = np.array(src.full_resolution_shape)
    tf = np.array(dst.full_resolution_shape)
    for key, shape in (
        ("source_stored", src.shape),
        ("target_stored", dst.shape),
        ("source_full", sf),
        ("target_full", tf),
    ):
        np.testing.assert_array_equal(field[key], shape)
    radius = float(field["max_distance"])
    mapper = SurfaceMapper(src, index_max_distance=radius)
    raster = NativeRasterizer(
        target_fields=(dst.x, dst.y, dst.z),
        target_valid=dst.valid,
        source_fields=(mapper.tx, mapper.ty, mapper.tz),
        source_valid=src.valid,
        uv_rows=field["rows"],
        uv_cols=field["cols"],
        uv_valid=field["valid"],
        label_shape=tuple(sf),
        output_shape=tuple(tf),
        max_distance=radius,
    )
    errors, offsets, distances, indices = [], [], [], []
    for origin in origins:
        # The 128 x 128 level-2 window center lies between four full pixels.
        point = 4 * (origin + 64)
        r, c = map(int, point)
        bounds = (r - 1, r + 1, c - 1, c + 1)
        g = point * np.array(dst.shape) / tf
        check(
            np.all(abs(g - g.round()) > 0.5 * np.array(dst.shape) / tf),
            "Native tile crosses a cell boundary",
        )
        direct = interpolate(field, g) * sf / np.array(src.shape)
        tile = raster.rasterize(bounds)
        check(
            tile.measured_pixels == 4
            and (tile.validity == 255).all()
            and np.isfinite(tile.distances).all(),
            "Expected four measured pixels",
        )
        # The stock linear sampler returns pre-floor lookups at the four pixel centers.
        samples = []
        for key in ("rows", "cols"):
            uv, valid = sample_field_tile(
                field[key], field["valid"], tuple(tf), *bounds
            )
            check(valid.all(), "Invalid native linear interpolation")
            samples.append(uv)
        uv = np.stack(samples, axis=-1)
        scaled = uv * sf.astype(np.float32) / np.array(src.shape, dtype=np.float32)
        expected = np.stack(np.unravel_index(tile.source_indices, tuple(sf)), axis=-1)
        np.testing.assert_array_equal(np.floor(scaled).astype(int), expected)
        indices.append(tile.source_indices)
        distances.append(tile.distances)
        offsets.append(direct - point)
        errors.append(np.linalg.norm(scaled.astype(float).mean(axis=(0, 1)) - direct))

    digest = sha256(np.asarray(indices, dtype="<i8").tobytes(order="C")).hexdigest()
    check(digest == INDICES, f"Native lookup differs from the pinned run ({digest})")
    check(max(errors) < 0.01, "Continuous center mismatch at or above 0.01 full pixel")
    return {
        "villa": PIN,
        "fields": len(origins),
        "measured_pixels": int(np.size(indices)),
        "floor_matches": int(np.size(indices)),
        "indices_sha256": digest,
        "max_center_error_full_pixels": float(max(errors)),
        "median_center_error_full_pixels": float(np.median(errors)),
        "max_corner_distance_voxels": float(np.max(distances)),
        "median_source_minus_t2_full_rc": np.median(offsets, axis=0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True, help="populated geometry cache")
    p.add_argument("--uv", type=Path, default=Path("results/canvas/uv.npz"))
    p.add_argument("--plan", type=Path, default=Path("results/nine/plan.json"))
    args = p.parse_args()
    raw = args.plan.read_bytes()
    check(sha256(raw).hexdigest() == PLAN, "Unexpected plan.json")
    origins = np.array([f["origin"] for f in json.loads(raw)["fields"]], dtype=int)
    check(
        origins.shape == (78, 2) and len(np.unique(origins, axis=0)) == 78,
        "Expected 78 distinct field origins",
    )
    with np.load(args.uv, allow_pickle=False) as archive:
        field = dict(archive)
    check(array_digest(field) == ARRAYS, "Unexpected decoded UV field")
    verify_python()
    from vesuvius.tifxyz_label_transfer.io import load_surface

    old, replacement = verified_meshes(args.cache)
    with (
        load_surface(old, use_mask=False) as src,
        load_surface(replacement, use_mask=False) as dst,
    ):
        print(json.dumps(evaluate(field, origins, src, dst), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
