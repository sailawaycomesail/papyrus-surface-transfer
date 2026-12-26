# SPDX-License-Identifier: MIT
"""Inspect a saved 5 × 5 fine edit on its source CT and nine native XY sections."""

import argparse
import base64
import json
import sqlite3
from pathlib import Path
from zipfile import BadZipFile

import field_return as field
import fine_projection as fine
import fine_return
import fine_view
import numpy as np
from field_return import require
from local_source import digest
from scipy.ndimage import map_coordinates

import fieldmap_geometry as geom
import fieldmap_return as back

TEMPLATE = Path(__file__).with_name("fieldmap.html.in")
SIDE = fine_view.SIDE
DEPTHS = fine_view.DEPTHS
SHAPE = (len(DEPTHS), SIDE, SIDE)


def sample(ct, points):
    """Trilinear samples on complete stencils. Allow a few binary64 spacings at saturation."""
    require(ct.ndim == 3 and ct.dtype == np.uint8, "Use a native byte crop")
    require(
        np.isfinite(points).all()
        and (points >= 0).all()
        and (np.floor(points) + 1 < ct.shape[::-1]).all(),
        "Incomplete stencil in CT crop",
    )
    p = map_coordinates(
        ct,
        np.moveaxis(points[..., ::-1], -1, 0),
        order=1,
        output=np.float64,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    require(
        np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 255 + 16 * np.spacing(255.0)).all(),
        "Sample outside byte range",
    )
    return np.rint(p).astype("u1")


def raster(ct, grid):
    _, xyz = fine_view.rays(grid.astype(float))
    return sample(ct, xyz)


def encode(value):
    return base64.b64encode(value.tobytes()).decode("ascii")


def controls(grid, shape):
    """Certify a unique section at each depth, retaining raw CT on uncertain planes."""
    points = grid.astype(float)
    normals = fine_view.normals(points)
    # A dot product with a fixed unit vector lower-bounds the length of
    # every convex blend of the four normals. Normalization has operator
    # norm 1 / |n| on the tangent plane. Bound the Z derivative and the
    # extra offset relative to the bilinear blend of the shifted corners.
    magnitude = np.abs(np.array(DEPTHS) / 2.215)
    safe = np.ones(len(DEPTHS), dtype=bool)
    for i, j in np.ndindex(4, 4):
        p = points[i : i + 2, j : j + 2]
        n = normals[i : i + 2, j : j + 2]
        axis = fine_view.unit(n.mean(axis=(0, 1)))
        floor = float(np.min(n @ axis)) - 1e-12
        require(floor > 0, "Inconsistent patch normals")
        slope = np.linalg.norm(n[1] - n[0], axis=1).max()
        safe &= np.min(p[1, :, 2] - p[0, :, 2]) > magnitude * slope / floor + 1e-9
        for k, depth in enumerate(DEPTHS):
            # The simple radius bound suffices for every unedited 24-voxel halo.
            margin = magnitude[k] + 1e-9
            if np.all(p >= margin) and np.all(p + margin + 1 < shape[::-1]):
                continue
            halo = magnitude[k] * (1 - floor) + 1e-9
            q = p + n * (depth / 2.215)
            safe[k] &= np.all(q >= halo) and np.all(q + halo + 1 < shape[::-1])
    return [points.tolist(), normals.tolist(), safe.tolist()]


def trace_planes(ref, length):
    center = int(np.rint(ref[2, 2, 2]))
    step = min(28, center // 4, (length - 1 - center) // 4)
    require(step > 0, "No room for nine native sections")
    return (center + np.arange(-4, 5) * step).tolist()


def check_edit(root, edit, expected, include_rim):
    """Read only a saved revision which survives both independent placement checks."""
    root, edit = map(Path, (root, edit))
    reports = [
        back.apply(root, edit, geom.ROOT, expected, m, include_rim=include_rim)
        for m in geom.METHODS
    ]
    _, spec, _, ref = back.read(fine.check_path(root), geom.ROOT, expected)
    local, _, _ = fine_return.local_edit(spec, edit)
    xyz_hash = digest(local.tobytes())
    require(
        all(q["local_edit"]["edit_xyz_sha256"] == xyz_hash for q in reports),
        "Edit changed while reading",
    )
    cycle = max(
        q["checks"][k]
        for q in reports
        for k in ("max_december_cycle_fine_voxels", "max_historical_cycle_fine_voxels")
    )
    return spec, ref, local, cycle, reports


def site(spec, ref, base, zs, xy):
    require(
        xy.shape == (9, *spec["shape_zyx"][1:])
        and xy.dtype == np.uint8
        and zs == trace_planes(ref, spec["shape_zyx"][0])
        and base.shape == SHAPE
        and base.dtype == np.uint8,
        "Reference raster mismatch",
    )
    return {
        "trial": spec["center_rc"],
        "scale": float(fine_view.SCALE),
        "phase": float(fine_view.PHASE),
        "shape": spec["shape_zyx"],
        "origin": spec["origin_xyz"][::-1],
        "base": encode(base),
        "z": zs[4] + spec["origin_xyz"][2],
        "paired": {
            "layers": encode(xy),
            "zs": zs,
            "base": controls(ref, spec["shape_zyx"]),
            "variants": {},
        },
    }


def add_edit(site_data, key, ref, edited, base, after, cycle):
    require(after.shape == SHAPE and after.dtype == np.uint8, "Edited raster mismatch")
    motion = np.linalg.norm(edited.astype(float) - ref, axis=-1)
    diff = after.astype(int) - base
    site_data["paired"]["variants"][key] = {
        "controls": controls(edited, site_data["shape"]),
        "stack": encode(after),
        "peak": float(motion.max()),
        "err": float(cycle),
        "scale": int(np.abs(diff).max()),
        "count": int(np.count_nonzero(diff)),
        "moved": int(np.count_nonzero(motion)),
    }


def page(data):
    """Embed only the numeric arrays and selected safe labels, never paths or authors."""
    template = TEMPLATE.read_text(encoding="utf-8")
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    require(
        template.count("__DATA__") == 1 and "<" not in text and ">" not in text,
        "Unsafe HTML data",
    )
    return template.replace("__DATA__", text).encode()


def review(root, edit, expected, include_rim=False):
    spec, ref, local, cycle, reports = check_edit(root, edit, expected, include_rim)
    root = fine.check_path(root)
    fine.check_path(root / "ct.zarr")
    ct = field.volume(root, spec)
    base = raster(ct, ref)
    after = raster(ct, local)
    zs = trace_planes(ref, len(ct))
    data = site(spec, ref, base, zs, ct[zs])
    add_edit(data, "custom", ref, local, base, after, cycle)
    return page({spec["segment"]: data}), {
        "segment": spec["segment"],
        "center_rc": spec["center_rc"],
        "changed_controls": reports[0]["changed"],
        "edit_xyz_sha256": reports[0]["local_edit"]["edit_xyz_sha256"],
        "max_cycle_voxels": cycle,
        "base_sha256": digest(base.tobytes()),
        "after_sha256": digest(after.tobytes()),
        "changed_pixels": int(np.count_nonzero(after != base)),
    }


def write(root, edit, expected, output, include_rim=False):
    root, edit, output = map(Path, (root, edit, output))
    fine_return._paths(geom.ROOT, output, root, edit)
    require(output.suffix == ".html", "Choose a new .html file outside the field")
    body, report = review(root, edit, expected, include_rim)
    with output.open("xb") as f:
        f.write(body)
    return {**report, "bytes": len(body), "sha256": digest(body)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("field", type=Path)
    cli.add_argument(
        "edit", type=Path, help="Untrimmed TIFXYZ export or closed surface store"
    )
    cli.add_argument(
        "--expected", required=True, help="Trusted field.json SHA-256 before editing"
    )
    cli.add_argument(
        "--include-rim", action="store_true", help="Allow a checked boundary edit"
    )
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    try:
        print(
            json.dumps(
                write(a.field, a.edit, a.expected, a.output, a.include_rim), indent=2
            )
        )
    except (
        KeyError,
        ValueError,
        OSError,
        sqlite3.Error,
        BadZipFile,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
