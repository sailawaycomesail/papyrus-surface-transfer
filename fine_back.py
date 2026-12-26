# SPDX-License-Identifier: MIT
"""Lift a fine-field edit into the full fine, historical and December meshes."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_return as field
import fine_projection as fine
import fine_return
import numpy as np
import shift_return
from field_return import require
from fine_projection import SAMPLE, SEG
from local_source import digest, grid, scan
from shift_measure import transfer
from shift_return import motion_norm

FIELD_PIN = "e95d1289f0ee1193f346eddcc9133204de1b05a70761f7de883174c0df614e2c"
STROKE_PIN = "985c5cfea996db670878700b9a5bdb79fb2dee266bd31f338d28b1ff83d7cd92"
PATCH = np.s_[83:88, 73:78]
TOLERANCE = 0.003  # native fine voxels, after storage and reprojection
OPTIONS = ("profile", "axial")


def linear_part(t):
    """Return A^-1 and a uniform contraction bound for the inverse iteration."""
    inv = np.linalg.inv(np.asarray(t["transformation_matrix"])[:, :3])
    b = t["deformation"]
    # Each -distance kernel has Lipschitz constant one in normalized space.
    slope = np.linalg.norm(np.asarray(b["affine"])[1:], 2)
    slope += np.linalg.norm(b["weights"], axis=1).sum()
    bound = float(np.linalg.norm(inv, 2) * slope / b["scale"])
    require(0 <= bound < 1, "Cannot certify this inverse")
    return inv, bound


def solve(x, delta, t):
    """Solve G(x + d) - G(x) = delta, using the complete official r2 transform."""
    x, delta = np.asarray(x, float), np.asarray(delta, float)
    require(
        x.ndim == 2
        and x.shape == delta.shape
        and x.shape[1] == 3
        and np.isfinite(delta).all()
        and motion_norm(delta) <= field.LIMIT,
        "Invalid fine displacement",
    )
    inv, bound = linear_part(t)
    base = fine.forward(x, t)
    pos = x + delta @ inv.T
    for _ in range(64):
        step = (fine.forward(pos, t) - base - delta) @ inv.T
        if motion_norm(step) <= (1 - bound) * 1e-9:
            return pos, bound
        pos -= step
    raise ValueError("Inverse did not converge")


def december_parent(method):
    """Reuse the published clipped parent, including its original holes."""
    require(method in OPTIONS, "Choose profile or axial")
    with TemporaryDirectory() as tmp, ZipFile(fine_return.ARCHIVE) as archive:
        root = Path(tmp)
        fine_return._example(archive, root, method)
        pin = digest(field.blob(root / "field.json"))
        require(
            shift_return.FIELDS.get(pin) == (SAMPLE, method), "Wrong December field"
        )
        spec, parent, header, _ = field.load_field(root)
        require(
            spec["target"] == fine.DECEMBER and spec["segment"] == SEG,
            "Unexpected December parent",
        )
        return parent, header


def read(root, edit, include_rim):
    for folder in (root / "local.tifxyz", root / "parent.tifxyz"):
        fine.check_path(folder)
        for name in field.COMPONENTS:
            fine_return._small(folder / name)
    fine_return._small(root / "field.json")
    require(
        digest(field.blob(root / "field.json")) == FIELD_PIN, "Expected the fine field"
    )
    spec, parent, _, ref = field.load_field(root)
    data, meta, mode = fine_return.local_edit(spec, edit)
    out, info = field.apply(spec, parent, ref, data, meta, include_rim=include_rim)
    info.update(
        input_mode=mode, field_sha256=FIELD_PIN, edit_xyz_sha256=digest(data.tobytes())
    )
    return parent, out, info


def project(base, edited, method, t):
    """Check both forward paths and a complete return through stored coordinates."""
    changed = np.any(edited != base, axis=2)
    require(changed.sum() == changed[PATCH].sum(), "Outside fine field")
    valid = fine.support(base, [13155, 13155, 20714])
    require(
        np.array_equal(valid, fine.support(edited, [13155, 13155, 20714])),
        "Invalid edited fine mesh",
    )
    field.check_faces(base[fine.RIM], edited[fine.RIM])
    old = grid(SAMPLE, SEG)
    x = old[changed].astype(float)
    delta = edited[changed].astype(float) - base[changed]
    pos, bound = solve(x, delta, t)
    history = old.copy()
    history[changed] = pos
    require(
        np.array_equal(changed, np.any(history != old, axis=2)),
        "Motion lost in historical coordinates",
    )
    projected, _ = fine.place(old, history, base, t)
    error = motion_norm(projected[changed].astype(float) - edited[changed])
    require(error <= TOLERANCE, "Historical round trip exceeds tolerance")
    parent, header = december_parent(method)
    december = parent.copy()
    december[changed] = transfer(SAMPLE, method, history[changed].astype(float))
    require(
        np.array_equal(changed, np.any(december != parent, axis=2)),
        "Motion lost in December coordinates",
    )
    require(
        np.all(december[changed] >= 0)
        and np.all(december[changed] < scan(SAMPLE, "new")["header"]["shape"][::-1]),
        "Outside the December volume",
    )
    require((parent[fine.RIM] >= 0).all(), "Missing December support")
    field.check_faces(parent[fine.RIM], december[fine.RIM])
    spec = {
        "sample": SAMPLE,
        "segment": SEG,
        "method": method,
        "target": fine.DECEMBER,
        "grid_origin_rc": [82, 72],
        "local_shape_rc": [7, 7],
    }
    back, _ = shift_return.place(spec, parent, december)
    restored, _ = fine.place(old, back, base, t)
    cycle = motion_norm(restored[changed].astype(float) - edited[changed])
    require(cycle <= TOLERANCE, "Full round trip exceeds tolerance")
    detail = {
        "contraction_bound": bound,
        "max_inverse_residual_fine_voxels": motion_norm(
            fine.forward(pos, t) - fine.forward(x, t) - delta
        ),
        "max_historical_cycle_fine_voxels": error,
        "max_december_cycle_fine_voxels": cycle,
        "tolerance_fine_voxels": TOLERANCE,
    }
    return {
        "historical": (old, history, header["scale"], fine.HISTORICAL, 8.64),
        "december": (parent, december, header["scale"], fine.DECEMBER, 8.64),
    }, detail


def compute(root, edit, cache, method, include_rim=False):
    require(method in OPTIONS, "Choose profile or axial")
    fine_return._paths(cache, None, root, edit)
    parent, edited, info = read(root, edit, include_rim)
    base, header, t = fine.inputs(cache)
    require(parent.tobytes() == base.tobytes(), "Fine parent disagrees with source")
    outputs, checks = project(base, edited, method, t)
    outputs["fine"] = (base, edited, header["scale"], fine.FINE, 2.215)
    identities = {}
    frames = {}
    for role, (before, xyz, scale, volume, pitch) in outputs.items():
        code = digest(xyz.tobytes())
        label = f"{SEG}-fine-{method}-{code[:12]}-on-{volume}"
        identities[role] = {
            "name": label,
            "volume": volume,
            "scale": scale,
            "voxel_um": pitch,
            "uuid": field.numeric_id({"surface": label, "volume": volume}),
            "valid_controls": int((xyz >= 0).all(-1).sum()),
            "xyz_sha256": code,
            "original_xyz_sha256": digest(before.tobytes()),
            "max_stored_motion_voxels": motion_norm(xyz.astype(float) - before),
        }
        report = {
            "format": "fine-field-return-1",
            "source": fine.FINE,
            "sample": SAMPLE,
            "segment": SEG,
            "target": volume,
            "placement": method,
            "changed": info["changed"],
            "boundary_moved": info["boundary_moved"],
            "xyz_sha256": code,
            "checks": checks,
            "frames": identities,
            "credit": fine.CREDIT,
        }
        if role == "fine":
            report.update(local_edit=info, source_sha256=dict(fine.PINS))
        frames[role] = (xyz, report, scale, pitch)
    return frames


def apply(root, edit, cache, method, *, include_rim=False, output=None):
    root, edit, cache = map(Path, (root, edit, cache))
    fine_return._paths(cache, output, root, edit)
    frames = compute(root, edit, cache, method, include_rim)
    fine_return._save(output, {"one": frames})
    return frames["fine"][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path, help="original PHerc0343P fine field")
    parser.add_argument(
        "edit", type=Path, help="untrimmed TIFXYZ or cleanly closed .vcobj"
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="bundled geometry directory"
    )
    parser.add_argument("--placement", required=True, choices=OPTIONS)
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="inspect the boundary first, then allow outer controls",
    )
    parser.add_argument(
        "--output", type=Path, help="new directory, otherwise check only"
    )
    args = parser.parse_args()
    try:
        result = apply(
            args.field,
            args.edit,
            args.cache,
            args.placement,
            include_rim=args.include_rim,
            output=args.output,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        sqlite3.Error,
        BadZipFile,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
