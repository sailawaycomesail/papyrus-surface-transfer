# SPDX-License-Identifier: MIT
"""Check a compact project and return either or both December placements. No network."""

from __future__ import annotations
import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import compact_field as compact
import field_return as field
import fieldmap_build as primary
import fieldmap_geometry as geo
import fine_projection as fine
import fine_return
from field_return import require
from local_source import digest
from shift_return import motion_norm


def read(root, expected, *, cache=None):
    """Recreate the exact supported field. Never accept a caller-selected custom box."""
    root = fine.check_path(Path(root))
    manifest = root / "field.json"
    fine_return._small(manifest)
    require(digest(field.blob(manifest)) == expected, "Wrong field.json pin")
    meta = field.read_doc(manifest)
    report = compact.plan(meta["segment"], meta["center_rc"])
    require(
        report["saved_bytes"] > 0
        and report["origin_xyz"] == meta["origin_xyz"]
        and meta["shape_zyx"] == report["shape_zyx"],
        "Expected the exact compact envelope. Use fieldmap_return.py for centered fields.",
    )
    for name in ("parent.tifxyz", "local.tifxyz"):
        folder = fine.check_path(root / name)
        for key in field.COMPONENTS:
            fine_return._small(folder / key)
    folder = fine.check_path(root / "ct.zarr")
    for name in ("meta.json", ".zarray", ".zattrs"):
        fine_return._small(folder / name)
    for key in folder.iterdir():
        fine_return._small(key)
    spec, parent, _, ref = field.load_field(root)
    require(spec == meta, "Changed manifest")
    ct = field.volume(root, spec)
    require(ct.any(), "Empty native volume")
    # _write deterministically binds the pristine reference grid, exact parent,
    # crop coordinates, pitch, source volume, scale, TIFF metadata and CT hash.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp) / "project"
        canonical = primary._write(stage, report, ct)
        require(
            canonical == spec
            and report["field_sha256"] == expected
            and digest(field.blob(manifest)) == expected,
            "Project does not match the reconstructed compact field",
        )
        zarr = stage / "ct.zarr"
        require(
            sorted(x.name for x in folder.iterdir())
            == sorted(x.name for x in zarr.iterdir())
            and all(
                field.blob(item) == field.blob(folder / item.name)
                for item in zarr.iterdir()
            ),
            "Local CT chunk, metadata or padding differs from the expected layout",
        )
    if cache is not None:
        primary._separate(Path(cache), root)
        source = compact.build(spec["segment"], spec["center_rc"], cache=cache)
        require(source["verified"], "Incomplete source cache")
        reader = compact.raw.Reader(cache, pins=source["sha256"])
        original = reader.read(*report["box_zyx"])
        require(original.tobytes() == ct.tobytes(), "Cache and crop differ")
    return geo.geometry(geo.ROOT, spec["segment"]), spec, parent, ref


def _frames(g, spec, target, method, info):
    arrays, checks = geo.project(g, spec["center_rc"], target, method)
    identities = {}
    for role, xyz in arrays.items():
        before = g.original[method if role == "december" else role]
        h = digest(xyz.tobytes())
        volume = geo.VOLUME[role]
        label = f"{g.segment}-fine-{method}-{h[:12]}-on-{volume}"
        identities[role] = {
            "name": label,
            "volume": volume,
            "scale": geo.FINE if role == "fine" else geo.COARSE,
            "voxel_um": 2.215 if role == "fine" else 8.64,
            "uuid": field.numeric_id({"volume": volume, "surface": label}),
            "xyz_sha256": h,
            "original_xyz_sha256": digest(before.tobytes()),
            "valid_controls": int((xyz >= 0).all(-1).sum()),
            "max_stored_motion_voxels": motion_norm(xyz.astype(float) - before),
        }
    frames = {}
    for role, xyz in arrays.items():
        name = identities[role]
        report = {
            "format": "compact-return-1",
            "source": fine.FINE,
            "sample": fine.SAMPLE,
            "segment": g.segment,
            "target": name["volume"],
            "center_rc": spec["center_rc"],
            "origin_xyz": spec["origin_xyz"],
            "placement": method,
            "changed": info["changed"],
            "boundary_moved": info["boundary_moved"],
            "xyz_sha256": name["xyz_sha256"],
            "checks": checks,
            "frames": identities,
            "credit": compact.CREDIT,
            "geometry_ledger_sha256": geo.LEDGER,
            "field_sha256": info["field_sha256"],
        }
        if role == "fine":
            report["local_edit"] = info
        frames[role] = (xyz, report, name["scale"], name["voxel_um"])
    return frames


def compute(root, edit, expected, *, placement="both", include_rim=False, cache=None):
    require(
        type(include_rim) is bool and placement in (*geo.METHODS, "both"),
        "Invalid return options",
    )
    g, spec, parent, ref = read(root, expected, cache=cache)
    local, md, mode = fine_return.local_edit(spec, Path(edit))
    target, info = field.apply(spec, parent, ref, local, md, include_rim=include_rim)
    info.update(
        input_mode=mode, field_sha256=expected, edit_xyz_sha256=digest(local.tobytes())
    )
    methods = geo.METHODS if placement == "both" else [placement]
    return {m: _frames(g, spec, target, m, info) for m in methods}


def apply(
    root,
    edit,
    expected,
    *,
    placement="both",
    include_rim=False,
    cache=None,
    output=None,
):
    root, edit = Path(root), Path(edit)
    fine_return._paths(geo.ROOT, output, root, edit)
    if cache is not None:
        fine_return._paths(Path(cache), output, root, edit)
    jobs = compute(
        root, edit, expected, placement=placement, include_rim=include_rim, cache=cache
    )
    fine_return._save(output, jobs)
    return {k: v["fine"][1] for k, v in jobs.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("field", type=Path, help="Pristine compact field")
    cli.add_argument(
        "edit", type=Path, help="Closed .vcobj or complete, untrimmed TIFXYZ export"
    )
    cli.add_argument(
        "--expected",
        required=True,
        help="Trusted field.json SHA-256 from before editing",
    )
    cli.add_argument("--placement", choices=(*geo.METHODS, "both"), default="both")
    cli.add_argument(
        "--cache", type=Path, help="Also verify against an existing native source cache"
    )
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Check the 9 by 9 surround if an edge moved",
    )
    cli.add_argument(
        "--output", type=Path, help="New folder. Omit for verification only"
    )
    a = cli.parse_args()
    try:
        result = apply(
            a.field,
            a.edit,
            a.expected,
            placement=a.placement,
            include_rim=a.include_rim,
            cache=a.cache,
            output=a.output,
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        IndexError,
        AttributeError,
        sqlite3.Error,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
