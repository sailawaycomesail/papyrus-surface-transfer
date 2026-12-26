# SPDX-License-Identifier: MIT
"""Return an edited PHerc0343P fine field to three full grids. Reads no CT."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from zipfile import BadZipFile

import field_return as field
import fieldmap_geometry as model
import fine_back
import fine_projection as fine
import fine_return
import tifffile
from field_return import require
from local_source import digest
from shift_return import motion_norm

NOTICE = "Vesuvius Challenge and contributors, CC BY-NC 4.0. Geometry transfer by OpenAI Codex agents. CT and sheet identity unchecked."


def identifier(segment, center, parent, legacy=False):
    tag = f"fine-base-{segment}-{digest(parent.tobytes())[:12]}"
    return tag if legacy else f"{tag}-r{center[0]}-c{center[1]}"


def volume(sha, origin):
    require(
        isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha),
        "Invalid field CT hash",
    )
    x, y, z = origin
    return f"ct-{fine.SAMPLE}-{fine.FINE}-x{x}-y{y}-z{z}-{sha[:12]}"


def read(root, geom, expected):
    """Pin the clean specimen independently. Do not infer the source identity from the edit."""
    fine_return._small(root / "field.json")
    require(
        digest(field.blob(root / "field.json")) == expected,
        "Field manifest differs from the supplied pin",
    )
    for name in ["parent.tifxyz", "local.tifxyz"]:
        path = fine.check_path(root / name)
        for key in field.COMPONENTS:
            fine_return._small(path / key)
    spec, parent, pm, ref = field.load_field(root)
    require(
        digest(field.blob(root / "field.json")) == expected,
        "Field manifest changed while reading",
    )
    s = spec["segment"]
    rc = spec["center_rc"]
    g = model.geometry(geom, s)
    g.validate(rc)
    require(
        spec["sample"] == fine.SAMPLE
        and spec["method"] == "base"
        and spec["target"] == fine.FINE
        and spec["voxel_um"] == 2.215
        and type(spec["level"]) is int
        and spec["level"] == 0,
        "Unexpected field frame",
    )
    require(
        spec["grid_origin_rc"] == [rc[0] - 2, rc[1] - 2]
        and spec["local_shape_rc"] == [5, 5]
        and spec["parent_shape_rc"] == list(g.shape)
        and spec["scale"] == model.FINE,
        "Wrong local address, dimensions or scale",
    )
    require(
        g.original["fine"].tobytes() == parent.tobytes(),
        "Base grid differs from official t2",
    )
    legacy = expected == fine_back.FIELD_PIN
    if legacy:
        require(s == fine.SEG and rc == [85, 75], "Incorrect legacy address")
        origin, shape = [7830, 4176, 9835], [384, 240, 336]
    else:
        origin, shape = g.envelope(rc)
    require(
        spec["origin_xyz"] == origin and spec["shape_zyx"] == shape,
        "Unexpected crop envelope",
    )
    require(
        spec["volume"] == volume(spec["ct_sha256"], origin), "Unexpected local volume"
    )
    require(
        spec["surface"] == identifier(s, rc, parent, legacy),
        "Wrong local surface identity",
    )
    name = f"{s}-base-on-{fine.FINE}"
    require(
        pm["name"] == name
        and pm["uuid"] == field.numeric_id({"surface": name, "volume": fine.FINE})
        and pm["coordinates"] == {"volume_uuid": fine.FINE, "scale_factor": 1.0}
        and pm["tiff_dimensions"] == list(g.shape[::-1])
        and pm["bbox"] == model.extent(parent),
        "Wrong parent identity",
    )
    require(
        field.read_doc(root / "local.tifxyz" / "meta.json")["bbox"]
        == model.extent(ref),
        "Wrong local bounds",
    )
    for key in ["local.tifxyz", "parent.tifxyz"]:
        for axis in "xyz":
            with tifffile.TiffFile(root / key / (axis + ".tif")) as f:
                require(
                    f.pages[0].tags.valueof("Orientation", 1) == 1,
                    "Use top-left orientation",
                )
    return g, spec, parent, ref


def compute(root, edit, geom, expected, placement, *, include_rim=False):
    """Require a closed VC3D store or untrimmed exported XYZ in the original field."""
    g, spec, parent, ref = read(root, geom, expected)
    data, meta, mode = fine_return.local_edit(spec, edit)
    edited, info = field.apply(spec, parent, ref, data, meta, include_rim=include_rim)
    info.update(
        input_mode=mode, field_sha256=expected, edit_xyz_sha256=digest(data.tobytes())
    )
    outputs, checks = model.project(g, spec["center_rc"], edited, placement)
    identities = {}
    frames = {}
    for role, xyz in outputs.items():
        before = g.original[placement if role == "december" else role]
        code = digest(xyz.tobytes())
        vol = model.VOLUME[role]
        scale = model.FINE if role == "fine" else model.COARSE
        pitch = 2.215 if role == "fine" else 8.64
        label = f"{g.segment}-fine-{placement}-{code[:12]}-on-{vol}"
        identities[role] = {
            "name": label,
            "volume": vol,
            "scale": scale,
            "voxel_um": pitch,
            "uuid": field.numeric_id({"volume": vol, "surface": label}),
            "valid_controls": int((xyz >= 0).all(-1).sum()),
            "xyz_sha256": code,
            "original_xyz_sha256": digest(before.tobytes()),
            "max_stored_motion_voxels": motion_norm(xyz.astype(float) - before),
        }
        report = {
            "format": "fieldmap-return-1",
            "source": fine.FINE,
            "sample": fine.SAMPLE,
            "segment": g.segment,
            "target": vol,
            "center_rc": spec["center_rc"],
            "placement": placement,
            "changed": info["changed"],
            "boundary_moved": info["boundary_moved"],
            "xyz_sha256": code,
            "checks": checks,
            "frames": identities,
            "credit": NOTICE,
            "geometry_ledger_sha256": model.LEDGER,
            "field_sha256": expected,
        }
        if role == "fine":
            report.update(local_edit=info)
        frames[role] = (xyz, report, scale, pitch)
    return frames


def apply(field, edit, geom, expected, method, *, include_rim=False, output=None):
    """Validate a complete local edit and optionally write new full-size grids."""
    root, edit, geom = map(Path, (field, edit, geom))
    fine_return._paths(geom, output, root, edit)
    frames = compute(root, edit, geom, expected, method, include_rim=include_rim)
    fine_return._save(output, {"one": frames})
    return frames["fine"][1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("field", type=Path)
    cli.add_argument("edit", type=Path)
    cli.add_argument(
        "--expected",
        required=True,
        help="Trusted field.json digest retained before editing",
    )
    cli.add_argument("--placement", required=True, choices=model.METHODS)
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow boundary motion with 9×9 parent checks",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="New output directory. Omit for read-only verification.",
    )
    args = cli.parse_args()
    try:
        result = apply(
            args.field,
            args.edit,
            model.ROOT,
            args.expected,
            args.placement,
            include_rim=args.include_rim,
            output=args.output,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        BadZipFile,
        sqlite3.Error,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
