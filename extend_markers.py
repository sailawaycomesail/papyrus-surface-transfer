# SPDX-License-Identifier: MIT
"""Recover missing +34 samples in the pinned PHerc1447 example at the same depth.

Creates only a disposable render frame. Never relabel the original project or
load its markers into this frame. Scan and segmentation derivatives by the
Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md.
Prepared with OpenAI Codex.
"""

import argparse
import itertools
import json
import uuid
from pathlib import Path

import field_return as field
import numpy as np
import tifffile

SPEC = "bcd75a10d985fc1a44844ba2750e378b30c40ebc7e061d332474b2a7f5b46765"
SUPPLEMENT = "57491363ff644014c8f05bc7e335d8c5e924b85f02789ab2d7ddb578906cd2c7"
POINTS = "362bce055f38c091accb03b0547671d6e569dd108176de37d98299b81e5eb546"
EXPANDED = "9c93352e0d8025506e3361cf77a367a1c8cb42256da88ad308a7dea959f19140"
VOLUME = "field-PHerc1447-20261223155235-x4602-y2769-z22225-" + EXPANDED[:12]


def write_volume(where, voxels, spec):
    """Write a fresh uncompressed, level-zero, uint8 Zarr v2 with padded edges."""
    folder = where / "ct.zarr"
    folder.mkdir()
    z, y, x = voxels.shape
    field.store_doc(
        folder / "meta.json",
        {
            "type": "vol",
            "format": "zarr",
            "name": VOLUME,
            "uuid": VOLUME,
            "voxelsize": spec["voxel_um"],
            "width": x,
            "height": y,
            "slices": z,
            "min": 0,
            "max": 255,
        },
    )
    field.store_doc(
        folder / ".zarray",
        {
            "zarr_format": 2,
            "shape": [z, y, x],
            "chunks": [64] * 3,
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
        },
    )
    field.store_doc(folder / ".zattrs", {"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    for idx in itertools.product(*(range((n + 63) // 64) for n in voxels.shape)):
        region = voxels[tuple(slice(i * 64, i * 64 + 64) for i in idx)]
        chunk = np.zeros((64,) * 3, np.uint8)
        chunk[tuple(slice(n) for n in region.shape)] = region
        (folder / ".".join(map(str, idx))).write_bytes(chunk.tobytes())
    field.volume(where, spec)


def extend(prepared, supplement, out):
    """Use only the specific unedited geometry and CT verified by prepare_markers."""
    prepared, supplement, out = map(Path, (prepared, supplement, out))
    field.require(
        not out.resolve().is_relative_to(prepared.resolve()),
        "Keep the expanded frame outside the original inputs",
    )
    raw = prepared / "inputs" / "local.tifxyz"
    project = prepared / "project"
    for folder in (
        prepared,
        prepared / "inputs",
        raw,
        project,
        project / "ct.zarr",
        out.parent,
    ):
        field.require(
            folder.is_dir() and not folder.is_symlink(), "Expected a local directory"
        )
    spec_bytes = field.blob(prepared / "field.json")
    field.require(field.h(spec_bytes) == SPEC, "Expected the original PHerc1447 field")
    spec = json.loads(spec_bytes)
    original = field.volume(project, spec)
    pins = {
        **spec["local_files"],
        "meta.json": "2d4f54cbdb8b1deb674448f6a728ca03c1ecd00c3351c28f6231cb89a1b05bf6",
    }
    source, meta = field.read_grid(raw, spec["local_shape_rc"], pins)
    field.require(
        field.h(source.astype("<f4").tobytes()) == POINTS
        and meta["uuid"] == field.numeric_id(spec)
        and meta["scale"] == spec["scale"]
        and meta["name"] == spec["surface"]
        and meta["coordinates"] == {"volume_uuid": spec["volume"], "scale_factor": 1}
        and not meta.get("components"),
        "Surface or coordinate frame changed",
    )
    field.require(
        supplement.is_file()
        and not supplement.is_symlink()
        and supplement.stat().st_size == 20736,
        "Expected one 144 by 144 byte row",
    )
    row = field.blob(supplement)
    field.require(
        field.h(row) == SUPPLEMENT, "Expected the original PHerc1447 Y=2769 row"
    )
    voxels = np.concatenate(
        (np.frombuffer(row, np.uint8).reshape(144, 1, 144), original), axis=1
    )
    field.require(field.h(voxels.tobytes()) == EXPANDED, "Expanded CT mismatch")
    xyz = source.copy()
    xyz[..., 1] += 1
    origin = [4602, 2769, 22225]
    field.require(
        np.array_equal(
            source.astype("f8") + spec["origin_xyz"], xyz.astype("f8") + origin
        ),
        "Global positions changed",
    )
    sha = field.h(xyz.astype("<f4").tobytes())
    sid = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL, "PHerc1447/marker-recovery/" + VOLUME + "/" + sha
        )
    )
    surface = {
        "uuid": sid,
        "name": "render-only-" + sid,
        "coordinates": {"volume_uuid": VOLUME, "scale_factor": 1.0},
        "format": "tifxyz",
        "type": "seg",
        "scale": spec["scale"],
        "tiff_dimensions": [5, 5],
        "bbox": [xyz.min((0, 1)).tolist(), xyz.max((0, 1)).tolist()],
    }
    out.mkdir()
    write_volume(
        out,
        voxels,
        {
            "volume": VOLUME,
            "voxel_um": spec["voxel_um"],
            "shape_zyx": list(voxels.shape),
            "ct_sha256": EXPANDED,
        },
    )
    target = out / "local.tifxyz"
    target.mkdir()
    for axis, ch in enumerate("xyz"):
        tifffile.imwrite(
            target / (ch + ".tif"),
            xyz[..., axis].copy(),
            photometric="minisblack",
            metadata=None,
            software=False,
        )
    field.store_doc(target / "meta.json", surface)
    written, info = field.read_grid(target, [5, 5])
    field.require(
        info == surface and np.array_equal(written, xyz), "Written geometry changed"
    )
    result = {
        "purpose": "Render only. Do not use this frame for the original VC3D project.",
        "credit": spec["credit"],
        "source_url": spec["source_url"],
        "voxel_um": spec["voxel_um"],
        "old_volume": spec["volume"],
        "old_surface": meta["uuid"],
        "old_origin_xyz": spec["origin_xyz"],
        "old_shape_zyx": spec["shape_zyx"],
        "old_ct_sha256": spec["ct_sha256"],
        "new_volume": VOLUME,
        "new_surface": sid,
        "origin_xyz": origin,
        "shape_zyx": list(voxels.shape),
        "change_to_local_xyz": [0, 1, 0],
        "unchanged_global_controls": 25,
        "source_xyz_sha256": POINTS,
        "points_sha256": sha,
        "supplement_sha256": SUPPLEMENT,
        "ct_sha256": EXPANDED,
    }
    field.store_doc(out / "frame.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("supplement", type=Path)
    p.add_argument("new", type=Path)
    a = p.parse_args()
    print(json.dumps(extend(a.prepared, a.supplement, a.new), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
