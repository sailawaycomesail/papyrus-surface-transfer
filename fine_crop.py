# SPDX-License-Identifier: MIT
"""Verify or reconstruct the PHerc0343P 5 × 5 fine field from pinned native data."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import field_project
import field_return as field
import fine_projection as fine
import fine_reader
import fine_return
import numpy as np
import requests
from field_return import require
from local_source import digest

INDEX = Path(__file__).resolve().parent / "results/fine_field/crop.json"
INDEX_SHA256 = "1adbc1a194576b1210679c96b03eedfe5fb536a52e53c696e65569e135688e02"
PATCH = np.s_[83:88, 73:78]
PITCH = 2.215


def ledger():
    """Authenticate both the raw object list and the complete field inventory."""
    raw = field.blob(INDEX)
    require(digest(raw) == INDEX_SHA256, "Unexpected crop ledger SHA-256")
    record = json.loads(raw)
    source = record["source_objects"]
    plan = source["plan"]
    require(
        record["geometry"] == fine.PINS
        and record["source_base"] == fine_reader.BASE
        and record["target"] == fine_reader.VOLUME == fine.FINE
        and plan == fine_reader.prepare(plan["boxes"])
        and len(plan["boxes"]) == 1
        and plan["chunk_count"] == 36
        and set(plan["objects"]) == set(source["sha256"])
        and len(record["field_files"]) == 156,
        "Unsupported source or field inventory",
    )
    return record


def envelope(patches):
    """Contain all three placements plus 24 voxels, centered to 16-voxel lengths."""
    xyz = np.asarray(patches, dtype=float)
    require(
        xyz.shape == (3, 5, 5, 3) and np.isfinite(xyz).all() and (xyz >= 0).all(),
        "Need three complete 5 × 5 XYZ patches",
    )
    zyx = xyz[..., ::-1]
    start = np.floor(zyx.min((0, 1, 2))).astype(int) - 24
    stop = np.ceil(zyx.max((0, 1, 2))).astype(int) + 25
    extent = stop - start
    shape = ((extent + 15) // 16) * 16
    start -= (shape - extent) // 2
    require(
        (start >= 0).all() and np.all(start + shape <= fine_reader.SHAPE),
        "The crop must be entirely inside the scan",
    )
    return [start.tolist(), (start + shape).tolist()]


def _geometry(work, geometry, fetch, record):
    # The fixed crop includes the two earlier mechanical strokes. Reproduce them
    # to recover the exact planning coordinates before touching the native CT.
    stage = work / "projected"
    reports = fine_return.demo(geometry, fetch=fetch, output=stage)
    parent, header, _ = fine.inputs(geometry)
    require(digest(parent.tobytes()) == record["parent_sha256"], "Unexpected fine base")
    patches = [parent[PATCH]]
    for method in ("axial", "profile"):
        frame = reports[method]["frames"]["fine"]
        path = stage / method / "fine" / (frame["name"] + ".tifxyz")
        points, _ = field.read_grid(path, [165, 126])
        require(digest(points.tobytes()) == frame["xyz_sha256"], "Changed projection")
        patches.append(points[PATCH])
    box = envelope(patches)
    require(
        [box] == record["source_objects"]["plan"]["boxes"], "Crop coordinates changed"
    )
    return parent, header["scale"], box


def _field(dest, parent, scale, ct, box, book):
    origin = box[0][::-1]
    local = (parent[PATCH].astype(float) - origin).astype("<f4")
    require(digest(local.tobytes()) == book["local_sha256"], "Wrong local controls")
    sha = digest(ct.tobytes())
    require(
        ct.dtype == np.uint8
        and sha == book["ct_sha256"]
        and list(ct.shape) == np.subtract(box[1], box[0]).tolist(),
        "Wrong CT crop",
    )
    dest.mkdir()
    x, y, z = origin
    vol = f"ct-{fine.SAMPLE}-{fine.FINE}-x{x}-y{y}-z{z}-{sha[:12]}"
    title = f"fine-base-{fine.SEG}-{book['parent_sha256'][:12]}"
    field_project.write_volume(ct, dest / "ct.zarr", vol, PITCH)
    field_project.grid_files(dest / "local.tifxyz", local, scale, title)
    meta = fine.write_grid(
        dest / "parent.tifxyz",
        parent,
        f"{fine.SEG}-base-on-{fine.FINE}",
        fine.FINE,
        scale,
    )
    spec = {
        "format": "villa-field-1",
        "sample": fine.SAMPLE,
        "segment": fine.SEG,
        "target": fine.FINE,
        "level": 0,
        "method": "base",
        "voxel_um": PITCH,
        "shape_zyx": list(ct.shape),
        "origin_xyz": origin,
        "ct_sha256": sha,
        "grid_origin_rc": [83, 73],
        "center_rc": [85, 75],
        "scale": scale,
        "volume": vol,
        "surface": title,
        "parent_directory": meta["uuid"] + ".tifxyz",
        "local_shape_rc": list(local.shape[:2]),
        "parent_shape_rc": list(parent.shape[:2]),
        "parent_files": field_project.files(dest / "parent.tifxyz"),
        "local_files": field_project.files(dest / "local.tifxyz"),
        "credit": book["credit"],
    }
    field.store_doc(dest / "field.json", spec)


def _members(root, files):
    # Ignore editable project files beside these directories. Inside each,
    # require the original file set, including Zarr padding and metadata.
    for name in ("ct.zarr", "local.tifxyz", "parent.tifxyz"):
        folder = fine.check_path(root / name)
        expected = {p.partition("/")[2] for p in files if p.startswith(name + "/")}
        require(
            folder.is_dir() and {p.name for p in folder.iterdir()} == expected,
            f"Unexpected {name} contents",
        )
    for name, pin in files.items():
        path = root / name
        require(
            not path.is_symlink()
            and path.is_file()
            and path.stat().st_size == pin["bytes"]
            and digest(field.blob(path)) == pin["sha256"],
            "Changed field file: " + name,
        )


def verify(root):
    """Check the base files of an extracted kit or rebuilt field, without the store."""
    root = fine.check_path(root)
    book = ledger()
    _members(root, book["field_files"])
    spec, parent, _, local = field.load_field(root)
    require(
        digest(parent.tobytes()) == book["parent_sha256"]
        and digest(local.tobytes()) == book["local_sha256"]
        and spec["ct_sha256"] == book["ct_sha256"],
        "Decoded geometry or CT pin changed",
    )
    field.volume(root, spec)
    return {
        "sample": spec["sample"],
        "segment": spec["segment"],
        "target": spec["target"],
        "pitch_um": spec["voxel_um"],
        "box_zyx": book["source_objects"]["plan"]["boxes"][0],
        "grid_origin_rc": spec["grid_origin_rc"],
        "center_rc": spec["center_rc"],
        "files_verified": len(book["field_files"]),
        "ct_sha256": spec["ct_sha256"],
        "field_sha256": book["field_sha256"],
        "local_sha256": book["local_sha256"],
        "parent_sha256": book["parent_sha256"],
    }


def build(cache, geometry, *, output=None, compare=None, fetch=False):
    """Recompute all 156 base files and optionally save them to a fresh path."""
    book = ledger()
    sources = [fine_return.ARCHIVE] + ([] if compare is None else [compare])
    fine_return._paths(cache, output, geometry, *sources)
    fine_return._paths(geometry, output, *sources)
    reference = verify(compare) if compare is not None else None
    dest = None if output is None else fine.new_path(output)
    with TemporaryDirectory(dir=dest.parent if dest is not None else None) as tmp:
        work = Path(tmp).resolve()
        parent, scale, box = _geometry(work, geometry, fetch, book)
        objects = book["source_objects"]
        reader = fine_reader.Reader(
            cache,
            pins=objects["sha256"],
            budget=objects["plan"]["bytes_upper"],
            workers=2,
        )
        if fetch:
            require(reader.fetch([box]) == objects, "Raw source pin mismatch")
        ct = reader.read(*box)
        require(reader.reads == objects["sha256"], "Missing or unexpected input object")
        folder = work / "field"
        _field(folder, parent, scale, ct, box, book)
        result = verify(folder)
        if reference is not None:
            require(reference == result, "Reference field differs")
        result.update(
            rebuilt=True,
            compared=reference is not None,
            source_chunks=objects["plan"]["chunk_count"],
        )
        if dest is not None:
            fine.publish(folder, dest)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        type=Path,
        metavar="FIELD",
        help="Only check a local field's 156 base files",
    )
    parser.add_argument(
        "--cache", type=Path, help="Separate cache for 36 native chunks and header"
    )
    parser.add_argument(
        "--geometry", type=Path, help="Five geometry files, e.g. kit/geometry"
    )
    parser.add_argument(
        "--compare",
        type=Path,
        metavar="FIELD",
        help="Check the same file pins on an existing field",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="NEW",
        help="Keep rebuilt files in a new directory",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing pinned geometry and CT downloads",
    )
    a = parser.parse_args()
    try:
        if a.verify:
            if a.cache or a.geometry or a.compare or a.fetch or a.output:
                parser.error("--verify takes a single field path and no other options")
            result = verify(a.verify)
        else:
            if a.cache is None or a.geometry is None:
                parser.error(
                    "provide --cache and --geometry to rebuild, or --verify FIELD"
                )
            result = build(
                a.cache, a.geometry, output=a.output, compare=a.compare, fetch=a.fetch
            )
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, BadZipFile, requests.RequestException) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
