# SPDX-License-Identifier: MIT
"""Lift a small, untrimmed VC3D edit into a new copy of its parent TIFXYZ grid."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from hashlib import sha256
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid

import numpy as np
import tifffile

NAMESPACE = uuid.UUID("f01941ff-f81d-474a-9c32-333ea8860de7")
COMPONENTS = ("x.tif", "y.tif", "z.tif", "meta.json")
LIMIT = 4.0


def require(ok, why):
    if not ok:
        raise ValueError(why)


def blob(path):
    require(
        not path.is_symlink() and path.is_file(),
        "Expected a regular file: " + str(path),
    )
    return path.read_bytes()


def read_doc(p):
    return json.loads(blob(p))


def store_doc(p, info):
    p.write_text(
        json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def h(data):
    return sha256(data).hexdigest()


def numeric_id(spec):
    return str(
        uuid.uuid5(NAMESPACE, "surface:" + spec["volume"] + ":" + spec["surface"])
    )


def read_grid(folder, shape, pins=None):
    require(not folder.is_symlink() and folder.is_dir(), "Expected a TIFXYZ directory")
    if pins is not None:
        require(
            set(pins) == set(COMPONENTS)
            and all(h(blob(folder / k)) == pins[k] for k in COMPONENTS),
            "The reference grid changed",
        )
    require(
        {p.name for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff")}
        == set(COMPONENTS[:3]),
        "Only XYZ geometry is supported",
    )
    meta = read_doc(folder / "meta.json")
    require(
        meta.get("format") == "tifxyz" and meta.get("type") == "seg",
        "Expected a TIFXYZ segment",
    )
    planes = []
    for name in COMPONENTS[:3]:
        path = folder / name
        require(not path.is_symlink() and path.is_file(), "Expected a plain TIFF")
        with tifffile.TiffFile(path) as f:
            require(
                len(f.pages) == 1
                and list(f.pages[0].shape) == shape
                and f.pages[0].dtype == np.dtype("float32"),
                "Expected one float32 plane at the original dimensions",
            )
            planes.append(f.pages[0].asarray(maxworkers=1))
    return np.stack(planes, axis=-1), meta


def load_field(root):
    spec = read_doc(root / "field.json")
    require(
        spec["format"] == "villa-field-1" and spec["level"] == 0,
        "Expected a level-zero field",
    )
    dims = spec["shape_zyx"]
    base = spec["origin_xyz"]
    require(
        len(dims) == len(base) == 3
        and all(type(x) is int and 0 < x <= 640 for x in dims)
        and np.prod(dims) <= 64 * 1024**2
        and all(type(x) is int and 0 <= x < 2**23 for x in base),
        "Bad CT box",
    )
    rc = spec["grid_origin_rc"]
    shape = spec["local_shape_rc"]
    outer = spec["parent_shape_rc"]
    require(
        len(rc) == len(shape) == len(outer) == 2
        and all(type(x) is int for x in rc + shape + outer)
        and all(
            0 <= s and 5 <= n <= 25 and s + n <= m for s, n, m in zip(rc, shape, outer)
        )
        and outer[0] * outer[1] <= 20000000,
        "Bad parent address",
    )
    parent, pm = read_grid(root / "parent.tifxyz", outer, spec["parent_files"])
    ref, lm = read_grid(root / "local.tifxyz", shape, spec["local_files"])
    require(
        lm["uuid"] == spec["surface"]
        and pm["uuid"] + ".tifxyz" == spec["parent_directory"]
        and lm["scale"] == pm["scale"] == spec["scale"],
        "Wrong reference frame or grid scale",
    )
    r, c = rc
    rows, cols = shape
    roi = parent[r : r + rows, c : c + cols]
    require(
        np.array_equal(roi.astype("f8"), ref.astype("f8") + base),
        "Parent and local grids do not agree",
    )
    require(
        np.isfinite(parent).all()
        and np.all((parent >= 0).all(-1) | (parent == -1).all(-1)),
        "Unrecognized missing controls",
    )
    require(
        (ref >= 0).all() and (ref < dims[::-1]).all(), "Local controls outside the CT"
    )
    return spec, parent, pm, ref


def volume(root, spec):
    path = root / "ct.zarr"
    z, y, x = spec["shape_zyx"]
    attr = read_doc(path / "meta.json")
    require(
        [attr["slices"], attr["height"], attr["width"]] == [z, y, x]
        and attr["uuid"] == spec["volume"]
        and attr["voxelsize"] == spec["voxel_um"],
        "CT identity or pitch changed",
    )
    expected = {
        "zarr_format": 2,
        "shape": [z, y, x],
        "chunks": [64] * 3,
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
    }
    require(read_doc(path / ".zarray") == expected, "Unexpected Zarr array")
    a = np.empty((z, y, x), "u1")
    for idx in itertools.product(*(range((n + 63) // 64) for n in a.shape)):
        region = a[tuple(slice(i * 64, i * 64 + 64) for i in idx)]
        b = blob(path / ".".join(map(str, idx)))
        require(len(b) == 64**3, "Wrong chunk length")
        block = np.frombuffer(b, "u1").reshape((64,) * 3)
        region[:] = block[tuple(slice(n) for n in region.shape)]
    require(h(a.tobytes()) == spec["ct_sha256"], "CT differs from the pinned crop")
    return a


def normals(grid):
    p = grid.astype("f8")
    du, dv = np.diff(p, axis=1), np.diff(p, axis=0)
    return np.stack(
        [np.cross(u, v) for u in (du[:-1], du[1:]) for v in (dv[:, :-1], dv[:, 1:])]
    )


def check_faces(before, after):
    a, b = normals(before), normals(after)
    dot = lambda x, y: (x * y).sum(axis=-1)
    require(
        np.all(dot(b, b) > 1e-4) and np.all(dot(a, b) > 0), "Collapsed or reversed face"
    )
    for i, j in itertools.combinations(range(4), 2):
        require(np.all(dot(b[i], b[j]) > 0), "Inconsistent corner normals")


def apply(spec, parent, ref, edited, meta, *, include_rim=False):
    require(
        meta.get("uuid") == numeric_id(spec) and meta.get("name") == spec["surface"],
        "Wrong surface export. Keep the original object and use untrimmed export.",
    )
    require(
        meta.get("coordinates") == {"volume_uuid": spec["volume"], "scale_factor": 1.0},
        "Wrong local volume frame",
    )
    require(
        meta.get("scale") == spec["scale"]
        and meta.get("tiff_dimensions") == spec["local_shape_rc"][::-1]
        and "origin" not in meta,
        "Wrong spacing, trimming or orientation",
    )
    require(
        edited.shape == ref.shape
        and edited.dtype == ref.dtype
        and np.isfinite(edited).all()
        and (edited >= 0).all()
        and (edited < spec["shape_zyx"][::-1]).all(),
        "Missing, invalid or out-of-bounds control",
    )
    changes = (edited != ref).any(axis=-1)
    touches_edge = bool(changes[[0, -1], :].any() or changes[:, [0, -1]].any())
    require(
        not touches_edge or include_rim,
        "The brush moved outer controls. Inspect the boundary. Use --include-rim to check the adjoining parent cells as well.",
    )
    shift = edited.astype("f8") - ref
    distance = np.linalg.norm(shift, axis=-1)
    require(distance.max() <= LIMIT, "Motion exceeds four voxels")
    r, c = spec["grid_origin_rc"]
    rows, cols = changes.shape
    out = parent.copy()
    patch = out[r : r + rows, c : c + cols]
    exact = edited.astype("f8") + spec["origin_xyz"]
    original = patch.copy()
    patch[changes] = exact[changes]
    quantized = patch.astype("f8") - original
    require(
        np.array_equal(changes, (quantized != 0).any(axis=-1)),
        "An edit disappears at parent float32 precision",
    )
    require(
        np.linalg.norm(quantized, axis=-1).max() <= LIMIT,
        "Rounded motion exceeds four voxels",
    )
    if touches_edge:
        require(
            r > 0
            and c > 0
            and r + rows < parent.shape[0]
            and c + cols < parent.shape[1],
            "Cannot verify the outer boundary",
        )
        region = np.s_[r - 1 : r + rows + 1, c - 1 : c + cols + 1]
        require((parent[region] >= 0).all(), "Incomplete outer neighbors")
        check_faces(parent[region], out[region])
    else:
        check_faces(original, patch)
    where = np.argwhere(changes)
    edits = []
    for i, j in where.tolist():
        edits.append(
            {
                "local_rc": [i, j],
                "parent_rc": [i + r, j + c],
                "before_xyz": original[i, j].tolist(),
                "after_xyz": patch[i, j].tolist(),
            }
        )
    report = {
        "format": "villa-field-return-1",
        "sample": spec["sample"],
        "target": spec["target"],
        "segment": spec["segment"],
        "parent_files": spec["parent_files"],
        "surface_uuid": numeric_id(spec),
        "changed": len(edits),
        "boundary_moved": touches_edge,
        "components_rounded_to_zero": int(
            np.count_nonzero((shift != 0) & (quantized == 0))
        ),
        "parent_controls": int(out.shape[0] * out.shape[1]),
        "max_motion_voxels": float(distance.max()),
        "max_rounding_error_voxels": float(np.abs(exact - patch).max()),
        "edits": edits,
        "xyz_sha256": h(out.astype("<f4", copy=False).tobytes()),
    }
    return out, report


def write_result(folder, out, pm, report):
    require(not folder.exists() and not folder.is_symlink(), "Choose a new output")
    good = out[(out >= 0).all(axis=2)]
    name = pm["uuid"] + "-field-" + report["xyz_sha256"][:12]
    require(
        name and "/" not in name and "\\" not in name and "\x00" not in name,
        "Unexpected grid ID",
    )
    attrs = {
        "format": "tifxyz",
        "type": "seg",
        "scale": pm["scale"],
        "uuid": name,
        "bbox": [good.min(0).tolist(), good.max(0).tolist()],
    }
    with TemporaryDirectory(dir=folder.parent) as t:
        tmp = Path(t) / "result"
        tmp.mkdir()
        grid = tmp / (name + ".tifxyz")
        grid.mkdir()
        store_doc(grid / "meta.json", attrs)
        for i, k in enumerate("xyz"):
            tifffile.imwrite(
                grid / (k + ".tif"),
                out[..., i].copy(),
                photometric="minisblack",
                metadata=None,
                software=False,
            )
        after, meta = read_grid(grid, list(out.shape[:2]))
        require(
            np.array_equal(after, out) and attrs == meta, "Write verification failed"
        )
        store_doc(tmp / "return.json", report)
        tmp.rename(folder)


def closed_store(path):
    require(path.is_file() and not path.is_symlink(), "Expected a closed local store")
    for suffix in ("-wal", "-journal", "-owner"):
        sidecar = Path(str(path) + suffix)
        require(
            not sidecar.is_symlink()
            and (
                not sidecar.exists()
                or (sidecar.is_file() and sidecar.stat().st_size == 0)
            ),
            "Close VC3D cleanly first. Do not delete store sidecars.",
        )
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def read_store(path, spec):
    """Read one supported geometry from the current head of a closed VC3D file."""
    stamp = closed_store(path)
    identity = numeric_id(spec)
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")

        def scalar(sql):
            hit = db.execute(sql).fetchall()
            require(len(hit) == 1, "Missing or ambiguous store state")
            return hit[0][0]

        require(
            scalar("SELECT schema_version FROM database_identity") == 22
            and scalar("SELECT dirty FROM store_write_state") == 0,
            "Expected a clean VC3D schema 22 store",
        )
        require(scalar("PRAGMA quick_check") == "ok", "Damaged database")
        require(
            scalar("SELECT count(*) FROM objects WHERE kind='surface' AND state=0")
            == 1,
            "Expected the single original surface",
        )
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
         SELECT o.name, o.uuid, o.storage_ref, o.geometry_manifest, o.data_checksum,
                o.meta, o.coordinate_volume, o.coordinate_scale, r.uuid AS geom,
                s.grid_height, s.grid_width, s.scale, s.scale_y,
                r.manifest, r.content_hash, r.parent_uuid
         FROM objects o JOIN object_heads h ON h.object_uuid=o.uuid
         JOIN surfaces s ON s.object_id=o.id
         JOIN object_revisions a ON a.uuid=h.revision_uuid AND a.object_uuid=o.uuid
         JOIN geometry_revisions r ON a.geometry_uuid=r.uuid AND r.object_uuid=o.uuid
         WHERE o.kind='surface' AND o.state=0 AND a.deleted=0 AND o.storage_kind='sqlite'
         AND o.uuid=?
        """,
            (uuid.UUID(identity).bytes,),
        ).fetchall()
        require(len(rows) == 1, "Original surface head unavailable")
        d = rows[0]
        require(
            [d["grid_height"], d["grid_width"]] == spec["local_shape_rc"]
            # Stock TIFXYZ import stores its ingestion summary via cv::Vec2f.
            # The geometry manifest itself must preserve both exact doubles.
            and [d["scale"], d["scale_y"]]
            in (spec["scale"], np.asarray(spec["scale"], dtype="f4").tolist()),
            "Surface summary dimensions or scale changed",
        )
        require(
            uuid.UUID(d["storage_ref"]).bytes == d["geom"]
            and h(d["geometry_manifest"].encode())
            == d["content_hash"].hex()
            == d["data_checksum"],
            "Surface revision mismatch",
        )
        # A geometry edit may be a sparse delta. Follow only the selected
        # version's materialized bytes, never the previous base tile.
        current = json.loads(d["geometry_manifest"])
        require(
            current["attributes"]["scale"] == spec["scale"], "Geometry scale changed"
        )
        desc = json.loads(d["manifest"])
        if "delta" in desc:
            view = db.execute(
                "SELECT manifest FROM geometry_materializations WHERE object_uuid=? AND revision_uuid=?",
                (d["uuid"], d["geom"]),
            ).fetchone()
            delta = db.execute(
                "SELECT manifest_hash, data FROM geometry_deltas WHERE revision_uuid=?",
                (d["geom"],),
            ).fetchone()
            require(
                view
                and view[0] == d["geometry_manifest"]
                and delta
                and delta[0].hex() == h(d["manifest"].encode()),
                "Missing current materialization",
            )
            plan = desc.pop("delta")
            require(
                plan["payload_hash"] == h(delta[1])
                and plan["result_hash"] == d["data_checksum"]
                and d["parent_uuid"] is not None,
                "Inconsistent geometry delta",
            )
            # Multiple sparse saves can share one base. Check all intervening
            # parent links against that base and their own preceding digest.
            ancestor = d["parent_uuid"]
            base = uuid.UUID(plan["base"]).bytes
            expected = plan["parent_hash"]
            seen = {d["geom"]}
            while True:
                require(ancestor and ancestor not in seen, "Broken geometry history")
                seen.add(ancestor)
                prev = db.execute(
                    "SELECT parent_uuid,content_hash,manifest FROM geometry_revisions WHERE uuid=? AND object_uuid=?",
                    (ancestor, d["uuid"]),
                ).fetchone()
                require(
                    prev and prev["content_hash"].hex() == expected,
                    "Mismatched parent revision",
                )
                parent_plan = json.loads(prev["manifest"]).get("delta")
                if ancestor == base:
                    require(
                        parent_plan is None
                        and h(prev["manifest"].encode()) == expected,
                        "Invalid base snapshot",
                    )
                    break
                require(
                    parent_plan
                    and parent_plan["result_hash"] == expected
                    and uuid.UUID(parent_plan["base"]).bytes == base,
                    "Invalid intermediate delta",
                )
                expected = parent_plan["parent_hash"]
                ancestor = prev["parent_uuid"]
            compact = json.loads(d["geometry_manifest"])
            for item in compact["arrays"].values():
                item.pop("chunks", None)
            require(desc == compact, "Edited layout changed")
            tile = db.execute(
                "SELECT hash,data FROM geometry_current_chunks WHERE object_uuid=? AND array_name='points' AND chunk_index=0",
                (d["uuid"],),
            ).fetchone()
        else:
            require(
                d["manifest"] == d["geometry_manifest"], "Snapshot manifest mismatch"
            )
            tile = db.execute(
                "SELECT c.hash,c.data FROM geometry_revision_chunks z JOIN geometry_chunks c ON c.hash=z.hash WHERE z.revision_uuid=? AND z.array_name='points' AND z.chunk_index=0",
                (d["geom"],),
            ).fetchone()
        require(tile is not None, "Missing current point tile")
        require(
            d["coordinate_volume"] == spec["volume"]
            and d["coordinate_scale"] == 1
            and d["name"] == spec["surface"],
            "Surface identity changed",
        )
        m = current
        rc = spec["local_shape_rc"]
        require(
            m["kind"] == "surface"
            and m["coordinate_system"] == "source_xyz"
            and m["format_version"] == 1
            and set(m["arrays"]) == {"points"},
            "Requires an unchanged grid layout containing XYZ only",
        )
        a = m["arrays"]["points"]
        require(
            a["storage"] == {"layout": "tiles", "tile_size": 128, "version": 1}
            and a["shape"] == rc + [3]
            and a["dtype"] == "<f4"
            and a["byte_length"] == len(tile["data"]) == 12 * rc[0] * rc[1],
            "Unsupported point storage",
        )
        require(
            a["chunks"] == [tile["hash"].hex()] == [h(tile["data"])],
            "Point data checksum failed",
        )
        values = np.frombuffer(tile["data"], dtype="<f4").reshape(*rc, 3)
        meta = {
            "uuid": identity,
            "name": d["name"],
            "coordinates": json.loads(d["meta"])["coordinates"],
            "scale": m["attributes"]["scale"],
            "tiff_dimensions": rc[::-1],
        }
    require(closed_store(path) == stamp, "Store changed during the read")
    return values, meta


def return_edit(root, export, out, *, include_rim=False):
    spec, parent, pm, ref = load_field(root)
    volume(root, spec)
    if export.suffix == ".vcobj":
        edited, meta = read_store(export, spec)
    else:
        edited, meta = read_grid(export, spec["local_shape_rc"])
    result, report = apply(spec, parent, ref, edited, meta, include_rim=include_rim)
    write_result(out, result, pm, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field", type=Path)
    p.add_argument("export", type=Path, nargs="?")
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--include-rim",
        action="store_true",
        help="Permit boundary changes only with a complete, orientation-preserving parent neighborhood",
    )
    a = p.parse_args()
    if a.verify and a.export is None:
        spec, _parent, _pm, ref = load_field(a.field)
        ct = volume(a.field, spec)
        print(
            spec["sample"],
            ct.size,
            "CT bytes and",
            ref.shape[0] * ref.shape[1],
            "control positions verified.",
        )
    elif not a.verify and a.export is not None and a.out is not None:
        print(
            json.dumps(
                return_edit(a.field, a.export, a.out, include_rim=a.include_rim),
                indent=2,
            )
        )
    else:
        p.error("Use FIELD --verify or FIELD EXPORT.tifxyz|surfaces.vcobj NEW_FOLDER")


if __name__ == "__main__":
    main()
