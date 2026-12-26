# SPDX-License-Identifier: MIT
"""Offline checks for the published VC3D kits. No native install required."""

from __future__ import annotations
import argparse
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import uuid
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import tifffile

from field_return import (
    apply,
    h,
    load_field,
    read_doc,
    read_grid,
    read_store,
    require,
    volume,
)

HERE = Path(__file__).resolve().parent
BASE = HERE / "results/projects"
INDEX = BASE / "checks.json"


def members(archive, root):
    with ZipFile(archive) as z:
        require(
            not z.comment and len(z.namelist()) == len(set(z.namelist())),
            "Duplicate entries",
        )
        require(
            sum(q.file_size for q in z.infolist()) < 128 * 1024**2,
            "Unexpected kit size",
        )
        pins = {
            line[66:]: line[:64] for line in z.read("SHA256SUMS").decode().splitlines()
        }
        require(
            set(z.namelist()) == set(pins) | {"SHA256SUMS"},
            "Archive inventory mismatch",
        )
        for k, v in pins.items():
            entry = z.getinfo(k)
            require(
                not entry.extra
                and not entry.comment
                and entry.external_attr >> 16 == 0o100644,
                "Expected plain files",
            )
            require(
                not Path(k).is_absolute()
                and ".." not in Path(k).parts
                and "\\" not in k
                and str(Path(k)) == k,
                "Unexpected archive path",
            )
            b = z.read(k)
            require(h(b) == v, "Checksum mismatch for " + k)
            target = root / k
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as f:
                f.write(b)
    return pins


def project(root, sample, location, uid, remote):
    doc = read_doc(root / (sample + ".vcproj"))
    require(
        doc["format"] == "vcproj" and doc["version"] == 1 and doc["name"] == sample,
        "Wrong project",
    )
    (store,) = doc["stores"]
    require(
        store["location"] == "surfaces.vcobj"
        and store["read_only"] is False
        and set(doc["selections"].values()) == {store["id"]},
        "Wrong store",
    )
    (entry,) = doc["volumes"]
    require(
        entry["location"] == location
        and entry["tags"] == (["vc-remote-auth:anonymous"] if remote else [])
        and doc["view"]["current_volume"] == uid,
        "Wrong volume",
    )
    require(
        not doc["normal_grids"] and not doc["lasagna_datasets"],
        "Unexpected project assets",
    )


def stamp(root):
    return sqlite3.connect(
        (root / "surfaces.vcobj").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    )


def full(root, sample, binding, *, extra=None):
    project(root, sample, binding["url"], binding["volume"], True)
    summary = read_doc(root / "manifest.json")
    require(
        summary == read_doc(HERE / "results/selected" / (sample + ".json")),
        "Grid manifest mismatch",
    )
    archive = HERE / "results/selected" / summary["archive"]
    names = {row["directory"][:-7]: row for row in summary["grids"]}
    expected_count = binding["stored_surfaces"]
    expected_valid = binding["valid_controls"]
    if extra is not None:
        key = extra["directory"].removesuffix(".tifxyz")
        require(key not in names, "Duplicate edited name")
        names[key] = extra
        expected_count += 1
        expected_valid += extra["retained"]
    positions = 0
    valid = 0
    with closing(stamp(root)) as db, ZipFile(archive) as z:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        require(
            db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
            and not db.execute("PRAGMA foreign_key_check").fetchall(),
            "Store failed SQLite checks",
        )
        pairs = db.execute(
            "SELECT meta FROM objects WHERE kind='volume_transform' AND state=0"
        ).fetchall()
        require(len(pairs) == 1, "Expected a single same-scan transform")
        reg = json.loads(pairs[0][0])["registration"]
        require(
            reg["source_volume"] == binding["volume"]
            and reg["target_volume"] == binding["url_id"]
            and np.array_equal(reg["matrix"], np.eye(3, 4)),
            "Incorrect volume link",
        )
        rows = db.execute("""SELECT o.name,o.coordinate_volume,o.coordinate_scale,o.geometry_manifest,o.data_checksum,s.scale,s.scale_y
            FROM objects o JOIN surfaces s ON o.id=s.object_id
            WHERE o.kind='surface' AND o.state=0""").fetchall()
        require(
            len(rows) == len(names) == expected_count,
            "Unexpected grid count",
        )
        if extra is None:
            observation = read_doc(BASE / "desktop.json")["projects"][sample]
            listing = sorted(
                (str(uuid.UUID(bytes=k)), n)
                for k, n in db.execute(
                    "SELECT uuid, name FROM objects WHERE kind='surface' AND state=0"
                )
            )
            sequence = "".join(f"{k}\t{n}\n" for k, n in listing).encode()
            active = observation["activation"]
            require(
                h(sequence) == observation["listing_sha256"]
                and (active["uuid"], active["surface"]) in listing
                and active["active_confirmed"]
                and active["surface_camera_centered"]
                and observation["bound"]
                == observation["writable"]
                == observation["listed"]
                == len(rows)
                and observation["volume_id"] == binding["url_id"]
                and observation["pitch_um"] == binding["pitch_um"]
                and observation["store_sha256"]
                == h((root / "surfaces.vcobj").read_bytes())
                and observation["project_sha256"]
                == h((root / (sample + ".vcproj")).read_bytes()),
                "Desktop listing or activated grid differs from the full kit",
            )
        for name, vid, scale, manifest, digest, sx, sy in rows:
            entry = names.pop(name)
            require(
                vid == binding["volume"]
                and scale == 1
                and h(manifest.encode()) == digest,
                "Wrong grid identity",
            )
            m = json.loads(manifest)
            require(
                m["attributes"]["scale"] == entry["scale"] == [sx, sy],
                "Changed grid scale",
            )
            points = m["arrays"]["points"]
            height, width = entry["shape_rc"]
            require(
                points["shape"] == [height, width, 3]
                and points["dtype"] == "<f4"
                and points["storage"]["tile_size"] == 128,
                "Wrong array",
            )
            raw = np.empty((height, width, 3), "<f4")
            chunks = iter(points["chunks"])
            for r in range(0, height, 128):
                for c in range(0, width, 128):
                    key = next(chunks)
                    tile = raw[r : r + 128, c : c + 128]
                    data = db.execute(
                        "SELECT data FROM geometry_chunks WHERE hash=?",
                        (bytes.fromhex(key),),
                    ).fetchone()[0]
                    require(h(data) == key, "Damaged point tile")
                    tile[:] = np.frombuffer(data, "<f4").reshape(tile.shape)
            require(next(chunks, None) is None, "Unexpected extra tile")
            if entry is extra:
                require(
                    h(raw.tobytes()) == entry["xyz_sha256"], "Changed returned grid"
                )
            else:
                for j, k in enumerate(("x.tif", "y.tif", "z.tif")):
                    data = z.read(entry["directory"] + "/" + k)
                    require(h(data) == entry["sha256"][k], "Changed source TIFF")
                    original = tifffile.imread(BytesIO(data), maxworkers=1)
                    require(
                        original.dtype == np.dtype("float32")
                        and original.tobytes() == raw[..., j].tobytes(),
                        "Grid differs from registered XYZ",
                    )
            ok = (raw >= 0).all(-1)
            require(
                (ok | (raw == -1).all(-1)).all() and int(ok.sum()) == entry["retained"],
                "Changed validity",
            )
            positions += height * width
            valid += int(ok.sum())
    require(not names and valid == expected_valid, "Some controls were omitted")
    return {"surfaces": len(rows), "valid": valid, "holes": positions - valid}


def field(root, sample):
    d, parent, _pm, ref = load_field(root)
    project(root, sample, "ct.zarr", d["volume"], False)
    require(d["sample"] == sample and d["local_shape_rc"] == [9, 9], "Wrong example")
    ct = volume(root, d)
    src = read_doc(HERE / "results/selected" / (sample + ".json"))
    g = next(q for q in src["grids"] if q["segment"] == d["segment"])
    require(
        src["target"] == d["target"] and g["sha256"] == d["parent_files"],
        "Wrong registered grid",
    )
    base, meta = read_store(root / "surfaces.vcobj", d)
    require(np.array_equal(ref, base), "Changed project geometry")
    unchanged, initial = apply(d, parent, ref, base, meta)
    require(
        initial["changed"] == 0 and unchanged.tobytes() == parent.tobytes(),
        "Failed unchanged test",
    )
    stats = {
        "controls": 81,
        "parent_positions": int(np.prod(parent.shape[:2])),
        "holes": int((parent == -1).all(-1).sum()),
        "ct_bytes": ct.size,
        "ct_sha256": d["ct_sha256"],
        "pitch_um": d["voxel_um"],
        "center_rc": d["center_rc"],
        "segment": d["segment"],
    }
    for label in ("example-edit", "brush"):
        a, m = read_grid(root / (label + ".tifxyz"), [9, 9])
        brush = label == "brush"
        out, summary = apply(d, parent, ref, a, m, include_rim=brush)
        # Independent expectation uses the original parent value plus the
        # measured local displacement, with one final rounding to float32.
        expected = parent.copy()
        row, col = d["center_rc"]
        if not brush:
            expected[row, col, 2] += 0.5
            require(
                summary["changed"] == 1 and not summary["boundary_moved"],
                "Incorrect half-voxel test",
            )
        else:
            for i, j in np.ndindex((9, 9)):
                r, c = row - 4 + i, col - 4 + j
                expected[r, c] = parent[r, c].astype("f8") + (
                    a[i, j].astype("f8") - ref[i, j]
                )
            require(summary["boundary_moved"], "Expected brush falloff")
        require(
            expected.tobytes() == out.tobytes(), "Wrong full-resolution coordinates"
        )
        stats[label] = {
            k: summary[k]
            for k in (
                "changed",
                "xyz_sha256",
                "max_motion_voxels",
                "max_rounding_error_voxels",
                "components_rounded_to_zero",
            )
        }
    return stats


def review(root, sample, binding):
    info = read_doc(root / "returned-grid.json")
    with TemporaryDirectory() as t:
        d = Path(t)
        members(BASE / (sample + "-field.zip"), d)
        spec, parent, _, ref = load_field(d)
        xyz, meta = read_grid(d / "brush.tifxyz", spec["local_shape_rc"])
        result, report = apply(spec, parent, ref, xyz, meta, include_rim=True)
        require(
            report == read_doc(root / "return.json")
            and report["changed"] == info["changed"]
            and spec["parent_directory"] == info["parent_directory"]
            and info["directory"]
            == spec["parent_directory"].removesuffix(".tifxyz")
            + "-field-"
            + report["xyz_sha256"][:12]
            + ".tifxyz"
            and info["scale"] == spec["scale"]
            and info["shape_rc"] == spec["parent_shape_rc"]
            and int((parent >= 0).all(-1).sum()) == info["retained"]
            and h(result.astype("<f4", copy=False).tobytes()) == info["xyz_sha256"],
            "Review project differs from the saved desktop edit",
        )
        return full(root, sample, binding, extra=info)


def audit(sample, mode, binding):
    f = BASE / (sample + "-" + mode + ".zip")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        pins = members(f, root)
        for name in ["DATA.md", "LICENSE"]:
            require(pins[name] == h((HERE / name).read_bytes()), "Wrong credits")
        require(
            pins["README.md"] == h((HERE / (mode.upper() + "_KIT.md")).read_bytes()),
            "Wrong usage guide",
        )
        if mode == "field":
            require(
                # Fixed SHA-256 of the helper bundled at v2.19.0.
                pins["field_return.py"]
                == "b34867257c37473b28992af1df167d521dcad074c390d7ce1d5b86b385563669",
                "Wrong return helper",
            )
            stats = field(root, sample)
        elif mode == "review":
            stats = review(root, sample, binding)
        else:
            stats = full(root, sample, binding)
        return {
            "bytes": f.stat().st_size,
            "sha256": h(f.read_bytes()),
            "project_sha256": pins[sample + ".vcproj"],
            "store_sha256": pins["surfaces.vcobj"],
            **stats,
        }


def scan():
    bindings = read_doc(BASE / "remote.json")["samples"]
    require(len(bindings) == 5, "Missing case")
    kits = {
        s: {mode: audit(s, mode, b) for mode in ("field", "full")}
        for s, b in sorted(bindings.items())
    }
    sample = "PHerc0211"
    kits[sample]["review"] = audit(sample, "review", bindings[sample])
    return kits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write to a new file instead of checking the released index",
    )
    a = parser.parse_args()
    result = scan()
    if a.out:
        with a.out.open("x") as f:
            f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        require(result == read_doc(INDEX), "Release results changed")
    for s, d in result.items():
        print(
            s,
            d["full"]["surfaces"],
            "grids,",
            d["field"]["ct_bytes"],
            "CT bytes,",
            d["field"]["brush"]["changed"],
            "brush controls",
        )
