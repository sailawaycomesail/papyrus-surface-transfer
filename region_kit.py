# SPDX-License-Identifier: MIT
"""Verify the published local transfer kits or build fresh native projects offline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import uuid
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import local_source as source
import numpy as np
import project_check
from field_return import NAMESPACE, read_doc, require
from region_grids import (
    CREDIT,
    LEGEND,
    METHODS,
    VERSIONS,
    encoded,
    fresh,
    pin,
    write_geometry,
)

HERE = Path(__file__).resolve().parent
REGION = HERE / "results/region"
INDEX_PIN = "b75c6e8caf8dd9b5f4317358d2645e99156a0d058719023bd015652857ca3c17"
EXTRAS = {
    "DATA.md": "DATA.md",
    "LICENSE": "LICENSE",
    "README.md": "LOCAL_KIT.md",
    "region_point.py": "region_point.py",
}
# Index of a previously decoded training window and the SHA-256 of its
# central 64^3 destination cube. Every byte in each identified cube is nonzero.
WITNESS = {
    "PHerc0343": (
        0,
        "ba7eff25d75d94b8b6c0d7085402a351687331820c7a60d64d7347c94ba6ff96",
    ),
    "PHerc0343P": (
        1,
        "bddff1b7449fd7342dae6d5d1bd3d8af9ce48c479a400b063464efada11a8fb1",
    ),
}


def url_id(url):
    """Villa's vc3dVolumeId spelling for this exact level-zero Zarr URL."""
    value = 14695981039346656037
    for b in url.encode():
        value = ((value ^ b) * 1099511628211) % (1 << 64)
    return url.rsplit("/", 1)[1] + f"-{value:016x}"


def binding(m):
    sample = m["sample"]
    scan = source.scan(sample, "new")
    idx, digest = WITNESS[sample]
    row = source.load("training")[sample]["rows"][idx]
    require(
        row["reliable"] and row["row"]["split"] == "train", "Changed training witness"
    )
    url = source.BASE + scan["path"].rstrip("/")
    require(m["target"] == scan["id"] and url == m["target_url"], "Wrong target")
    return {
        "sample": sample,
        "volume": m["target"],
        "url": url,
        "url_id": url_id(url),
        "pitch_um": m["pitch_um"],
        "shape_zyx": scan["header"]["shape"],
        "header_sha256": scan["sha256"],
        "stored_surfaces": len(m["grids"]),
        "valid_controls": m["counts"]["retained"],
        "training_index": idx,
        "training_window_sha256": row["dest_sha256"],
        "chunk_zyx": row["row"]["ijk"],
        "sha256": digest,
        "nonzero": 64**3,
        "baseline_catalog_surfaces": len(m["grids"]),
        "baseline_direct_surfaces": 0,
    }


def verify_witnesses(cache):
    """Optional independent read of the two historical *training* windows only."""
    from local_ct import volume

    pins = source.load("train_bytes")
    for sample, (idx, expected) in WITNESS.items():
        row = source.load("training")[sample]["rows"][idx]
        z, y, x = row["row"]["ijk"]
        require(
            row["row"]["split"] == "train" and row["reliable"],
            "Expected training witness",
        )
        scan = volume(sample, "new", cache, fetch=False, pins=pins)
        window = scan.box(((z - 1) * 64, y * 64, x * 64), (192, 64, 64))
        cube = window[64:128]
        require(
            source.digest(window.tobytes()) == row["dest_sha256"]
            and source.digest(cube.tobytes()) == expected
            and np.count_nonzero(cube) == 64**3,
            "Changed CT witness",
        )


def store_check(folder, m, b):
    """Decode the closed native store independently of Villa and verify both scale fields."""
    project_check.project(folder, m["sample"], b["url"], m["target"], True)
    names = {row["directory"][:-7]: row for row in m["grids"]}
    require(len(names) == len(m["grids"]), "Duplicate grid name")
    with closing(project_check.stamp(folder)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        require(
            db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
            and not db.execute("PRAGMA foreign_key_check").fetchall()
            and db.execute("PRAGMA freelist_count").fetchone() == (0,),
            "Unexpected SQLite state",
        )
        for query in (
            "created_by,created_host FROM objects",
            "changed_by,changed_host FROM objects",
            "author,hostname FROM journal",
            "created_by,created_host FROM geometry_revisions",
            "author,host FROM store_commits",
        ):
            require(
                set(db.execute("SELECT " + query))
                == {("Papyrus surface transfer", "offline-builder")},
                "Unexpected author metadata",
            )
        require(
            db.execute("SELECT count(*) FROM objects").fetchone() == (len(names) + 1,),
            "Unexpected extra objects",
        )
        links = db.execute(
            "SELECT meta FROM objects WHERE kind='volume_transform' AND state=0"
        ).fetchall()
        require(len(links) == 1, "Missing or ambiguous volume link")
        t = json.loads(links[0][0])["registration"]
        require(
            t["source_volume"] == m["target"]
            and t["target_volume"] == b["url_id"]
            and np.array_equal(t["matrix"], np.eye(3, 4)),
            "Wrong volume identity",
        )
        query = """SELECT o.name,o.uuid,o.coordinate_volume,o.coordinate_scale,
                        o.geometry_manifest,o.data_checksum,s.scale,s.scale_y
                 FROM objects o JOIN surfaces s ON o.id=s.object_id
                 WHERE o.kind='surface' AND o.state=0"""
        for name, uid, volume, level, geo, digest, sx, sy in db.execute(query):
            row = names.pop(name)
            require(
                volume == m["target"]
                and level == 1
                and uuid.UUID(bytes=uid)
                == uuid.uuid5(NAMESPACE, f"surface:{volume}:{name}"),
                "Surface identity changed",
            )
            doc = json.loads(geo)
            require(
                source.digest(geo.encode()) == digest
                and doc["attributes"]["scale"] == row["scale"] == [sx, sy],
                "Scale or manifest changed",
            )
            a = doc["arrays"]["points"]
            require(
                a["dtype"] == "<f4"
                and a["shape"] == row["shape_rc"] + [3]
                and a["storage"]["tile_size"] == 128,
                "Invalid array layout",
            )
            tiles = iter(a["chunks"])
            arr = np.empty(a["shape"], "<f4")
            for y in range(0, len(arr), 128):
                for x in range(0, arr.shape[1], 128):
                    tile = arr[y : y + 128, x : x + 128]
                    key = next(tiles, None)
                    require(key is not None, "Missing tile")
                    blob = db.execute(
                        "SELECT data FROM geometry_chunks WHERE hash=?",
                        (bytes.fromhex(key),),
                    ).fetchone()
                    require(
                        blob
                        and len(blob[0]) == tile.nbytes
                        and source.digest(blob[0]) == key,
                        "Changed point tile",
                    )
                    tile[:] = np.frombuffer(blob[0], "<f4").reshape(tile.shape)
            valid = (arr >= 0).all(-1)
            require(
                next(tiles, None) is None
                and int(valid.sum()) == row["retained"]
                and (arr[~valid] == -1).all()
                and source.digest(arr.tobytes()) == row["xyz_sha256"],
                "Store does not match the transferred grid",
            )
        require(not names, "Incomplete store")


def native(binary, mode, root, b, m):
    """Use only deferred-resolution operations on a fresh disposable tree."""
    require(mode in ("compare", "check"), "Unsupported native action")
    with TemporaryDirectory() as runtime:
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")
        }
        for k in (
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "VC3D_CONFIG_DIR",
        ):
            env[k] = runtime
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            AWS_EC2_METADATA_DISABLED="true",
        )
        (Path(runtime) / "VC3D.ini").write_text(
            "[perf]\nremote_download_automatic=false\nremote_download_parallelism=1\n"
        )
        result = subprocess.run(
            [str(binary.resolve(strict=True)), mode, str(root.resolve())],
            cwd=runtime,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            timeout=180,
        )
    report = json.loads(result.stdout)
    require(report == expected_native(b, m, mode), "Unexpected native readback")
    wal = root / "kit/surfaces.vcobj-wal"
    require(
        (not wal.exists() or wal.stat().st_size == 0)
        and not (root / "kit/surfaces.vcobj-journal").exists(),
        "Native store has pending writes",
    )
    return report


def expected_native(b, m, mode):
    slots = sum(r["shape_rc"][0] * r["shape_rc"][1] for r in m["grids"])
    result = {
        "mode": mode,
        "sample": b["sample"],
        "url_id": b["url_id"],
        "volume": b["volume"],
        "catalog_graph": False,
        "surfaces": b["stored_surfaces"],
        "valid_controls": b["valid_controls"],
        "slots": slots,
        "wrong_ids_rejected": len(m["grids"]),
    }
    if mode == "compare":
        result.update(
            unlinked_catalog_surfaces=len(m["grids"]), unlinked_url_surfaces=0
        )
    return result


def members(root, m):
    """Explicit allowlist. Never package an application cache, lock or journal."""
    files = {
        "manifest.json",
        "native.json",
        "binding.json",
        "surfaces.vcobj",
        m["sample"] + ".vcproj",
        *EXTRAS,
    }
    files.update(
        "masks/" + s + "/" + k
        for s, r in m["segments"].items()
        for k in r["mask_sha256"]
    )
    files.update(
        "input/" + r["directory"] + "/" + k for r in m["grids"] for k in r["sha256"]
    )
    return {name: root / name for name in sorted(files)}


def package(files, archive):
    checks = "".join(f"{pin(f)}  {n}\n" for n, f in files.items())
    with ZipFile(archive, "x") as z:
        for name in sorted([*files, "SHA256SUMS"]):
            info = ZipInfo(name, date_time=(2026, 12, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            data = checks.encode() if name == "SHA256SUMS" else files[name].read_bytes()
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def summary(m, pins, archive):
    return {
        "archive": archive.name,
        "sha256": pin(archive),
        "bytes": archive.stat().st_size,
        "project_sha256": pins[m["sample"] + ".vcproj"],
        "store_sha256": pins["surfaces.vcobj"],
        "manifest_sha256": pins["manifest.json"],
        "target": m["target"],
        "source": m["source"],
        "acquisition": m["acquisition"],
        "counts_by_address": m["counts_by_address"],
        "placements": m["counts"],
        "methods": list(METHODS),
        "versions": list(VERSIONS),
        "native": {
            mode: expected_native(binding(m), m, mode) for mode in ("compare", "check")
        },
        "native_sha256": pins["native.json"],
        "segments": m["segments"],
    }


def verify(archive, sample, binary=None):
    """Freshly extract, compare with a full source replay, then inspect SQLite."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "unpacked"
        pins = project_check.members(archive, root)
        rebuilt = base / "geometry"
        m = write_geometry(sample, rebuilt)
        require(set(pins) == set(members(root, m)), "Unexpected inventory")
        for name, src in EXTRAS.items():
            require(
                pins[name] == pin(HERE / src),
                "Changed guide, license, credits or point reader",
            )
        # The reference environment is required for byte-exact grid replay.
        for f in rebuilt.rglob("*"):
            if f.is_file():
                require(
                    pin(f) == pins[f.relative_to(rebuilt).as_posix()],
                    "Different geometry or masks",
                )
        b = binding(m)
        require(
            read_doc(root / "binding.json") == b
            and read_doc(root / "native.json")
            == {mode: expected_native(b, m, mode) for mode in ("compare", "check")},
            "Incorrect scan or native report",
        )
        store_check(root, m, b)
        if binary is not None:
            # Only the new temp copy can acquire native sidecars.
            kit = root / "kit"
            kit.mkdir()
            for file in ("manifest.json", sample + ".vcproj", "surfaces.vcobj"):
                shutil.copyfile(root / file, kit / file)
            native(binary, "check", root, b, m)
            require(
                pin(kit / "surfaces.vcobj") == pins["surfaces.vcobj"],
                "Read altered database",
            )
        return summary(m, pins, archive)


def make(sample, output, binary):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        m = write_geometry(sample, root)
        b = binding(m)
        (root / "binding.json").write_bytes(encoded(b))
        kit = root / "kit"
        kit.mkdir()
        shutil.copyfile(root / "manifest.json", kit / "manifest.json")
        reports = {}
        for mode in ("compare", "check"):
            reports[mode] = native(binary, mode, root, b, m)
        require(
            pin(root / "control" / (sample + ".vcproj"))
            == pin(kit / (sample + ".vcproj")),
            "Control project differs",
        )
        store_check(kit, m, b)
        (root / "native.json").write_bytes(encoded(reports))
        for name, src in EXTRAS.items():
            shutil.copyfile(HERE / src, root / name)
        files = members(root, m)
        for name in (sample + ".vcproj", "surfaces.vcobj"):
            files[name] = kit / name
        archive = output / (sample + "-local.zip")
        package(files, archive)
        return verify(archive, sample, binary)


def build(output, binary):
    samples = {sample: make(sample, output, binary) for sample in source.SAMPLES}
    (output / "index.json").write_bytes(
        encoded(
            {
                "format": "local-kits-1",
                "credit": CREDIT,
                "legend": LEGEND,
                "samples": samples,
            }
        )
    )
    return samples


def replay(binary=None):
    require(pin(REGION / "index.json") == INDEX_PIN, "Changed region index")
    index = read_doc(REGION / "index.json")
    require(
        set(index["samples"]) == set(source.SAMPLES) and index["legend"] == LEGEND,
        "Unexpected index",
    )
    for sample, item in index["samples"].items():
        archive = REGION / (sample + "-local.zip")
        require(pin(archive) == item["sha256"], "Changed published ZIP")
        require(verify(archive, sample, binary) == item, "Published index differs")
    return index["samples"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--build",
        type=Path,
        metavar="NEW_DIR",
        help="Make new kits with a trusted local remote_store",
    )
    action.add_argument(
        "--verify", action="store_true", help="Check both published kits (default)"
    )
    p.add_argument(
        "--binary",
        type=Path,
        help="Also use this trusted local remote_store for native readback",
    )
    p.add_argument(
        "--witness-cache",
        type=Path,
        help="Also verify two prior training windows in this local cache, without downloading",
    )
    args = p.parse_args()
    if args.build and not args.binary:
        p.error("--build needs --binary")
    try:
        if args.witness_cache is not None:
            verify_witnesses(args.witness_cache)
            print("Both cached CT witnesses match")
        results = (
            fresh(args.build, lambda root: build(root, args.binary))
            if args.build
            else replay(args.binary)
        )
    except (
        OSError,
        ValueError,
        KeyError,
        sqlite3.Error,
        subprocess.SubprocessError,
        BadZipFile,
    ) as e:
        p.error(str(e))
    for sample, item in results.items():
        print(
            sample,
            item["placements"]["grids"],
            "grids,",
            item["counts_by_address"]["clipped"],
            "clipped controls per method",
        )


if __name__ == "__main__":
    main()
