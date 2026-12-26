# SPDX-License-Identifier: MIT
"""Build or verify four small VC3D projects from two fixed December training boxes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_project
import field_return as fr
import local_ct
import local_source
import numpy as np
import project_check
from field_return import require
from region_grids import CREDIT, encoded, fresh, pin
from region_kit import INDEX_PIN, REGION, package

HERE = Path(__file__).resolve().parent
LEDGER = "offline.json"
OFFLINE_PIN = "415ff06a3a016a0f638797f22d75be6ec2ae8325356ffc69c6f3cfde3a8d4eff"
PLAN_PIN = "4b3ea568152aaf4e26728b13ad29f8b13ac622d47c48247d614f087f5732ddf7"
SURFACE_PIN = "b634d93ff8a065359030c93737143b3ebd122e1a5c1c629b9b496a956b6cb91f"
SEGMENTS = {"PHerc0343": "20261007213123", "PHerc0343P": "20250902170441"}
METHODS = ("axial", "profile")
DOCS = {
    "README.md": "LOCAL_DEMO.md",
    "DATA.md": "DATA.md",
    "LICENSE": "LICENSE",
    "field_return.py": "field_return.py",
}


# Four original, untrimmed GUI exports from independent copies of these projects.
EXPORTS = {
    "PHerc0343/axial": {
        "meta.json": "76ede4a2874d5ee8c8a19cd66375197a19dc64ceffb480ac14c32da95b353fbc",
        "x.tif": "bb94f8d7d357d9f035d2f85aa9b8d39a99f9244ab50ed7ba3671fe4d82acac96",
        "y.tif": "aa40323dfd591395b2eacc8bc8ba7b8e91b90d3ea040d1c3c15645d7f3b1f011",
        "z.tif": "b45c8c00fec01d1a913aad365507f09a1740ad92138fb0228350c06f5dd3b570",
    },
    "PHerc0343/profile": {
        "meta.json": "eb68fa90c9933a040c6685ee9202227cee3a32876c4e05a93f32748a48223028",
        "x.tif": "aacd168de05d9cdb9dbc66fc2e7b3046391910f3d1dd3d58acc525663912e168",
        "y.tif": "1af5bfbe726722934dcf3a4714632cf6dc0a918be08580c5d4752cc5a819ad3d",
        "z.tif": "b94e435ab555aaf551e3854a941865e2b6c4e57f0becaf4a42b7bfad7cbe0e4b",
    },
    "PHerc0343P/axial": {
        "meta.json": "b1271b51f8fbb9e7169220968d4b05e93aa04651db7e59ae6cbdcb9d5b519214",
        "x.tif": "d9b82ba48f8696bdd18497b56307408bc4a94c2fe21ba3256993ad5569769963",
        "y.tif": "8fbe16b1e361b33e56db549c68b9b4592837f8f8889c962ba001318454308792",
        "z.tif": "12c9111ae541b0749a9416217565f6f11dba69b08081007814b7920f1ee44582",
    },
    "PHerc0343P/profile": {
        "meta.json": "b14b8b562510b5f125bf8aeb221da11d2aabda615101781cba1b356cfd89e789",
        "x.tif": "bf2368efbb60226465d4eb7cc0a7b1fefe887620aa688b2ec6f216671b3434ea",
        "y.tif": "70a2eb7a15b3aa7eed816fb0ecc8d35a26859507f886426f1c67591f474f3b1f",
        "z.tif": "d8c01b4daf791c9495f40ce78a5fed4078f67c15dc6b8bff7024c67f426edd27",
    },
}


def requirements():
    """Use the release pins for the single-file return helper, including compressed TIFF."""
    deps = ("numpy==", "imagecodecs==", "tifffile==")
    lines = (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    selected = [line for line in lines if line.startswith(deps)]
    require(
        all(sum(line.startswith(d) for line in selected) == 1 for d in deps),
        "Missing or ambiguous field dependencies",
    )
    return ("\n".join(selected) + "\n").encode()


def inputs(sample, base):
    """Extract only the two authenticated clipped parent grids, no object stores."""
    seg = SEGMENTS[sample]
    plan = json.loads(local_source.checked(HERE / "results/slices/plan.json", PLAN_PIN))
    chosen = plan["samples"][sample][seg]["selected"]
    block = plan["blocks"][f"{sample}-{seg}-new"]
    require(
        all(chosen[k] == block[k] for k in ("zyx_start", "zyx_shape")),
        "Wrong training box",
    )
    idx = json.loads(local_source.checked(REGION / "index.json", INDEX_PIN))["samples"][
        sample
    ]
    archive = REGION / idx["archive"]
    require(pin(archive) == idx["sha256"], "Changed local kit")
    r, c = chosen["rc"]
    placements = {}
    with ZipFile(archive) as z:
        m = json.loads(z.read("manifest.json"))
        for method in METHODS:
            (row,) = [
                g
                for g in m["grids"]
                if (g["segment"], g["method"], g["version"]) == (seg, method, "clipped")
            ]
            parent = base / method
            parent.mkdir(parents=True)
            for name in fr.COMPONENTS:
                (parent / name).write_bytes(
                    z.read("input/" + row["directory"] + "/" + name)
                )
            xyz, _ = fr.read_grid(parent, row["shape_rc"], row["sha256"])
            window = xyz[r - 4 : r + 5, c - 4 : c + 5]
            require(
                window.shape == (9, 9, 3) and (window >= 0).all(),
                "Incomplete demo grid",
            )
            placements[method] = (row, window)
    sites = np.vstack([x.reshape(-1, 3) for _, x in placements.values()])
    start = np.floor(sites.min(0)).astype(int) - 16
    end = np.ceil(sites.max(0)).astype(int) + 17
    offset = start[::-1] - block["zyx_start"]
    size = (end - start)[::-1]
    require(
        (offset >= 0).all() and (offset + size <= block["zyx_shape"]).all(),
        "Outside the archived training box",
    )
    info = {
        "sample": sample,
        "segment": seg,
        "target": m["target"],
        "source_url": m["target_url"] + "/",
        "origin_xyz": start.tolist(),
        "shape_zyx": size.tolist(),
        "center_rc": [r, c],
        "grid_origin_rc": [r - 3, c - 3],
        "voxel_um": m["pitch_um"],
        "parent_block": block,
    }
    # Keep a full one-control ring in the parent for checking every
    # incident quad even when the brush moves the editable field boundary.
    return info, {
        key: (row, window[1:-1, 1:-1]) for key, (row, window) in placements.items()
    }


def crop(info, cache):
    """Read and authenticate the complete existing box, then take the declared subarray."""
    block = info["parent_block"]
    pins = json.loads(
        local_source.checked(HERE / "results/slices/surface_bytes.json", SURFACE_PIN)
    )
    scan = local_ct.volume(info["sample"], "new", cache, fetch=False, pins=pins)
    data = scan.box(block["zyx_start"], block["zyx_shape"])
    require(
        local_source.digest(data.tobytes()) == block["sha256"],
        "Training box digest mismatch",
    )
    pos = np.asarray(info["origin_xyz"][::-1]) - block["zyx_start"]
    return data[
        tuple(slice(a, a + n) for a, n in zip(pos, info["shape_zyx"], strict=True))
    ].copy()


def native(binary, mode, folder, spec):
    require(mode in ("create", "check"), "Unknown action")
    with TemporaryDirectory() as tmp:
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")
        }
        env.update(
            {
                k: tmp
                for k in (
                    "HOME",
                    "TMPDIR",
                    "XDG_CONFIG_HOME",
                    "XDG_CACHE_HOME",
                    "VC3D_CONFIG_DIR",
                )
            }
        )
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            AWS_EC2_METADATA_DISABLED="true",
        )
        report = json.loads(
            subprocess.check_output(
                [str(binary.resolve(strict=True)), mode, str(folder.resolve())],
                cwd=tmp,
                env=env,
                timeout=90,
            )
        )
    expected = {
        k: spec[k]
        for k in ("sample", "volume", "scale", "voxel_um", "ct_sha256", "shape_zyx")
    }
    expected.update(
        controls=49,
        ct_bytes=int(np.prod(spec["shape_zyx"])),
        surface_uuid=fr.numeric_id(spec),
    )
    require(report == expected, "Native report mismatch")
    wal = folder / "surfaces.vcobj-wal"
    require(
        (not wal.exists() or wal.stat().st_size == 0)
        and not (folder / "surfaces.vcobj-journal").exists(),
        "Uncommitted native writes",
    )
    return report


def identities(info, digest, method):
    x, y, z = info["origin_xyz"]
    volume = f"ct-{info['sample']}-{info['target']}-x{x}-y{y}-z{z}-{digest[:12]}"
    return volume, f"{info['segment']}-{method}-7x7-local-{digest[:12]}"


def build_fields(root, cache, binary):
    """Construct independent, identically framed pairs. Never reuse a user store."""
    reports = {}
    for sample in SEGMENTS:
        with TemporaryDirectory() as tmp:
            info, points = inputs(sample, Path(tmp))
            block = crop(info, cache)
            digest = local_source.digest(block.tobytes())
            for method, (row, xyz) in points.items():
                folder = root / sample / method
                folder.mkdir(parents=True)
                vid, title = identities(info, digest, method)
                local = (xyz.astype(float) - info["origin_xyz"]).astype("<f4")
                require(
                    np.array_equal(local.astype(float) + info["origin_xyz"], xyz),
                    "Lossy local translation",
                )
                field_project.write_volume(
                    block, folder / "ct.zarr", vid, info["voxel_um"]
                )
                field_project.grid_files(
                    folder / "local.tifxyz", local, row["scale"], title
                )
                shutil.copytree(Path(tmp) / method, folder / "parent.tifxyz")
                spec = {
                    **info,
                    "format": "villa-field-1",
                    "method": method,
                    "level": 0,
                    "ct_sha256": digest,
                    "parent_directory": row["directory"],
                    "parent_files": row["sha256"],
                    "parent_shape_rc": row["shape_rc"],
                    "local_files": field_project.files(folder / "local.tifxyz"),
                    "local_shape_rc": [7, 7],
                    "scale": row["scale"],
                    "volume": vid,
                    "surface": title,
                    "credit": CREDIT,
                }
                (folder / "field.json").write_bytes(encoded(spec))
                first = native(binary, "create", folder, spec)
                require(
                    native(binary, "check", folder, spec) == first,
                    "Native read differed on reopening",
                )
                reports[f"{sample}/{method}"] = first
    return reports


def listing(sample, shape):
    """Exact project inventory, excluding transient databases, journals and locks."""
    files = set(DOCS) | {"native.json", "requirements.txt"}
    for method in METHODS:
        prefix = f"{sample}/{method}/"
        parts = {
            sample + ".vcproj",
            "field.json",
            "surfaces.vcobj",
            "ct.zarr/.zarray",
            "ct.zarr/.zattrs",
            "ct.zarr/meta.json",
        }
        parts.update(
            directory + "/" + file
            for directory in ("parent.tifxyz", "local.tifxyz", "example-edit.tifxyz")
            for file in fr.COMPONENTS
        )
        parts.update(
            "ct.zarr/" + ".".join(map(str, idx))
            for idx in np.ndindex(*((n + 63) // 64 for n in shape))
        )
        files.update(prefix + f for f in parts)
    return files


def check_field(folder, info, method, original):
    spec, parent, _, reference = fr.load_field(folder)
    row, points = original
    require(
        all(spec[k] == v for k, v in info.items()) and spec["method"] == method,
        "Wrong field address",
    )
    require(
        spec["parent_files"] == row["sha256"]
        and spec["parent_directory"] == row["directory"]
        and spec["scale"] == row["scale"],
        "Different reference grid",
    )
    require(
        (spec["volume"], spec["surface"])
        == identities(info, spec["ct_sha256"], method),
        "Incorrect local identity",
    )
    require(
        np.array_equal(reference.astype(float) + info["origin_xyz"], points),
        "Lost precision in the local frame",
    )
    require(
        reference.min() >= 16
        and (reference <= np.asarray(info["shape_zyx"][::-1]) - 17).all(),
        "Inadequate margin",
    )
    project_check.project(folder, info["sample"], "ct.zarr", spec["volume"], False)
    with closing(project_check.stamp(folder)) as db:
        require(
            db.execute("PRAGMA freelist_count").fetchone() == (0,)
            and db.execute(
                "SELECT created_by,created_host,changed_by,changed_host FROM objects"
            ).fetchall()
            == [("Papyrus surface transfer", "offline-builder") * 2],
            "Unexpected store contents",
        )
    xyz, _ = fr.read_store(folder / "surfaces.vcobj", spec)
    require(
        xyz.tobytes() == reference.tobytes(), "Native coordinates differ from the input"
    )
    # Require all incident faces even at the edited rim. Use the unchanged
    # reference to reject any pre-existing folds in that local neighborhood.
    r, c = info["center_rc"]
    ring = parent[r - 4 : r + 5, c - 4 : c + 5]
    require(ring.shape == (9, 9, 3) and (ring >= 0).all(), "Missing outer controls")
    fr.check_faces(ring, ring)
    data = fr.volume(folder, spec)
    require(data.any(), "Empty demonstration volume")
    return spec, data


def example(folder, sample, method):
    """Replay the recorded stroke, checking its native identity and all neighboring faces."""
    spec, parent, _, ref = fr.load_field(folder)
    files = EXPORTS[f"{sample}/{method}"]
    edit, meta = fr.read_grid(folder / "example-edit.tifxyz", [7, 7], files)
    delta = np.linalg.norm(edit.astype(float) - ref, axis=2)
    require(
        np.count_nonzero(delta == delta.max()) == 1
        and delta[3, 3] == delta.max()
        and abs(float(delta[3, 3]) - 0.2) < 0.00001,
        "Unexpected brush peak",
    )
    _, report = fr.apply(spec, parent, ref, edit, meta, include_rim=True)
    require(
        report["boundary_moved"] and report["changed"] == 49,
        "Unexpected example stroke",
    )
    return {
        "sha256": files,
        "local_xyz_sha256": fr.h(edit.astype("<f4").tobytes()),
        "returned_xyz_sha256": report["xyz_sha256"],
        "changed": report["changed"],
        "boundary_moved": report["boundary_moved"],
        "max_motion_voxels": report["max_motion_voxels"],
        "max_rounding_error_voxels": report["max_rounding_error_voxels"],
    }


def recorded_edits(root):
    """The desktop edits are source observations. Copy only the 16 pinned members."""
    ledger = json.loads(local_source.checked(REGION / LEDGER, OFFLINE_PIN))[
        "sample_kits"
    ]
    for sample in SEGMENTS:
        archive = REGION / (sample + "-offline.zip")
        require(pin(archive) == ledger[sample]["sha256"], "Different demo archive")
        with ZipFile(archive) as z:
            for method in METHODS:
                name = f"{sample}/{method}"
                edit = name + "/example-edit.tifxyz"
                (root / edit).mkdir()
                for component, digest in EXPORTS[name].items():
                    item = z.getinfo(edit + "/" + component)
                    require(item.file_size < 100_000, "Oversize example file")
                    data = z.read(item)
                    require(fr.h(data) == digest, "Example file changed")
                    (root / edit / component).write_bytes(data)


def verify(archive, sample, cache=None, binary=None):
    """Read project bytes only from a pinned or newly built demo ZIP."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "unpacked"
        pins = project_check.members(archive, root)
        info, positions = inputs(sample, base / "source")
        require(
            set(pins) == listing(sample, info["shape_zyx"]), "Unexpected demo contents"
        )
        for name, src in DOCS.items():
            require(pins[name] == pin(HERE / src), "Different demo guide or credit")
        require(
            pins["requirements.txt"] == local_source.digest(requirements()),
            "Different field dependencies",
        )
        reports = fr.read_doc(root / "native.json")
        require(set(reports) == set(METHODS), "Wrong native receipt")
        expected = crop(info, cache) if cache is not None else None
        rows = {}
        for method in METHODS:
            folder = root / sample / method
            spec, data = check_field(folder, info, method, positions[method])
            if expected is None:
                expected = data
            require(
                np.array_equal(data, expected),
                "Different CT between placements or crop",
            )
            # Check both declared voxels and the padding outside partial Zarr chunks.
            ref = base / method
            field_project.write_volume(expected, ref, spec["volume"], spec["voxel_um"])
            require(
                field_project.files(ref) == field_project.files(folder / "ct.zarr"),
                "Zarr chunk or metadata difference",
            )
            report = {
                k: spec[k]
                for k in (
                    "sample",
                    "volume",
                    "scale",
                    "voxel_um",
                    "shape_zyx",
                    "ct_sha256",
                )
            }
            report.update(
                controls=49, ct_bytes=int(data.nbytes), surface_uuid=fr.numeric_id(spec)
            )
            require(reports[method] == report, "Unexpected native receipt")
            store = pin(folder / "surfaces.vcobj")
            if binary:
                require(
                    native(binary, "check", folder, spec) == report,
                    "Native read differs",
                )
                require(
                    pin(folder / "surfaces.vcobj") == store, "Store changed on replay"
                )
            rows[method] = {
                "grid": spec["parent_directory"],
                "example_edit": example(folder, sample, method),
                "store_sha256": store,
                "project_sha256": pin(folder / (sample + ".vcproj")),
                "native": report,
                "center_xyz": positions[method][1][3, 3].tolist(),
            }
        return {
            **info,
            "archive": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": pin(archive),
            "projects": rows,
        }


def publishable(root, reports, out, cache, binary):
    """Assemble one ZIP per scan from freshly built, closed working copies."""
    releases = {}
    for sample in SEGMENTS:
        name = sample + "-offline.zip"
        receipt = {method: reports[f"{sample}/{method}"] for method in METHODS}
        doc = root / sample / "native.json"
        doc.write_bytes(encoded(receipt))
        files = {
            n: root / n for n in sorted(listing(sample, receipt["axial"]["shape_zyx"]))
        }
        files["native.json"] = doc
        req = root / sample / "requirements.txt"
        req.write_bytes(requirements())
        files["requirements.txt"] = req
        for member, src in DOCS.items():
            files[member] = HERE / src
        package(files, out / name)
        releases[sample] = verify(out / name, sample, cache, binary)
    (out / LEDGER).write_bytes(
        encoded(
            {"format": "local-ct-pairs-1", "credit": CREDIT, "sample_kits": releases}
        )
    )
    return releases


def build(out, cache, binary):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        reports = build_fields(root, cache, binary)
        recorded_edits(root)
        return publishable(root, reports, out, cache, binary)


def replay(cache=None, binary=None):
    entries = json.loads(local_source.checked(REGION / LEDGER, OFFLINE_PIN))[
        "sample_kits"
    ]
    require(set(entries) == set(SEGMENTS), "Wrong demo list")
    for sample, expected in entries.items():
        archive = REGION / (sample + "-offline.zip")
        require(pin(archive) == expected["sha256"], "Different demo archive")
        require(
            verify(archive, sample, cache, binary) == expected, "Demo summary differs"
        )
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--verify",
        action="store_true",
        help="Check the two published demo ZIPs (default)",
    )
    g.add_argument(
        "--build",
        type=Path,
        metavar="NEW_DIR",
        help="Rebuild both kits from the local training-box cache",
    )
    p.add_argument(
        "--binary", type=Path, help="Also test with this trusted field_store executable"
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Also compare with the pinned slice cache. No downloads.",
    )
    args = p.parse_args()
    if args.build and not (args.cache and args.binary):
        p.error("--build needs --cache and --binary")
    try:
        if args.build:
            entries = fresh(args.build, lambda d: build(d, args.cache, args.binary))
        else:
            entries = replay(args.cache, args.binary)
    except (
        OSError,
        ValueError,
        KeyError,
        sqlite3.Error,
        subprocess.SubprocessError,
        BadZipFile,
    ) as e:
        p.error(str(e))
    for sample, row in entries.items():
        print(
            sample,
            "·",
            row["segment"],
            row["center_rc"],
            "· two 7x7 grids with shared ZYX shape",
            row["shape_zyx"],
        )


if __name__ == "__main__":
    main()
