# SPDX-License-Identifier: MIT
"""Return a PHerc0343P December field edit to three registered TIFXYZ grids."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_return as field
import fine_projection as fine
import numpy as np
import requests
import shift_return
import tifffile
from field_return import require
from fine_projection import FINE, PINS, SAMPLE, SEG, SIZES, check_path, new_path
from local_source import digest, grid

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/"
MESH = ROOT + f"segments/{SEG}--4_b2/mesh/{SEG}-on-{FINE}-2.215um-t2.tifxyz/"
FILES = {
    "r2-transform.json": ROOT
    + f"transforms/{fine.HISTORICAL}-to-{FINE}-r2/fit/transform.json",
    **{f"{SEG}-t2-{k}": MESH + k for k in field.COMPONENTS},
}
ARCHIVE = (
    Path(field.__file__).resolve().parent / "results/region/PHerc0343P-offline.zip"
)

# Concatenated original x.tif, y.tif, z.tif and meta.json bytes in that order.
STROKES = {
    "axial": "6b2f1d1aa742eab9f3b5d2cd3c6710baead361e55db294e61674169eadb5b690",
    "profile": "4e581b4e4c8993467de78fa0fa99420ac9025e1274df1ea83e40e20224cb8a51",
}
# SHA-256 of uncompressed interleaved XYZ, H×W×3 little-endian float32.
EXPECTED = {
    "axial": {
        "december": "216ecdaa12cd9e45173d1adbc8a0e63bf1d7def45c04cbe6529d0976ef5c11b0",
        "historical": "f64b825aee112b8231b3d0db9d200f54fb08871f73853f4f04ecb06aa27776a9",
        "fine": "684f897babc524c28db2fabe31d77bdf859277260c979bdf66cb7a46b611382a",
    },
    "profile": {
        "december": "6b163247115da033cceb33f15bc26f5ac8666355249479374ae6f8d5486ce35b",
        "historical": "45d81ec3318c9317bfaf9cd674876a15226f38acd110bcd082e3af696cc110e3",
        "fine": "576b6a4a91f63edf14efb743e93553ad690b3a6d4592ecdd7c7517656d2fcc21",
    },
}


def source_files(cache, fetch=False):
    """Read only verified geometry. Network access is explicitly opt-in."""
    cache = check_path(cache)
    require(not cache.exists() or cache.is_dir(), "Use a separate cache directory")
    missing = []
    for name in FILES:
        path = check_path(cache / name)
        if path.exists():
            fine.pinned(path)
        else:
            missing.append(name)
    if missing and not fetch:
        raise FileNotFoundError(
            f"Missing {missing[0]}. Use --fetch to populate the geometry cache."
        )
    for name in missing:
        size = SIZES[name]
        with requests.Session() as session:
            session.trust_env = False
            with session.get(
                FILES[name],
                stream=True,
                headers={"Accept-Encoding": "identity"},
                allow_redirects=False,
                timeout=(8, 30),
            ) as reply:
                require(
                    reply.status_code == 200
                    and reply.headers.get("Content-Length") == str(size)
                    and reply.headers.get("Content-Encoding", "identity") == "identity",
                    "Unexpected response for " + name,
                )
                raw = reply.raw.read(size + 1, decode_content=False)
        require(
            len(raw) == size and digest(raw) == PINS[name],
            "Unexpected content for " + name,
        )
        cache.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=cache) as folder:
            stage = Path(folder) / "payload"
            stage.write_bytes(raw)
            (cache / name).hardlink_to(stage)
    return fine.inputs(cache)


def _paths(cache, output, *sources):
    cache = check_path(cache).resolve()
    paths = [check_path(src).resolve() for src in sources]
    for src in paths:
        require(
            not cache.is_relative_to(src) and not src.is_relative_to(cache),
            "Use a cache separate from the input paths",
        )
    if output is not None:
        dest = new_path(output).resolve()
        for src in [cache, *paths]:
            require(
                not dest.is_relative_to(src) and not src.is_relative_to(dest),
                "Separate output and input paths",
            )


def _small(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 1024**2,
        "Expected a small regular geometry file",
    )


def local_edit(spec, edit):
    """Read a complete local grid or a committed, cleanly closed object store."""
    check_path(edit)
    if edit.is_dir():
        for k in field.COMPONENTS:
            _small(edit / k)
        xyz, meta = field.read_grid(edit, spec["local_shape_rc"])
        for k in field.COMPONENTS[:3]:
            with tifffile.TiffFile(edit / k) as src:
                require(
                    src.pages[0].tags.valueof("Orientation", 1) == 1,
                    "Use top-left TIFF orientation",
                )
        if "bbox" in meta:
            bounds = [xyz.min((0, 1)).tolist(), xyz.max((0, 1)).tolist()]
            require(
                meta["bbox"] == bounds, "Export bounding box does not match its XYZ"
            )
        mode = "export"
    else:
        require(
            edit.suffix == ".vcobj", "Use a complete TIFXYZ export or a closed .vcobj"
        )
        # An extra check for leftover shared memory, beyond closed_store().
        shm = Path(str(edit) + "-shm")
        require(
            not shm.exists() and not shm.is_symlink(),
            "Close VC3D cleanly first. Do not delete store sidecars.",
        )
        xyz, meta = field.read_store(edit, spec)
        mode = "store"
    require(
        isinstance(meta.get("coordinates"), dict)
        and type(meta["coordinates"].get("scale_factor")) in (int, float)
        and isinstance(meta.get("tiff_dimensions"), list)
        and all(type(v) is int for v in meta["tiff_dimensions"]),
        "Malformed scale or dimensions",
    )
    return xyz, meta, mode


def _read(root, edit):
    """Authenticate the two supported original field geometries. No volume IO."""
    _small(root / "field.json")
    sha = digest(field.blob(root / "field.json"))
    pair = shift_return.FIELDS.get(sha)
    require(pair is not None and pair[0] == SAMPLE, "Use an original PHerc0343P field")
    for dirname in ("parent.tifxyz", "local.tifxyz"):
        folder = check_path(root / dirname)
        for k in field.COMPONENTS:
            _small(folder / k)
    spec, parent, _, ref = field.load_field(root)
    require(
        (spec["sample"], spec["method"]) == pair
        and spec["segment"] == SEG
        and spec["target"] == fine.DECEMBER
        and spec["grid_origin_rc"] == [82, 72],
        "Wrong supported field",
    )
    xyz, meta, mode = local_edit(spec, edit)
    return spec, parent, ref, xyz, meta, mode, sha


def _compute(root, edit, cache, include_rim, fetch):
    spec, parent, ref, xyz, meta, mode, manifest = _read(root, edit)
    december, a = field.apply(spec, parent, ref, xyz, meta, include_rim=include_rim)
    historical, b = shift_return.place(spec, parent, december)
    old = grid(SAMPLE, SEG)
    base, header, t = source_files(cache, fetch)
    projected, c = fine.place(old, historical, base, t)
    changed = np.any(december != parent, axis=-1)
    require(
        np.array_equal(changed, np.any(old != historical, axis=-1))
        and a["changed"] == b["changed"] == c["changed"],
        "Different changed controls",
    )
    c["December_return"] = {k: v for k, v in b.items() if k != "edits"} | {
        "december_xyz_sha256": a["xyz_sha256"]
    }
    frames = {
        "december": (december, a, spec["scale"], 8.64),
        "historical": (historical, b, spec["scale"], 8.64),
        "fine": (projected, c, header["scale"], 2.215),
    }
    c.update(
        input_mode=mode,
        field_sha256=manifest,
        edit_xyz_sha256=digest(xyz.tobytes()),
        boundary_moved=a["boundary_moved"],
        source_sha256=dict(PINS),
        changed_rc=np.argwhere(changed).tolist(),
    )
    c["frames"] = {}
    for role, (arr, report, scale, pitch) in frames.items():
        sha = digest(arr.tobytes())
        require(report["xyz_sha256"] == sha, "Output digest mismatch")
        target = report["target"]
        label = f"{SEG}-{spec['method']}-{sha[:12]}-on-{target}"
        c["frames"][role] = {
            "name": label,
            "volume": target,
            "voxel_um": pitch,
            "scale": scale,
            "xyz_sha256": sha,
            "uuid": field.numeric_id({"volume": target, "surface": label}),
            "valid_controls": int((arr >= 0).all(-1).sum()),
        }
    return frames


def _write(dest, frames):
    dest.mkdir()
    for role, (xyz, report, scale, _) in frames.items():
        folder = dest / role
        folder.mkdir()
        info = frames["fine"][1]["frames"][role]
        label = info["name"]
        meta = fine.write_grid(
            folder / (label + ".tifxyz"), xyz, label, info["volume"], scale
        )
        require(meta["uuid"] == info["uuid"], "Grid identity mismatch")
        field.store_doc(folder / "return.json", report)
        require(
            field.read_doc(folder / "return.json") == report,
            "Report verification failed",
        )


def _save(output, jobs):
    if output is None:
        return
    dest = new_path(output)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "bundle"
        if len(jobs) > 1:
            stage.mkdir()
        for name, frames in jobs.items():
            _write(stage / name if len(jobs) > 1 else stage, frames)
        fine.publish(stage, dest)


def apply(root, edit, cache, *, include_rim=False, fetch=False, output=None):
    """Validate one original local field and edit, optionally writing all three frames."""
    root, edit, cache = map(Path, (root, edit, cache))
    _paths(cache, output, root, edit)
    frames = _compute(root, edit, cache, include_rim, fetch)
    _save(output, {"one": frames})
    return frames["fine"][1]


def _example(z, root, method):
    """Copy only the fixed geometry entries, never archive-controlled paths."""
    names = ["field.json"] + [
        f"{d}.tifxyz/{k}"
        for d in ("local", "parent", "example-edit")
        for k in field.COMPONENTS
    ]
    members = z.namelist()
    for name in names:
        entry = f"{SAMPLE}/{method}/{name}"
        require(
            members.count(entry) == 1 and z.getinfo(entry).file_size <= 1024**2,
            "Missing or ambiguous demo member",
        )
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(z.read(entry))
    edit = root / "example-edit.tifxyz"
    require(
        digest(b"".join(field.blob(edit / k) for k in field.COMPONENTS))
        == STROKES[method],
        "Changed example edit",
    )
    return edit


def demo(cache, *, fetch=False, output=None):
    """Replay the two existing rim-moving edits and require all six array hashes."""
    _paths(cache, output, ARCHIVE)
    jobs = {}
    with TemporaryDirectory() as tmp, ZipFile(ARCHIVE) as z:
        for method, expected in EXPECTED.items():
            root = Path(tmp).resolve() / method
            edit = _example(z, root, method)
            frames = _compute(root, edit, cache, True, fetch)
            report = frames["fine"][1]
            require(
                report["December_return"]["method"] == method
                and report["changed"] == 49
                and {k: v["xyz_sha256"] for k, v in report["frames"].items()}
                == expected,
                "Demo did not reproduce the expected edit",
            )
            jobs[method] = frames
    _save(output, jobs)
    return {name: frames["fine"][1] for name, frames in jobs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "field", type=Path, nargs="?", help="Original axial or profile field directory"
    )
    parser.add_argument(
        "edit",
        type=Path,
        nargs="?",
        help="Closed surfaces.vcobj or full local TIFXYZ export",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Verify both saved edits, including their rims",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Separate directory for five pinned geometry files",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Allow 343,949 bytes of official geometry downloads, no CT",
    )
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow edge edits subject to exterior face checks",
    )
    parser.add_argument(
        "--output", type=Path, help="New directory. Omit for a dry run."
    )
    a = parser.parse_args()
    try:
        if a.demo:
            if a.field or a.edit or a.include_rim:
                parser.error(
                    "--demo uses both saved fields and includes rim checks automatically"
                )
            report = demo(a.cache, fetch=a.fetch, output=a.output)
        else:
            if not a.field or not a.edit:
                parser.error("provide FIELD EDIT together or use --demo")
            report = apply(
                a.field,
                a.edit,
                a.cache,
                include_rim=a.include_rim,
                fetch=a.fetch,
                output=a.output,
            )
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        sqlite3.Error,
        BadZipFile,
        requests.RequestException,
    ) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
