# SPDX-License-Identifier: MIT
"""Repack or verify two editable fields, saved VC3D edits and an offline review."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import contrast_edit as edit
import fieldmap_kit
import fine_projection as fine
import fine_reader
import paired_ct
import paired_kit
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/contrast"
ARCHIVE = ROOT / "PHerc0343P-contrast.zip"
LIMIT = 48 * 1024**2


def shared():
    """Exclude unrelated example sets. Resolve dependencies from the source tree."""
    files = {}
    for name, path in paired_kit.dependencies():
        if name not in {
            "results/paired/samples.zip",
            "results/paired/samples.json",
            "paired_start.py",
            "paired_samples.py",
            "README.md",
            "PAIRED_CT.md",
        }:
            files[name] = fieldmap_kit.regular(path, 20_000_000)
    for name in (
        "contrast_edit.py",
        "results/contrast/route.json",
        "CONTRAST_QUICK.md",
    ):
        files["README.md" if name.endswith(".md") else name] = fieldmap_kit.regular(
            HERE / name, 500_000
        )
    return files


def projects():
    return {
        "row-" + row + "/" + name: h
        for row, site in edit.info()["sites"].items()
        for name, h in site["files"].items()
    }


def audit(folder, *, coarse=None, fine_cache=None):
    """Replay both edits and optionally re-read every voxel from original objects."""
    info = edit.info()
    cases = []
    reports = []
    for row in edit.ROWS:
        case, checks, receipt = edit.prepare(folder, row)
        site = info["sites"][row]
        if coarse is not None:
            arrays, source = paired_ct.read(info["segment"], case["center"], coarse)
            require(
                source == receipt
                and {k: edit.review.encoded(v.tobytes()) for k, v in arrays.items()}
                == site["sections"],
                "Coarse inputs differ",
            )
        if fine_cache is not None:
            rec = site["fine"]
            ((lo, hi),) = rec["plan"]["boxes"]
            require(
                fine_reader.prepare([(lo, hi)]) == rec["plan"],
                "Fine object list changed",
            )
            ct = fine_reader.Reader(fine_cache, pins=rec["sha256"]).read(lo, hi)
            spec = edit.review.field.read_doc(
                Path(folder) / ("row-" + row) / "field.json"
            )
            require(
                digest(ct.tobytes()) == spec["ct_sha256"]
                and spec["origin_xyz"] == lo[::-1],
                "Source crop differs",
            )
        cases.append(case)
        reports.append(checks)
    a, b = [np.array(c["base"]["fine"]) for c in cases]
    require(
        np.array_equal(a[3:], b[:2])
        and abs(np.linalg.norm(b[2, 2] - a[2, 2]) * 2.215 - info["center_distance_um"])
        < 1e-8,
        "Shared control geometry changed",
    )
    require(
        [c["flat_neighborhoods"] for c in reports] == [[9, 9], [0, 0]]
        and [c["gap"]["above_both"] for c in reports] == [7, 2],
        "Unexpected neighborhood or placement checks",
    )
    return cases, reports


def contents(folder):
    cases, _ = audit(folder)
    data = shared()
    for name, h in projects().items():
        raw = fieldmap_kit.regular(Path(folder) / name, 1024**2)
        require(digest(raw) == h and name not in data, "Changed field source")
        data[name] = raw
    data["compare.html"] = edit.review.page(cases)
    data["SHA256SUMS"] = "".join(
        f"{digest(b)}  {k}\n" for k, b in sorted(data.items())
    ).encode()
    return data


def verify(archive=ARCHIVE, *, coarse=None, fine_cache=None, stock=None):
    """Check names, sizes and hashes before reading any project metadata. No ZIP extraction API."""
    path = fine.check_path(archive)
    require(
        path.is_file() and path.stat().st_size <= LIMIT, "Missing or oversized starter"
    )
    src = shared()
    pinned = projects()
    with TemporaryDirectory() as d, ZipFile(path) as z:
        folder = Path(d)
        names = sorted(set(src) | set(pinned) | {"compare.html", "SHA256SUMS"})
        require(
            not z.comment and z.namelist() == names,
            "Unexpected starter inventory or order",
        )
        hashes = {}
        for entry in z.infolist():
            k = entry.filename
            limit = (
                len(src[k])
                if k in src
                else 4_000_000
                if k == "compare.html"
                else 1024**2
            )
            require(
                entry.file_size <= limit
                and entry.compress_type == ZIP_DEFLATED
                and entry.date_time == paired_kit.STAMP
                and entry.create_system == 3
                and entry.external_attr == 0o100644 << 16
                and not any((entry.extra, entry.comment, entry.flag_bits))
                and entry.orig_filename == k,
                "Invalid ZIP metadata",
            )
            body = z.read(entry)
            hashes[k] = digest(body)
            if k in src:
                require(body == src[k], "Source differs " + k)
            if k in pinned:
                require(hashes[k] == pinned[k], "Project differs " + k)
                target = folder / k
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(body)
        expected = "".join(
            f"{hashes[k]}  {k}\n" for k in names if k != "SHA256SUMS"
        ).encode()
        require(z.read("SHA256SUMS") == expected, "Incorrect checksums")
        cases, reports = audit(folder, coarse=coarse, fine_cache=fine_cache)
        require(z.read("compare.html") == edit.review.page(cases), "Review differs")
        if stock is not None:
            native(folder, stock)
    return {
        "files": len(names),
        "bytes": path.stat().st_size,
        "sha256": digest(path.read_bytes()),
        "centers": [r["center_samples"] for r in reports],
        "moved": [r["moved"] for r in reports],
        "max_cycle_fine_voxels": max(r["max_cycle_fine_voxels"] for r in reports),
    }


def native(folder, appimage):
    """Use the pinned build of vc_render_tifxyz in isolation on temporary copies."""
    import shutil
    import fine_native

    for row in edit.ROWS:
        project = Path(folder) / ("row-" + row)
        spec = edit.review.field.read_doc(project / "field.json")
        site = edit.info()["sites"][row]
        with TemporaryDirectory() as d:
            work = Path(d) / "work"
            work.mkdir()
            command = fine_native.app_command(fine.check_path(appimage), work)
            for src, dst in (
                ("ct.zarr", "ct.zarr"),
                ("local.tifxyz", "local.tifxyz"),
                ("saved.tifxyz", "example-edit.tifxyz"),
            ):
                shutil.copytree(project / src, work / dst)
            native_images = [
                fine_native.render(command, work, spec, k) for k in ("base", "stroke")
            ]
            for key, image in zip(("base", "stroke"), native_images, strict=True):
                require(
                    digest(image.tobytes()) == site["stock"][key]["sha256"],
                    "Stock raster changed for row " + row,
                )
            require(
                int(np.count_nonzero(native_images[0][2] != native_images[1][2]))
                == site["stock"]["stock_zero_changed"],
                "Native zero-offset change differs",
            )


def build(source, output):
    folder = fine.check_path(source)
    dest = fine.new_path(output)
    require(
        not dest.resolve().is_relative_to(folder.resolve()) and dest.suffix == ".zip",
        "Use a new ZIP outside the extracted folder",
    )
    with TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "bundle.zip"
        paired_kit._pack(stage, contents(folder))
        result = verify(stage)
        dest.hardlink_to(stage)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument(
        "--repack", type=Path, help="Directory with both original row folders"
    )
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--fine-cache",
        type=Path,
        help="Verify both crops from pre-fetched level zero objects",
    )
    cli.add_argument(
        "--coarse-cache",
        type=Path,
        help="Verify historical and December cuts from cached objects",
    )
    cli.add_argument(
        "--appimage", type=Path, help="Explicitly run the pinned Linux renderer"
    )
    a = cli.parse_args()
    try:
        if a.verify:
            require(a.output is None, "Use --output with --repack")
            record = verify(
                a.archive or ARCHIVE,
                coarse=a.coarse_cache,
                fine_cache=a.fine_cache,
                stock=a.appimage,
            )
        else:
            require(
                a.output is not None
                and not any((a.archive, a.coarse_cache, a.fine_cache, a.appimage)),
                "Repacking needs only --repack DIR --output FILE.zip",
            )
            record = build(a.repack, a.output)
        print(json.dumps(record, indent=2))
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        BadZipFile,
        KeyError,
        TypeError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
