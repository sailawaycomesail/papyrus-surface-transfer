# SPDX-License-Identifier: MIT
"""Re-render saved PHerc0343P edits with the verified stock Villa AppImage, offline."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import field_desktop
import field_project
import field_return as field
import fieldmap_build as builder
import fine_native as native
import fine_projection as fine
import fine_reader as raw
import numpy as np
from field_return import require
from local_source import checked, digest

ROOT = builder.ROOT
FIRST = "20250511003658"
MANIFEST = "b4cfc80fc03590d3df0dcf530879dfedfda92840837316663994ed82595cd4cf"


def _inputs():
    book = json.loads(checked(ROOT / "examples.json", MANIFEST))
    require(
        book["raster_zyx"] == list(native.SHAPE)
        and book["volume"] == raw.VOLUME
        and sorted(book["trials"]) == list(builder.SEGMENTS),
        "Unexpected example set",
    )
    payload = checked(ROOT / "examples.zip", book["zip_sha256"])
    return book, payload


def _member(archive, book, segment, name):
    # Only fixed names inside the pinned archive are ever read. Do not extract
    # arbitrary paths or forward its contents wholesale to the native tool.
    key = f"{segment}/{name}"
    require(
        key in book["files"] and archive.getinfo(key).file_size <= 2_000_000,
        "Unexpected archive member",
    )
    data = archive.read(key)
    require(digest(data) == book["files"][key], "Changed member: " + key)
    return data


def _grid(work, folder, source, read):
    target = work / folder
    target.mkdir()
    for part in field.COMPONENTS:
        with (target / part).open("xb") as stream:
            stream.write(read(source + "/" + part))
    return target


def _reference(work, read, trial):
    data = read("field.json")
    require(digest(data) == trial["field_sha256"], "Wrong example field")
    with (work / "field.json").open("xb") as stream:
        stream.write(data)
    for name in ("parent.tifxyz", "local.tifxyz"):
        _grid(work, name, name, read)
    spec, parent, _, ref = field.load_field(work)
    require(
        spec["ct_sha256"] == trial["ct_sha256"]
        and spec["center_rc"] == trial["center"]
        and spec["target"] == raw.VOLUME
        and spec["voxel_um"] == 2.215
        and spec["local_shape_rc"] == [5, 5],
        "Unexpected field coordinates",
    )
    return spec, parent, ref


def _example_ct(path, spec, expected):
    """Use only the field pin and logical CT. Never stage a supplied store or project."""
    path = fine.check_path(path)
    if not (path / "field.json").exists():
        path = fine.check_path(path / fine.SAMPLE)
    require(
        digest(field.blob(path / "field.json")) == expected,
        "Use the original first field",
    )
    fine.check_path(path / "ct.zarr")
    return field.volume(path, spec)


def _volume(spec, trial, cache, example):
    if example is not None:
        return _example_ct(example, spec, trial["field_sha256"])
    lo = spec["origin_xyz"][::-1]
    hi = np.add(lo, spec["shape_zyx"]).tolist()
    reader = raw.Reader(
        fine.check_path(cache), pins=builder.published(), budget=0, workers=1
    )
    ct = reader.read(lo, hi)
    require(
        digest(ct.tobytes()) == trial["ct_sha256"], "CT differs from the original field"
    )
    return ct


def _check_stack(values, expected):
    require(
        values.shape == native.SHAPE
        and values.dtype == np.uint8
        and values.tobytes() == expected,
        "Stock pixels or raster differ from archive",
    )
    return digest(expected)


def _metrics(before, after, record):
    delta = after.astype("<i2") - before
    summary = {
        "changed": int(np.count_nonzero(delta)),
        "changed_by_page": np.count_nonzero(delta, axis=(1, 2)).tolist(),
        "increase": int((delta > 0).sum()),
        "decrease": int((delta < 0).sum()),
        "range": [int(delta.min()), int(delta.max())],
        "levels": {
            str(k): int(n)
            for k, n in zip(*np.unique(delta, return_counts=True), strict=True)
        },
    }
    require(
        summary == record["stock_change"]
        and digest(delta.tobytes())
        == record["native_pixels_sha256"]["stroke-minus-base"],
        "Signed change or page counts differ",
    )
    return summary


def _edits(work, read, trial, spec, parent, ref, render):
    before = render("base")
    base_hash = _check_stack(before, read("base.u8"))
    saved = {}
    for count, record in trial["cases"].items():
        require(count in ("1", "32", "48"), "Unexpected edit name")
        tag = f"push-{count}"
        edit = _grid(work, "example-edit.tifxyz", tag + ".tifxyz", read)
        xyz, meta = field.read_grid(edit, [5, 5])
        _, changes = field.apply(spec, parent, ref, xyz, meta, include_rim=True)
        grid = record["controls_sha256"]
        require(
            changes["changed"] == 25
            and digest(ref.tobytes()) == grid["base"]
            and digest(xyz.tobytes()) == grid["stroke"] == grid["store"],
            "Wrong saved controls",
        )
        after = render("stroke")
        stroke_hash = _check_stack(after, read(tag + ".u8"))
        pins = record["native_pixels_sha256"]
        require(
            base_hash == pins["base"]
            and stroke_hash == pins["stroke"] == pins["store"],
            "Native export or recorded store digest differs",
        )
        stats = _metrics(before, after, record)
        saved[count] = {
            "sha256": stroke_hash,
            "difference_sha256": pins["stroke-minus-base"],
            "increase": stats["increase"],
            "decrease": stats["decrease"],
            "changed": stats["changed"],
            "changed_by_page": stats["changed_by_page"],
            "range": stats["range"],
        }
        shutil.rmtree(edit)
        # Every native invocation must create its own output from scratch.
        shutil.rmtree(work / "stroke")
    return {
        "field_sha256": trial["field_sha256"],
        "ct_sha256": trial["ct_sha256"],
        "original_gui_driver_completed": trial["driver_completed"],
        "base_sha256": base_hash,
        "edits": saved,
    }


def run(appimage, *, cache=None, example=None, segment=None):
    """Verify one original field or the entire eight-field panel without redoing brush gestures."""
    require((cache is None) != (example is None), "Choose exactly one CT source")
    if example is not None:
        require(segment in (None, FIRST), "The supplied example covers only " + FIRST)
        segment = FIRST
    require(segment is None or segment in builder.SEGMENTS, "Unknown segment")
    labels = builder.SEGMENTS if segment is None else (segment,)
    book, payload = _inputs()
    reports = {}
    with TemporaryDirectory() as tmp, ZipFile(BytesIO(payload)) as archive:
        require(
            archive.namelist() == sorted(book["files"]), "Unexpected archive inventory"
        )
        work = Path(tmp) / "work"
        command = None
        for label in labels:
            work.mkdir()
            trial = book["trials"][label]

            read = partial(_member, archive, book, label)

            spec, parent, ref = _reference(work, read, trial)
            require(spec["segment"] == label, "Wrong segment")
            ct = _volume(spec, trial, cache, example)
            # Repack verified voxels with canonical metadata. Only the disposable
            # crop and hash-checked geometry are exposed to the sandbox.
            field_project.write_volume(
                ct, work / "ct.zarr", spec["volume"], spec["voxel_um"]
            )
            require(
                np.array_equal(ct, field.volume(work, spec)), "Volume readback differs"
            )
            if command is None:
                command = native.app_command(fine.check_path(appimage), work)

            render = partial(native.render, command, work, spec)

            reports[label] = _edits(work, read, trial, spec, parent, ref, render)
            shutil.rmtree(work)
    edits = sum(len(row["edits"]) for row in reports.values())
    stacks = len(reports) + edits
    return {
        "appimage_sha256": field_desktop.IMAGE_SHA256,
        "manifest_sha256": MANIFEST,
        "shape": list(native.SHAPE),
        "depth_um": book["depth_um"],
        "base_stacks": len(reports),
        "edited_stacks": edits,
        "matched_bytes": int(stacks * np.prod(native.SHAPE)),
        "fields": reports,
        "credit": book["credit"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--appimage",
        type=Path,
        required=True,
        help="Verified Linux x86-64 Villa AppImage",
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--cache", type=Path, help="Populated fine_reader cache, offline"
    )
    source.add_argument(
        "--example",
        type=Path,
        help="Extracted first project with field.json and ct.zarr",
    )
    cli.add_argument("--segment", choices=builder.SEGMENTS, help="Check just this mesh")
    args = cli.parse_args()
    try:
        report = run(
            args.appimage, cache=args.cache, example=args.example, segment=args.segment
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        BadZipFile,
        subprocess.SubprocessError,
    ) as err:
        cli.error(str(err))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
