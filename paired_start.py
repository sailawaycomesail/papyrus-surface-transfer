# SPDX-License-Identifier: MIT
"""Replay the supplied PHerc0343P control edit offline from the extracted paired kit."""

import argparse
import json
import sqlite3
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import field_return as field
import fine_projection as fine
import fine_return
import paired_review
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
SAMPLE = "PHerc0343P"
FIELD = "28f4566ae3a48e25f4998fc4a9836b8f4c5d621991e738895804c02ebc5fded1"
PROJECT = "49fb5204f8383ad5e7c6f565733fd0488b37ab53ecb933707cce0429201ddfb5"
SAVED = "df25ee46cb01587b2624e3c49932f35ecec94975f78e9ac4ab0383821c93b5cd"
EDIT = "2f8415babbe3c47323bb7f9125625c73a36607d21f410726e1162d32f7ba5f5c"
SHARED = {
    "historical": "19b8e119e7caea66803b1d582919ecd4a84c0bf4dd5ac7d0d89ac958c4d92a77",
    "fine": "121d4efc2234472fc478e3ad8fd7d4a830bcd512b7f0013d23ee6b1ed1eb1806",
}
DECEMBER = {
    "axial": "3495320c4d011ee751edd9502d9d43a32051d2bf3e1ff9cba09fddea58561fad",
    "profile": "3682a051c5957a6c9ce3c2ae2e3673eb478e0daee9356cc01cbb9c5e8dac5c0b",
}


def project_names():
    yield from (
        "PHerc0343P.vcproj",
        "surfaces.vcobj",
        "field.json",
        "ct.zarr/.zarray",
        "ct.zarr/.zattrs",
        "ct.zarr/meta.json",
    )
    for name, part in product(("parent", "local"), field.COMPONENTS):
        yield f"{name}.tifxyz/{part}"
    for z, y, x in product(range(6), range(7), range(6)):
        yield f"ct.zarr/{z}.{y}.{x}"


def fingerprint(data):
    """Hash the mapping of every allowlisted relative name to its exact file hash."""
    signatures = {k: digest(v) for k, v in data.items()}
    return digest(
        json.dumps(signatures, sort_keys=True, separators=(",", ":")).encode()
    )


def verify_bytes(original, saved):
    require(
        fingerprint(original) == PROJECT and digest(original["field.json"]) == FIELD,
        "Project changed. Extract a clean copy before starting an edit.",
    )
    require(fingerprint(saved) == SAVED, "Expected the bundled saved.tifxyz export")


def project_bytes(project, edit):
    def get(path):
        p = fine.check_path(path)
        require(
            p.is_file() and p.stat().st_size <= 1024**2,
            "Missing or invalid project member " + p.name,
        )
        return field.blob(p)

    project, edit = map(fine.check_path, (project, edit))
    require(
        project.is_dir() and edit.is_dir(),
        "Extract the paired kit and keep its PHerc0343P folder intact",
    )
    store = project / "surfaces.vcobj"
    before = field.closed_store(store)
    original = {name: get(project / name) for name in project_names()}
    saved = {name: get(edit / name) for name in field.COMPONENTS}
    verify_bytes(original, saved)
    require(field.closed_store(store) == before, "Store changed during verification")
    return original, saved


def run(output):
    root = HERE / SAMPLE
    edit = root / "saved.tifxyz"
    output = fine.new_path(output)
    fine_return._paths(paired_review.geo.ROOT, output, root, edit)
    project_bytes(root, edit)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "review"
        report = paired_review.review(root, edit, FIELD, stage, include_rim=True)
        require(
            report["field_sha256"] == FIELD
            and report["edit_sha256"] == EDIT
            and report["changed"] == 25
            and report["gap"]["above_both"] == 2
            and len(report["fine_min_max"]) == 2
            and all(
                len(bounds) == 25 and all(lo < hi for lo, hi in bounds)
                for bounds in report["fine_min_max"]
            )
            and report["placements"]
            == {name: {**SHARED, "december": sha} for name, sha in DECEMBER.items()},
            "Saved edit, local checks or returned XYZ grids differ from the reference",
        )
        fine.publish(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New review directory outside PHerc0343P",
    )
    args = parser.parse_args()
    try:
        report = run(args.output)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
