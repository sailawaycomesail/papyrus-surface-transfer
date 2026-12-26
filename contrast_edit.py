# SPDX-License-Identifier: MIT
"""Replay or inspect a local VC3D edit on one of two PHerc0343P fields offline."""

import argparse
import base64
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import map_coordinates

import paired_review as review
from field_return import blob, closed_store, require, store_doc
from fine_projection import check_path, new_path, publish
from fine_return import _paths
from local_source import checked, digest

HERE = Path(__file__).resolve().parent
DATA = HERE / "results/contrast/route.json"
PIN = "e52c4a900e98434bcccc28ba3574568827b8646c0813f47c0a2252907ace1795"
ROWS = ("128", "131")


def info():
    return json.loads(checked(DATA, PIN))


def original(folder, site):
    """Only trust a clean starter. A working copy may have changed independently."""
    root = check_path(folder)
    token = closed_store(root / "surfaces.vcobj")
    for name, sha in site["files"].items():
        p = check_path(root / name)
        require(
            p.is_file() and p.stat().st_size <= 1024**2 and digest(blob(p)) == sha,
            f"Changed project member {name}. Use a fresh extraction.",
        )
    require(closed_store(root / "surfaces.vcobj") == token, "Original store changed")


def prepare(folder, row, edit=None, *, include_rim=False):
    """Return a complete case, audit record and the two original coarse cuts."""
    require(row in ROWS, "Choose 128 or 131")
    route = info()
    site = route["sites"][row]
    root = check_path(Path(folder) / ("row-" + row))
    original(root, site)
    replay = edit is None
    src = root / "saved.tifxyz" if replay else check_path(edit)
    prep = review.prepare(root, src, site["field"], include_rim=replay or include_rim)
    spec, before, after, global_xyz, data, records = prep
    require(
        spec["segment"] == route["segment"] and spec["center_rc"] == [int(row), 78],
        "Wrong site",
    )
    ct = review.field.volume(root, spec)
    arrays = {
        k: np.frombuffer(base64.b64decode(v, validate=True), dtype=np.uint8).reshape(
            3, 55, 55
        )
        for k, v in site["sections"].items()
    }
    arrays["fine"] = review.fine_section(ct, spec, global_xyz["fine"])
    grids = (before, after)
    images = [review.surface_image(ct, g) for g in grids]
    case = review.finish(prep, arrays, images, [review.cubes(ct, g) for g in grids])
    review.verify_sections(site["coarse"], case["planes"])
    values = [
        float(
            map_coordinates(
                ct, g[2, 2, ::-1, None].astype(float), order=1, output=float
            )[0]
        )
        for g in grids
    ]
    result = {
        "field": site["field"],
        "edit": digest(after.tobytes()),
        "center_rc": spec["center_rc"],
        "center_samples": [round(v, 8) for v in values],
        "center_displacement_um": float(
            np.linalg.norm(after[2, 2].astype(float) - before[2, 2]) * 2.215
        ),
        "flat_neighborhoods": [
            sum(lo == hi for lo, hi in bounds) for bounds in case["support"]
        ],
        "raster_sha256": [digest(image.tobytes()) for image in images],
        "portable_changed": int(np.count_nonzero(images[0] != images[1])),
        "placement_xyz": {
            k: {role: v["xyz_sha256"] for role, v in rec["frames"].items()}
            for k, rec in records.items()
        },
        "zip_sha256": data["sha"],
        "max_cycle_fine_voxels": data["cycle"],
        "moved": data["moved"],
        "rim": data["rim"],
        "gap": data["gap"],
        "credit": review.CREDIT,
    }
    if replay:
        for k in ("edit", "placement_xyz", "portable_changed", "raster_sha256"):
            require(result[k] == site[k], "Replay differs at " + k)
        require(
            np.allclose(values, site["center_samples"], atol=1e-7, rtol=0),
            "Center samples differ",
        )
    return case, result, site["coarse"]


def run(folder, row, output, edit=None, *, include_rim=False):
    require(row in ROWS, "Choose 128 or 131")
    dest = new_path(output)
    src = Path(folder) / ("row-" + row)
    for p in (src, Path(folder) / ("row-" + ("131" if row == "128" else "128"))):
        _paths(
            review.geo.ROOT,
            dest,
            p,
            src / "saved.tifxyz" if edit is None else Path(edit),
        )
    case, checks, source = prepare(folder, row, edit, include_rim=include_rim)
    body = review.page([case])
    checks["page_sha256"] = digest(body)
    with TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "review"
        stage.mkdir()
        (stage / "review.html").write_bytes(body)
        for k in review.PLACEMENTS:
            content = base64.b64decode(case["zip"][k], validate=True)
            require(digest(content) == checks["zip_sha256"][k], "Invalid returned ZIP")
            (stage / (k + ".zip")).write_bytes(content)
        store_doc(stage / "source.json", source)
        store_doc(stage / "checks.json", checks)
        publish(stage, dest)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "row", choices=ROWS, help="Original row, column 78 on segment 20250511003658"
    )
    parser.add_argument(
        "edit",
        nargs="?",
        type=Path,
        help="Closed working store or untrimmed TIFXYZ. Omit to replay the supplied edit.",
    )
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow movement of outer controls after review",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New folder outside the inputs"
    )
    a = parser.parse_args()
    try:
        report = run(HERE, a.row, a.output, a.edit, include_rim=a.include_rim)
        for k in (
            "center_samples",
            "flat_neighborhoods",
            "portable_changed",
            "max_cycle_fine_voxels",
        ):
            print(k, report[k])
        print("Open", a.output / "review.html")
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        BadZipFile,
        KeyError,
        TypeError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
