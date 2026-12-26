# SPDX-License-Identifier: MIT
"""Replay 16 saved PHerc0343P edits. Optionally reconstruct native inputs offline."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import compact_field as compact
import compact_return as back
import field_return as field
import fieldmap_build as primary
import fieldmap_geometry as geo
import fieldmap_return as canonical
import fine_native as native
import fine_projection as fine
import fine_return
import numpy as np
import paired_review
from field_return import require
from local_source import checked, digest

ROOT = compact.ROOT
PLAN = "57f6f422ee87f863ac4905846d686cfd0048e9aaac19702d3d6177697a22168d"
PINS = "48b6b4b98666d92d921f1c8f94b1068e2474f411002334423b275ece033b2df5"
PACK = "9529833635739e011939cf974e1115ac6d86445fab95740f618388c6b7c102da"
REPORT = "fd4dc6ed9a5bff32d34e4f66339714ed0ba961a0e9866cbc5d7ec0613c1171ae"
MODES = ("canonical", "compact")


def records():
    plan = json.loads(checked(ROOT / "trial/plan.json", PLAN))
    pins = json.loads(checked(ROOT / "trial/objects.json", PINS))["sha256"]
    require(len(pins) == 169 and len(plan["rows"]) == 8, "Incomplete native trial")
    return plan["rows"], pins


def image_delta(a, b):
    """The counts refer to the same image indices across both representations."""
    delta = np.abs(a.astype(int) - b.astype(int))
    return {
        "pixels": a.size,
        "different": int((delta > 0).sum()),
        "maximum": int(delta.max()),
    }


def grid_delta(a, b):
    d = np.linalg.norm(a.astype(float) - b.astype(float), axis=-1)
    return {"different": int((d > 0).sum()), "maximum": float(d.max())}


def crop_check(cache, image, meta, mode, project, export, pins, arrays, frames):
    """Rebuild both crops from the trial's source hashes and exercise both return programs."""
    s = meta["segment"]
    rc = meta["center_rc"]
    use = compact if mode == "compact" else primary
    rep = use.build(s, rc, cache=cache, output=project)
    require(
        all(pins.get(k) == v for k, v in rep["sha256"].items())
        and rep["field_sha256"] == meta["field_sha256"],
        "Source or manifest changed",
    )
    spec, _, _, base = field.load_field(project)
    saved = fine_return.local_edit(spec, export)[0]
    ct = field.volume(project, spec)
    z, y, x = np.rint(base[2, 2, ::-1]).astype(int)
    require(
        np.array_equal(ct[z, y - 24 : y + 25, x - 24 : x + 25], arrays["xy"]),
        "Wrong XY cut",
    )
    for i, grid in enumerate((base, saved)):
        require(
            np.array_equal(
                paired_review.surface_image(ct, grid), arrays["portable"][i]
            ),
            "Portable image differs",
        )
    pin = rep["field_sha256"]
    if mode == "compact":
        result = back.compute(project, export, pin, include_rim=True)
    else:
        result = {
            m: canonical.compute(project, export, geo.ROOT, pin, m, include_rim=True)
            for m in geo.METHODS
        }
    for m in geo.METHODS:
        for key, data in result[m].items():
            role = m if key == "december" else key
            require(
                np.array_equal(data[0], frames[role]), "Return CLI and geometry differ"
            )
    if image is not None:
        with TemporaryDirectory() as td:
            work = Path(td) / "work"
            work.mkdir()
            cmd = native.app_command(fine.check_path(image), work)
            for src, dst in (
                (project / "ct.zarr", "ct.zarr"),
                (project / "local.tifxyz", "local.tifxyz"),
                (export, "example-edit.tifxyz"),
            ):
                shutil.copytree(src, work / dst)
            for i, k in enumerate(["base", "stroke"]):
                rendered = native.render(cmd, work, spec, k)
                require(
                    np.array_equal(rendered, arrays["stock"][i]), "Stock render differs"
                )


def decode(z, folder, row, mode, *, pins, cache=None, image=None):
    s = row["segment"]
    rc = row["center_rc"]
    prefix = s + "/" + mode + "/"
    meta = json.loads(z.read(prefix + "measurement.json"))
    manifest = z.read(prefix + "field.json")
    spec = json.loads(manifest)
    require(
        digest(manifest) == meta["field_sha256"]
        and spec["segment"] == meta["segment"] == s
        and spec["center_rc"] == meta["center_rc"] == rc
        and spec["ct_sha256"] == meta["source_crop_sha256"]
        and spec["grid_origin_rc"] == [rc[0] - 2, rc[1] - 2]
        and spec["local_shape_rc"] == [5, 5]
        and spec["scale"] == geo.FINE
        and meta["reopened"]
        and meta["edited_store_matched_export"]
        and meta["driver_pairs"] == 48
        and meta["appimage_sha256"] == primary.field_desktop.IMAGE_SHA256,
        "Unrecognized edit record",
    )
    g = geo.geometry(geo.ROOT, s)
    expected = compact.plan(s, rc)
    origin = expected["box_zyx" if mode == "compact" else "canonical_box_zyx"][0][::-1]
    parent = g.original["fine"]
    require(
        origin == spec["origin_xyz"] == row[mode + "_zyx"][::-1]
        and spec["shape_zyx"] == expected["shape_zyx"] == row["shape_zyx"]
        and spec["surface"] == canonical.identifier(s, rc, parent)
        and spec["volume"] == canonical.volume(spec["ct_sha256"], origin),
        "Incorrect frame or envelope",
    )
    world = parent[geo.square(g.shape, rc, 2)].astype(float)
    base = (world - origin).astype("<f4")
    require(
        np.array_equal(base.astype(float) + origin, world)
        and digest(base.tobytes()) == meta["initial_xyz_sha256"],
        "Wrong initial geometry",
    )
    export = folder / "saved.tifxyz"
    export.mkdir()
    for key in field.COMPONENTS:
        (export / key).write_bytes(z.read(prefix + "saved.tifxyz/" + key))
    local, md, _ = fine_return.local_edit(spec, export)
    require(digest(local.tobytes()) == meta["export_xyz_sha256"], "Changed saved XYZ")
    edited, stats = field.apply(spec, parent, base, local, md, include_rim=True)
    require(stats["changed"] == 25, "Unexpected changed count")
    frames = {"fine": edited}
    worst = 0
    for m in geo.METHODS:
        grids, checks = geo.project(g, rc, edited, m)
        frames[m] = grids["december"]
        require(
            np.array_equal(
                frames.setdefault("historical", grids["historical"]),
                grids["historical"],
            ),
            "Historical grids disagree",
        )
        worst = max(
            worst,
            checks["max_december_cycle_fine_voxels"],
            checks["max_historical_cycle_fine_voxels"],
        )
    require(
        {k: digest(v.tobytes()) for k, v in frames.items()} == meta["return_sha256"],
        "Changed full grid",
    )
    shapes = {
        "stock": (2, *native.SHAPE),
        "portable": (2, 312, 312),
        "center": (49, 49),
    }
    arrays = {
        k: np.frombuffer(z.read(prefix + k + ".u8"), np.uint8).reshape(shape)
        for k, shape in shapes.items()
    }
    arrays["xy"] = arrays.pop("center")
    if cache is not None:
        crop_check(
            cache, image, meta, mode, folder / "project", export, pins, arrays, frames
        )
    return {
        "world": world,
        "saved": local.astype(float) + origin,
        "frames": frames,
        "cycle": worst,
        **arrays,
    }


def summarize(row, a, b):
    require(
        np.array_equal(a["world"], b["world"]) and np.array_equal(a["xy"], b["xy"]),
        "Different starting coordinates or native XY",
    )
    results = {
        "segment": row["segment"],
        "center_rc": row["center_rc"],
        "shift_zyx": row["shift_zyx"],
        "saved_coordinates": grid_delta(a["saved"], b["saved"]),
        "returns": {k: grid_delta(a["frames"][k], b["frames"][k]) for k in a["frames"]},
        "max_cycle_fine_voxels": round(max(a["cycle"], b["cycle"]), 8),
    }
    for t, label in enumerate(["before", "after"]):
        results[label] = {
            "five_slices": image_delta(a["stock"][t], b["stock"][t]),
            "surface": image_delta(a["stock"][t, 2], b["stock"][t, 2]),
            "portable": image_delta(a["portable"][t], b["portable"][t]),
        }
    results["stroke"] = {
        k: image_delta(v["stock"][0, 2], v["stock"][1, 2])
        for k, v in zip(MODES, (a, b), strict=True)
    }
    # Subtract in a signed type before classifying or comparing pixel changes.
    first, second = (
        np.subtract(v["stock"][1], v["stock"][0], dtype=np.int16) for v in (a, b)
    )
    results["signed_stroke"] = image_delta(first, second)
    change = (first != 0) != (second != 0)
    results["changed_classification"] = {
        "five_slices": int(change.sum()),
        "surface": int(change[2].sum()),
    }
    results["coordinate_differences_xyz"] = np.count_nonzero(
        a["saved"] != b["saved"], axis=(0, 1)
    ).tolist()
    return results


def replay(*, cache=None, image=None, collect=False):
    require(
        image is None or cache is not None, "Supply --cache for native re-rendering"
    )
    rows, pins = records()
    archive = ROOT / "strokes.zip"
    require(digest(field.blob(archive)) == PACK, "Changed stroke archive")
    summary = []
    images = []
    with ZipFile(archive) as z:
        for row in rows:
            with TemporaryDirectory() as td:
                pair = []
                for mode in MODES:
                    d = Path(td) / mode
                    d.mkdir()
                    pair.append(
                        decode(z, d, row, mode, pins=pins, cache=cache, image=image)
                    )
                a, b = pair
                summary.append(summarize(row, a, b))
                if collect:
                    images.append(
                        (b["xy"], b["stock"][0, 2], b["stock"][1, 2], a["stock"][1, 2])
                    )
    result = {"credit": compact.CREDIT, "rows": summary}
    return result, images


def verify(*, cache=None, image=None):
    expected = json.loads(checked(ROOT / "strokes.json", REPORT))
    report, _ = replay(cache=cache, image=image)
    require(report == expected, "Stroke measurements changed")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--verify", action="store_true", required=True)
    cli.add_argument(
        "--cache", type=Path, help="Check every native input and portable image offline"
    )
    cli.add_argument(
        "--appimage",
        type=Path,
        help="Also repeat the pinned Linux renders with --cache",
    )
    a = cli.parse_args()
    try:
        result = verify(cache=a.cache, image=a.appimage)
    except (
        ValueError,
        IndexError,
        KeyError,
        OSError,
        TypeError,
        BadZipFile,
        sqlite3.Error,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
