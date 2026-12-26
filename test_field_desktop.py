# SPDX-License-Identifier: MIT
"""Offline unit tests and an explicit six-case VC3D reproduction command."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import field_desktop as desktop
from field_return import (
    apply,
    load_field,
    read_doc,
    read_grid,
    read_store,
    return_edit,
    volume,
)
from project_check import BASE, members


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class DesktopBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.src = Path(tmp.name)
        members(BASE / "PHerc0139-field.zip", cls.src)

    def test_prepare_new_identity_and_leave_store_behind(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            spec = desktop._prepare(self.src, root)
            self.assertFalse((root / "case/surfaces.vcobj").exists())
            self.assertFalse((root / "case/PHerc0139.vcproj").exists())
            ref, original = read_grid(
                root / "case/local.tifxyz", spec["local_shape_rc"]
            )
            staged, new = read_grid(root / "import.tifxyz", spec["local_shape_rc"])
            self.assertEqual(ref.tobytes(), staged.tobytes())
            self.assertEqual(original["uuid"], new["name"])
            self.assertEqual(new["uuid"], desktop.numeric_id(spec))
            self.assertEqual(new["scale"], original["scale"])
            self.assertEqual(new["scale"], [0.048780741975823265] * 2)

    def test_reject_wrong_image_before_extraction(self):
        with TemporaryDirectory() as t:
            temp = Path(t)
            image = temp / "wrong"
            image.write_bytes(b"wrong")
            with (
                patch.object(desktop, "IMAGE_BYTES", 5),
                patch.object(desktop.subprocess, "run") as launch,
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    desktop._image(image, temp)
                launch.assert_not_called()

    def test_no_overwrite(self):
        with TemporaryDirectory() as t:
            dest = Path(t) / "occupied"
            dest.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                desktop._copy_file(self.src / "field.json", dest)
            self.assertEqual(dest.read_bytes(), b"keep")

    def test_bad_ct_rejected_before_app_runs(self):
        with TemporaryDirectory() as t:
            folder = Path(t)
            source = folder / "reference"
            shutil.copytree(self.src, source)
            (source / "ct.zarr/0.0.0").write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "chunk length"):
                desktop._prepare(source, folder)

    def test_export_requires_exact_geometry_scale(self):
        spec, parent, _, ref = load_field(self.src)
        points, meta = read_grid(
            self.src / "example-edit.tifxyz", spec["local_shape_rc"]
        )
        for scale in (
            np.float32(spec["scale"]).tolist(),
            [float(np.nextafter(x, np.inf)) for x in spec["scale"]],
        ):
            with (
                self.subTest(scale=scale),
                self.assertRaisesRegex(ValueError, "Wrong spacing"),
            ):
                apply(spec, parent, ref, points, {**meta, "scale": scale})

    def test_original_summary_is_still_checked(self):
        spec = read_doc(self.src / "field.json")
        altered = dict(spec, scale=[np.nextafter(x, np.inf) for x in spec["scale"]])
        with self.assertRaisesRegex(ValueError, "summary dimensions"):
            read_store(self.src / "surfaces.vcobj", altered)


def native(*args):
    return json.loads(
        subprocess.run(args, check=True, stdout=subprocess.PIPE, timeout=90).stdout
    )


def replay_case(source, temp, args):
    root = temp / "project"
    spec, original, _, reference = load_field(source)
    vol = volume(source, spec)
    report = desktop.build(source, root, args.appimage)
    # Reopen with the independent CPU tools. These write only to fresh copies.
    native_check = native(args.field_store, "check", root)
    require(
        native_check["ct_sha256"] == sha256(vol.tobytes()).hexdigest()
        and native_check["surface_uuid"] == report["surface_uuid"]
        and native_check["scale"] == report["live_scale"]
        and native_check["controls"] == reference.shape[0] * reference.shape[1],
        "Independent native field check disagrees",
    )
    require(
        report["summary_scale"] == np.asarray(spec["scale"], dtype="f4").tolist(),
        "Different upstream ingestion precision",
    )
    # Changing the ingestion summary's expected float32 by one step must fail.
    away = float(np.nextafter(np.float32(spec["scale"][0]), np.float32(np.inf)))
    try:
        read_store(root / "surfaces.vcobj", {**spec, "scale": [away, spec["scale"][1]]})
    except ValueError as exc:
        require("summary dimensions" in str(exc), "Unexpected summary rejection")
    else:
        raise ValueError("Accepted changed summary scale")
    # The same float32 summary can represent several different original scales.
    # A nearby but different double must still fail on the live manifest.
    altered = dict(spec, scale=[float(np.nextafter(x, np.inf)) for x in spec["scale"]])
    try:
        read_store(root / "surfaces.vcobj", altered)
    except ValueError as exc:
        require("Geometry scale changed" in str(exc), "Unexpected rejection")
    else:
        raise ValueError("Accepted changed live scale")
    work = temp / "proof"
    proof = native(
        args.harbor_edit,
        root / (spec["sample"] + ".vcproj"),
        work,
        root / "local.tifxyz",
    )
    (surface,) = proof["surfaces"]
    require(
        proof["reference_checked"]
        and proof["stale_write_rejected"]
        and surface["uuid"] == report["surface_uuid"]
        and surface["z_edited"] - surface["z_before"] == 0.5
        and [surface["version_" + stage] for stage in ("before", "edited", "restored")]
        == [1, 2, 3],
        "Native history or half-voxel edit failed",
    )
    for stage, amount in (("edited", 0.5), ("restored", 0.0)):
        (exported,) = (work / stage).glob("*.tifxyz")
        destination = temp / stage
        returned = return_edit(root, exported, destination)
        (grid,) = destination.glob("*.tifxyz")
        actual, _ = read_grid(grid, spec["parent_shape_rc"])
        expected = original.copy()
        row, col = spec["center_rc"]
        expected[row, col, 2] += amount
        require(
            actual.tobytes() == expected.tobytes()
            and returned["changed"] == int(amount != 0),
            "Unexpected change in parent grid",
        )
        report[stage + "_parent_sha256"] = returned["xyz_sha256"]
    report["versions"] = [1, 2, 3]
    report["stale_write_rejected"] = True
    return report


def reproduce():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("appimage", "small", "field-store", "harbor-edit"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--record",
        type=Path,
        help="Write a fresh report instead of comparing the published one",
    )
    args = parser.parse_args()
    rows = []
    for sample in (
        "PHerc0009B",
        "PHerc0139",
        "PHerc0211",
        "PHerc0814",
        "PHerc1447",
        None,
    ):
        with TemporaryDirectory() as t:
            temp = Path(t)
            if sample is None:
                field = args.small
                spec = read_doc(field / "field.json")
                require(
                    spec["sample"] == "PHerc1447"
                    and spec["segment"] == "20250502180708"
                    and spec["center_rc"] == [10, 64]
                    and spec["local_shape_rc"] == [5, 5],
                    "Wrong small test field",
                )
            else:
                field = temp / "source"
                members(BASE / (sample + "-field.zip"), field)
            rows.append(replay_case(field, temp, args))
            print(rows[-1]["segment"], "passed", flush=True)
    result = {
        "format": "vc3d-appimage-replay-1",
        "cases": rows,
        "controls": sum(int(np.prod(row["local_shape_rc"])) for row in rows),
    }
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        require(
            result == read_doc(BASE.parent / "locator/desktop-builder.json"),
            "Published report differs",
        )
    print(result["controls"], "local controls checked")


if __name__ == "__main__":
    if "--appimage" in sys.argv:
        reproduce()
    else:
        unittest.main()
