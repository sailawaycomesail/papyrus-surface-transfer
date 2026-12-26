# SPDX-License-Identifier: MIT
"""Regression checks for the archived PHerc1447 field and marker input preparation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import field_return
import prepare_markers as setup

ARCHIVE = Path(__file__).resolve().parent / "results/locator/PHerc1447-small.zip"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in root.rglob("*")
        if p.is_file()
    }


class TestMarkerPreparation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.out = self.base / "example"

    def test_pristine_and_deliberate_gap(self):
        receipt = setup.prepare(ARCHIVE, self.out)
        self.assertEqual(receipt["origin_xyz"], [4602, 2770, 22225])
        self.assertEqual(receipt["surface"], "381b1dae-4fc3-5cf4-9768-13dae2b56eb4")
        self.assertEqual(
            receipt["points_sha256"],
            "362bce055f38c091accb03b0547671d6e569dd108176de37d98299b81e5eb546",
        )
        project = self.out / "project"
        config = json.loads((project / setup.PROJECT).read_bytes())
        self.assertTrue(config["stores"][0]["read_only"])
        self.assertEqual(config["view"]["current_volume"], receipt["volume"])
        original = snapshot(project / "ct.zarr")
        self.assertEqual(len(original), 21)
        self.assertIn("1.0.2", original)
        del original["1.0.2"]
        self.assertEqual(snapshot(self.out / "partial.zarr"), original)
        bound = self.out / "inputs/local.tifxyz"
        meta = json.loads((bound / "meta.json").read_bytes())
        self.assertEqual(meta["uuid"], receipt["surface"])
        self.assertEqual(
            meta["coordinates"], {"volume_uuid": receipt["volume"], "scale_factor": 1}
        )
        self.assertEqual(meta["scale"], [0.05, 0.05])
        for k in "xyz":
            name = k + ".tif"
            self.assertEqual(
                digest(bound / name), digest(project / "local.tifxyz" / name)
            )
        # A second preparation is repeatable and wholly separate from the first.
        repeat = self.base / "repeat"
        self.assertEqual(setup.prepare(ARCHIVE, repeat), receipt)
        self.assertEqual(snapshot(self.out), snapshot(repeat))
        self.assertEqual(digest(ARCHIVE), setup.PIN)

    def test_refuse_changes(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            setup.prepare(ARCHIVE, self.out)
        self.assertEqual(list(self.out.iterdir()), [])
        copy = self.base / "tampered.zip"
        raw = bytearray(ARCHIVE.read_bytes())
        raw[0] ^= 1
        copy.write_bytes(raw)
        unused = self.base / "unused"
        with self.assertRaises(ValueError):
            setup.prepare(copy, unused)
        self.assertFalse(unused.exists())

    def test_conflicting_store_geometry_or_frame(self):
        reader = field_return.read_store
        for mismatch in ("geometry", "frame", "scale"):
            with self.subTest(mismatch=mismatch):

                def changed(path, spec, mismatch=mismatch):
                    xyz, meta = reader(path, spec)
                    xyz = xyz.copy()
                    if mismatch == "geometry":
                        xyz[2, 2, 2] += 0.5
                    elif mismatch == "frame":
                        meta["coordinates"]["volume_uuid"] = "different"
                    else:
                        meta["scale"][1] = 1
                    return xyz, meta

                root = self.base / mismatch
                with (
                    mock.patch.object(field_return, "read_store", side_effect=changed),
                    self.assertRaisesRegex(ValueError, "geometry or frame"),
                ):
                    setup.prepare(ARCHIVE, root)
                self.assertFalse((root / "inputs").exists())
                self.assertFalse((root / "partial.zarr").exists())


if __name__ == "__main__":
    unittest.main()
