"""Self-contained ZIP checks and an optional Villa CPU reader check."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from replica_bundle import (
    FILES,
    GRID_NAME,
    HERE,
    ZIP,
    digest,
    pack,
    read,
    read_grid,
    receipt,
    unpack,
    verify,
)


class ReplicaBundleTests(unittest.TestCase):
    def test_manifest_and_credits(self):
        self.assertEqual(receipt(ZIP), read("bundle.json"))
        with ZipFile(ZIP) as z:
            names = {GRID_NAME + "/" + name for name in FILES} | {
                "README.txt",
                "DATA.md",
            }
            self.assertEqual(z.namelist(), sorted(names | {"manifest.json"}))
            self.assertIsNone(z.testzip())
            for item in z.infolist():
                self.assertEqual(item.date_time, (2026, 12, 25, 0, 0, 0))
                self.assertEqual(item.compress_type, ZIP_STORED)
                self.assertEqual(item.external_attr >> 16, 0o100644)
            m = json.loads(z.read("manifest.json"))
            self.assertEqual(
                m["sha256"], {name: digest(z.read(name)) for name in names}
            )
            self.assertEqual(m["sources"], read("sources.json"))
            self.assertEqual(m["grid"], read("grid.json"))
            self.assertEqual(m["grid_directory"], GRID_NAME)
            self.assertEqual(m["target"], "20261223201937")
            self.assertEqual(z.read("DATA.md"), (HERE / "DATA.md").read_bytes())
            note = z.read("README.txt").decode("utf-8")
            for word in (
                m["target"],
                m["segment"],
                m["license"],
                "Vesuvius Challenge",
                "CC BY-NC 4.0",
            ):
                self.assertIn(word, note)

    def test_byte_identical_repack_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = unpack(ZIP, base / GRID_NAME)
            self.assertEqual(read_grid(folder).shape, (426, 691, 3))
            with self.assertRaises(FileExistsError):
                unpack(ZIP, folder)
            out = base / "repeat.zip"
            self.assertEqual(pack(folder, out), receipt(ZIP))
            self.assertEqual(out.read_bytes(), ZIP.read_bytes())
            with self.assertRaises(FileExistsError):
                pack(folder, out)

    def test_corruption_rejected_before_output(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            corrupt = base / "corrupt.zip"
            corrupt.write_bytes(ZIP.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                unpack(corrupt, base / GRID_NAME)
            self.assertFalse((base / GRID_NAME).exists())
            folder = unpack(ZIP, base / GRID_NAME)
            (folder / "meta.json").write_text("{}")
            with self.assertRaises(ValueError):
                pack(folder, base / "wrong.zip")
            self.assertFalse((base / "wrong.zip").exists())

    @unittest.skipUnless(os.environ.get("VILLA_DEMO_BINARY"), "Optional native reader")
    def test_archived_geometry_in_villa(self):
        result = verify(ZIP, Path(os.environ["VILLA_DEMO_BINARY"]).resolve())
        self.assertTrue(result["identical_repack"])
        native = result["native"]
        self.assertEqual(native["valid_vertices"], 175568)
        self.assertEqual(native["missing_triplets_minus_one"], 118798)
        self.assertEqual(len(native["patches"]), 9)
        self.assertEqual(native["pixel_centers"], 147456)
        self.assertLess(native["max_xyz_distance_voxels"], 0.003)
