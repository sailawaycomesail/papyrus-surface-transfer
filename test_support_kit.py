# SPDX-License-Identifier: MIT
"""Offline regression tests on authenticated kit inputs, with no live desktop."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import support_demo as demo
import support_kit as kit
import tifffile
from local_source import digest


class RescueKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.site = demo.info()
        with ZipFile(kit.ARCHIVE) as z:
            for k, pin in cls.site["files"].items():
                p = cls.root / k
                p.parent.mkdir(parents=True, exist_ok=True)
                data = z.read(k)
                if digest(data) != pin:
                    raise ValueError("Unexpected kit input")
                p.write_bytes(data)

    def test_inventory_and_both_renders(self):
        with patch(
            "requests.sessions.Session.request", side_effect=AssertionError("network")
        ):
            meta = kit.verify()
        self.assertFalse(meta["source_cache_checked"])
        self.assertEqual(len(self.site["context"]["raw_sha256"]), 17)
        for name, n in (("saved", 16), ("directed", 535)):
            self.assertEqual(meta["examples"][name]["outside_original"], n)
            self.assertEqual(meta["examples"][name]["outside_extended"], 0)

    def test_default_masks_and_files(self):
        dest = self.root / "run"
        report = demo.run(self.root, output=dest)
        self.assertEqual(report, json.loads((dest / "report.json").read_text()))
        self.assertEqual(report["engine"], "portable")
        self.assertEqual(
            report["render_ct_sha256"], self.site["context"]["full_ct_sha256"]
        )
        for k, h in report["files"].items():
            self.assertEqual(digest((dest / k).read_bytes()), h)
        a = tifffile.imread(dest / "outside-original.tif")
        self.assertEqual(a.shape, (5, 312, 312))
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(np.unique(a).tolist(), [0, 255])
        self.assertEqual(np.count_nonzero(a, axis=(1, 2)).tolist(), [0, 0, 0, 0, 535])
        self.assertEqual(report["plan"]["original"]["edited"]["near"], 536)
        self.assertEqual(report["plan"]["extra_ct_bytes"], 4718592)
        with self.assertRaises(ValueError):
            demo.run(self.root, output=dest)
        self.assertEqual(report, json.loads((dest / "report.json").read_text()))

    def test_explicit_custom_rim_and_unedited_store(self):
        edit = self.root / "saved.tifxyz"
        with self.assertRaises(ValueError):
            demo.run(self.root, edit=edit)
        rec = demo.run(self.root, edit=edit, include_rim=True)
        self.assertFalse(rec["rendered"])
        self.assertEqual(rec["changed_controls"], 25)
        self.assertEqual(
            rec["edit_sha256"], self.site["examples"]["saved"]["edit_sha256"]
        )
        unedited = demo.run(self.root, edit=self.root / "project/surfaces.vcobj")
        self.assertEqual(unedited["plan"]["status"], "unchanged")
        self.assertEqual(unedited["render_ct_sha256"], self.site["ct_sha256"])

    def test_bounds_and_one_sided_restore(self):
        site, strips = demo.pristine(self.root)
        case = demo.tool.inspect(
            self.root / "project",
            self.root / "saved.tifxyz",
            expected=site["field_sha256"],
            include_rim=True,
        )
        p = case.receipt["plan"]
        full = demo.restore(case, site, strips)
        self.assertTrue(np.array_equal(full[:, 18:114], case.original_ct))
        self.assertEqual(full[:, :18].tobytes(), strips["context/lo.u8"])
        self.assertEqual(full[:, 114:].tobytes(), strips["context/hi.u8"])
        # Exercise only the crop adapter here. The renderer separately rechecks the solver.
        p.update(origin_xyz=[6979, 4110, 10810], shape_zyx=[384, 100, 384])
        self.assertTrue(
            np.array_equal(demo.restore(case, site, strips), full[:, 14:114])
        )
        for start, shape in (
            ([6979, 4094, 10810], [384, 116, 384]),
            ([6979, 4114, 10810], [384, 111, 384]),
            ([6979, 4114, 10810], [384, 95, 384]),
            ([6977, 4114, 10810], [384, 96, 386]),
        ):
            p.update(origin_xyz=start, shape_zyx=shape)
            with self.assertRaises(ValueError):
                demo.restore(case, site, strips)
        p.update(status="blocked")
        with self.assertRaises(ValueError):
            demo.restore(case, site, strips)

    def test_changed_data_or_store_companion(self):
        for k in (
            "project/field.json",
            "project/surfaces.vcobj",
            "project/ct.zarr/0.1.1",
            "context/lo.u8",
            "context/hi.u8",
            "saved.tifxyz/x.tif",
            "directed.tifxyz/meta.json",
        ):
            p = self.root / k
            body = p.read_bytes()
            try:
                p.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
                with self.subTest(k=k), self.assertRaises(ValueError):
                    demo.pristine(self.root)
            finally:
                p.write_bytes(body)
        for suffix in ("-journal", "-shm", "-owner", "-wal"):
            side = self.root / ("project/surfaces.vcobj" + suffix)
            try:
                side.touch()
                with self.assertRaises(ValueError):
                    demo.pristine(self.root)
            finally:
                side.unlink()

    def test_paths_and_missing_cache(self):
        with self.assertRaises(ValueError):
            demo.run(self.root, edit=self.root / "saved.tifxyz", example="directed")
        with self.assertRaises(ValueError):
            demo.run(self.root, output=self.root / "project/no")
        with self.assertRaises(ValueError):
            demo.run(self.root, appimage=self.root / "no")
        with self.assertRaises(ValueError):
            kit.pack(self.root, self.root / "no.zip")
        with self.assertRaises((ValueError, FileNotFoundError)):
            kit.check_cache(self.root / "missing", self.site)
        link = self.root / "alias"
        try:
            link.symlink_to(self.root / "context", target_is_directory=True)
        except OSError:
            self.skipTest("Symlinks unavailable")
        with self.assertRaises(ValueError):
            demo.run(self.root, output=link / "no")
        self.assertFalse((self.root / "context/no").exists())


if __name__ == "__main__":
    unittest.main()
