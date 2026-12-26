# SPDX-License-Identifier: MIT
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

import contrast_edit as edit
import contrast_kit as kit
import contrast_view as view
from local_source import digest


class CaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        with ZipFile(kit.ARCHIVE) as z:
            for name, h in kit.projects().items():
                b = z.read(name)
                if digest(b) != h:
                    raise ValueError(name)
                p = cls.root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
        cls.cases, cls.reports = kit.audit(cls.root)

    def test_known_centers(self):
        self.assertEqual(self.reports[0]["center_samples"], [31.0, 31.0])
        np.testing.assert_allclose(
            self.reports[1]["center_samples"],
            [123.46322513, 141.55687009],
            rtol=0,
            atol=1e-7,
        )
        self.assertEqual([r["portable_changed"] for r in self.reports], [51962, 90055])
        for r in self.reports:
            self.assertLess(r["max_cycle_fine_voxels"], 0.001761)
            self.assertAlmostEqual(r["center_displacement_um"], 5.45, places=2)
            self.assertEqual(r["moved"], 25)
            self.assertTrue(r["rim"])

    def test_kit(self):
        self.assertEqual(kit.verify()["files"], 406)
        with ZipFile(kit.ARCHIVE) as z:
            self.assertEqual(z.read("compare.html"), edit.review.page(self.cases))
            self.assertEqual(len([n for n in z.namelist() if n.endswith(".vcproj")]), 2)

    def test_boundaries(self):
        with self.assertRaisesRegex(ValueError, "include-rim"):
            edit.prepare(self.root, "131", self.root / "row-131/saved.tifxyz")
        with self.assertRaises(ValueError):
            edit.prepare(
                self.root, "131", self.root / "row-128/saved.tifxyz", include_rim=True
            )

    def test_unchanged(self):
        for row in edit.ROWS:
            _, record, _ = edit.prepare(
                self.root, row, self.root / ("row-" + row) / "surfaces.vcobj"
            )
            self.assertEqual(record["portable_changed"], 0)
            self.assertEqual(record["moved"], 0)
            self.assertEqual(record["max_cycle_fine_voxels"], 0)

    def test_replay(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "my-review"
            result = edit.run(self.root, "131", out)
            self.assertEqual(result, json.loads((out / "checks.json").read_bytes()))
            for k in edit.review.PLACEMENTS:
                self.assertEqual(
                    (out / (k + ".zip")).read_bytes(),
                    base64.b64decode(self.cases[1]["zip"][k], validate=True),
                )
            with self.assertRaises((ValueError, FileExistsError)):
                edit.run(self.root, "131", out)

    def test_no_dirty_original(self):
        p = self.root / "row-131/saved.tifxyz/meta.json"
        data = p.read_bytes()
        try:
            p.write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "Changed project member"):
                edit.prepare(self.root, "131")
        finally:
            p.write_bytes(data)

    def test_selector_and_slices(self):
        fields = [
            ["s", 5, 5, 1],
            ["x", 5, 5, 0],
            ["s", 5, 6, 0],
            ["s", 4, 5, 0],
            ["s", 4, 4, 0],
        ]
        self.assertEqual(view.nearest(fields, 0), 3)
        self.assertEqual(view.nearest(fields, 2), 2)
        with self.assertRaises(ValueError):
            view.nearest(fields[:2], 0)
        for case in self.cases:
            cut = view.cut(case)
            self.assertEqual(cut.shape, (97, 215))
            low, high = case["support"][0][12]
            self.assertGreaterEqual(int(cut[42:55, 101:114].min()), low)
            self.assertLessEqual(int(cut[42:55, 101:114].max()), high)

    def test_bad_archive_and_output(self):
        with TemporaryDirectory() as d:
            zip_path = Path(d) / "invalid.zip"
            with ZipFile(zip_path, "x") as z:
                z.writestr("../outside", b"?")
            with self.assertRaisesRegex(ValueError, "inventory"):
                kit.verify(zip_path)
            with self.assertRaises(ValueError):
                kit.build(self.root, self.root / "inside.zip")
            self.assertFalse((Path(d) / "outside").exists())


if __name__ == "__main__":
    unittest.main()
