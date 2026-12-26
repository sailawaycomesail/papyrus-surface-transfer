# SPDX-License-Identifier: MIT
"""Cross-check recorded native and portable images without network or desktop access."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import compact_strokes as c


class Strokes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("requests.Session.get", side_effect=AssertionError("Network")):
            cls.rows = c.verify()["rows"]

    def test_orders_and_distances(self):
        self.assertEqual(len(self.rows), 8)
        self.assertEqual(set(c.geo.SEGMENTS), {r["segment"] for r in self.rows})
        self.assertTrue(all(r["max_cycle_fine_voxels"] < 0.002014 for r in self.rows))
        self.assertEqual(
            sum(r["saved_coordinates"]["different"] for r in self.rows), 12
        )
        for row in self.rows:
            for shift, n in zip(
                row["shift_zyx"][::-1], row["coordinate_differences_xyz"], strict=True
            ):
                self.assertTrue(shift or n == 0)
        for k, n, limit in [
            ("fine", 3, 0.000489),
            ("historical", 2, 0.000123),
            ("axial", 2, 0.000123),
            ("profile", 2, 0.000123),
        ]:
            self.assertEqual(sum(r["returns"][k]["different"] for r in self.rows), n)
            self.assertLess(max(r["returns"][k]["maximum"] for r in self.rows), limit)

    def test_native_and_portable(self):
        for t, before, after, total in [
            ("five_slices", 82, 148, 3893760),
            ("surface", 17, 22, 778752),
            ("portable", 0, 17, 778752),
        ]:
            for when, want in [("before", before), ("after", after)]:
                values = [r[when][t] for r in self.rows]
                self.assertEqual(sum(v["pixels"] for v in values), total)
                self.assertEqual(sum(v["different"] for v in values), want)
                self.assertLessEqual(max(v["maximum"] for v in values), 1)
        self.assertEqual(sum(r["signed_stroke"]["different"] for r in self.rows), 230)
        self.assertEqual(max(r["signed_stroke"]["maximum"] for r in self.rows), 1)
        self.assertEqual(
            sum(r["changed_classification"]["surface"] for r in self.rows), 3
        )
        self.assertEqual(
            sum(r["changed_classification"]["five_slices"] for r in self.rows), 18
        )

    def test_no_byte_wrap(self):
        a = np.array([0, 255], dtype=np.uint8)
        self.assertEqual(
            c.image_delta(a, a[::-1]), {"pixels": 2, "different": 2, "maximum": 255}
        )
        self.assertEqual(c.image_delta(a.astype(int) - 200, a)["maximum"], 200)

    def test_refuse_wrong_archive(self):
        with (
            patch.object(c, "PACK", "0" * 64),
            self.assertRaisesRegex(ValueError, "Changed stroke archive"),
        ):
            c.verify()

    def test_model_and_center_locked(self):
        rows, pins = c.records()
        row = rows[0].copy()
        row["center_rc"] = [96, 19]
        with TemporaryDirectory() as tmp, ZipFile(c.ROOT / "strokes.zip") as z:
            with self.assertRaisesRegex(ValueError, "Unrecognized edit record"):
                c.decode(z, Path(tmp), row, "compact", pins=pins)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_render_requires_complete_cache(self):
        with self.assertRaisesRegex(ValueError, "Supply --cache"):
            c.replay(image=Path("untrusted"))


if __name__ == "__main__":
    unittest.main()
