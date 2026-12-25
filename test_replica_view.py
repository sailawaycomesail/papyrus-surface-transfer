"""Check the PHerc0814 viewer without fetching data or invoking a browser."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from replica_view import (
    PLATES,
    ROOT,
    VIEWS,
    build,
    check_center,
    correlation,
    section,
    survey_data,
)


class OfflineSurvey(unittest.TestCase):
    def test_section_on_the_middle_pixel(self):
        # Plane x = 101 intersects z = 5 at the middle CT column, x = 24.
        q = np.array(
            [[[101, 19, 4], [101, 21, 4]], [[101, 19, 6], [101, 21, 6]]],
            dtype=float,
        )
        center = np.array([101, 20, 5])
        lines = section(q, center)
        self.assertEqual(lines.shape, (2, 2, 2))
        np.testing.assert_array_equal(lines[:, :, 0], 24)
        self.assertEqual(sorted(lines[:, :, 1].ravel()), [23, 24, 24, 25])
        self.assertEqual(len(section(q, center + [25, 0, 0])), 0)
        q[0, 0] = -1
        self.assertEqual(len(section(q, center)), 0)
        q[1, 1] = np.inf
        with self.assertRaises(ValueError):
            section(q, center)

    def test_center_and_padding(self):
        y, x = np.indices((11, 11))
        q = np.full((12, 12, 3), -1.0)
        q[:11, :11] = np.stack((x * 5, y * 5, x * 5 + 100), axis=-1)
        center = np.array([26.5, 25.5, 126.5])
        check_center(q, center, [1, 2])
        with self.assertRaises(ValueError):
            check_center(q, center + [0.5, 0, 0], [1, 2])
        q[11, 11] = 0
        with self.assertRaises(ValueError):
            check_center(q, center, [1, 2])

    def test_undefined_correlation(self):
        self.assertIsNone(correlation(np.ones(3), np.arange(3)))
        self.assertAlmostEqual(correlation(np.arange(3), np.arange(3)[::-1]), -1)

    def test_real_stacks_and_pixels(self):
        rows = survey_data()
        self.assertEqual(len(rows), 24)
        with np.load(ROOT / "survey.npz", allow_pickle=False) as arrays:
            for i, row in enumerate(rows):
                self.assertEqual(row["origin"], arrays["origin_rc"][i].tolist())
                for m in VIEWS:
                    self.assertEqual(
                        base64.b64decode(row["stacks"][m]), arrays[m][i].tobytes()
                    )
                for m in PLATES:
                    plate = row["xy"][m]
                    self.assertTrue(plate["lines"])
                    self.assertEqual(
                        base64.b64decode(plate["image"]), arrays[m + "_xy"][i].tobytes()
                    )
                    np.testing.assert_array_equal(
                        plate["xyz"], arrays[m + "_center"][i]
                    )

    def test_wrong_receipt_or_correlation(self):
        report = json.loads((ROOT / "survey-ct.json").read_bytes())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for f in ("survey.json", "survey.npz"):
                (root / f).write_bytes((ROOT / f).read_bytes())
            report["sites"][0]["ncc"]["previous"]["smooth"] = -2
            (root / "survey-ct.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "correlation"):
                survey_data(root)
            report["arrays"]["smooth"] = "bad"
            (root / "survey-ct.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "arrays"):
                survey_data(root)

    def test_standalone_file(self):
        html = build()
        self.assertNotIn(b"/*SURVEY*/", html)
        self.assertIn(b"default-src 'none'", html)
        self.assertNotIn(b"<script src=", html)
        self.assertNotIn(b"<img src=", html)
        self.assertEqual(html, (ROOT / "review.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
