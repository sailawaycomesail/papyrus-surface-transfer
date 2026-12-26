# SPDX-License-Identifier: MIT
import json
import unittest
import numpy as np
from band_example import example, donor, verify
from band_source import BANDS, locations, inventory, ROOT
from band_study import summarize, STUDY


class Evidence(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(len(inventory()), 460)
        self.assertEqual(sum(v is None for v in inventory().values()), 76)
        for letter in BANDS:
            points = [
                coord
                for k in ("center", "perimeter", "known")
                for coord in locations(letter, k)
            ]
            self.assertEqual(len(set(points)), 15)
        data = json.loads(STUDY.read_bytes())
        summaries = summarize(data)
        self.assertEqual(summaries["known"]["exact"], 27)
        self.assertEqual(summaries["known"]["stored_references"], 29)
        self.assertEqual(
            summaries["perimeter"]["positions_in_existing_chunks"], 75497472
        )
        self.assertEqual(summaries["known"]["emitted_positions"], 28311552)
        self.assertEqual(summaries["perimeter"]["emitted"], 36)
        self.assertEqual(summaries["perimeter"]["visible_boundaries"], 38)
        self.assertEqual(summaries["perimeter"]["positive_mismatch"], 0)
        data["rows"].pop(3)
        with self.assertRaises(ValueError):
            summarize(data)

    def test_real_specimen(self):
        arrays, report = example()
        self.assertTrue(report["simulated"])
        self.assertEqual(report["positions_from_source"], 96 * 128**2)
        self.assertEqual(report["origin_zyx"], [12789, 3088, 3833])
        np.testing.assert_array_equal(arrays["restored"], donor())
        self.assertTrue((ROOT / "example/report.json").is_file())
        verify()


if __name__ == "__main__":
    unittest.main()
