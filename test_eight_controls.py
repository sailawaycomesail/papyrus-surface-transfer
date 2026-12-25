"""Small seam, weighting and missing-class checks for the later comparison."""

import json
import unittest

import numpy as np

from eight_controls import NAMES, blur, jumps, local, rank, ratios, summary


class TestControls(unittest.TestCase):
    def test_seam_uses_six_matched_pixels(self):
        a = np.zeros((2, 128, 128), "f4")
        a[1] = 1
        v = np.ones_like(a, bool)
        v[0, 14, -17] = False
        v[1, 57, 16] = False
        n, delta = jumps([(0, 0), (0, 128)], v, dict.fromkeys(NAMES, a))
        self.assertEqual(n, 126)
        z = ratios(n, delta)["jumps"]["hann"]
        self.assertEqual(z, {"seam": 1.0, "offset": 0.0, "ratio": None})
        b = a.swapaxes(1, 2)
        count, vals = jumps(
            [(0, 0), (128, 0)], v.swapaxes(1, 2), dict.fromkeys(NAMES, b)
        )
        self.assertEqual(count, n)
        np.testing.assert_array_equal(vals, delta)

    def test_full_tile_blur_respects_gate(self):
        a = np.zeros((2, 128, 128), "f4")
        a[1] = 1
        v = np.ones_like(a, bool)
        x = blur([(0, 0), (0, 128)], a, v)
        self.assertGreater(x[0, 16, -1], 0)
        self.assertAlmostEqual(float(x[0, 16, -1] + x[1, 16, 0]), 1)
        v[1] = False
        x = blur([(0, 0), (0, 128)], a, v)
        self.assertEqual(x[0].max(), 0)
        self.assertTrue(np.isnan(x[1]).all())

    def test_rank_undefined_and_harm(self):
        self.assertEqual(rank(np.zeros(0, bool), np.zeros(0, "f4"))["ap"], None)
        m = np.ones((2, 1, 2), bool)
        y = np.array([[[0, 1]], [[1, 1]]], bool)
        a = y.astype("f4")
        data = dict.fromkeys(NAMES, a)
        data["hann"] = 1 - a
        rows = local([(0, 0), (128, 0)], m, y, data)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        rec = summary(rows)
        self.assertEqual(rec["undefined"], 1)
        self.assertEqual(rec["ap"]["worse"], 1)
