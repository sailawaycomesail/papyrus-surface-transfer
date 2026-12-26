# SPDX-License-Identifier: MIT
"""Independent integration and dependence checks. No CT or network required."""

from __future__ import annotations

import json
import unittest
from itertools import pairwise, product
from unittest.mock import patch

import numpy as np
from scipy.ndimage import map_coordinates

import fine_sensitivity as s
from local_source import checked


def integrate(a, point):
    """Exact for a trilinear field. Partition at integer planes and integrate by midpoints."""
    segments = []
    for x in point:
        h = 4.32 / 2.215
        interior = [v for v in range(len(a)) if x - h < v < x + h]
        limits = [x - h, *interior, x + h]
        segments.append([((u + v) / 2, (v - u) / (2 * h)) for u, v in pairwise(limits)])
    cells = np.asarray(list(product(*segments)))
    values = map_coordinates(
        a, cells[:, :, 0].T, order=1, output=float, prefilter=False
    )
    return values @ cells[:, :, 1].prod(axis=1)


class Integration(unittest.TestCase):
    def test_partition_of_unity_and_center(self):
        f = np.r_[0.0, 1e-12, np.linspace(0.01, 0.99, 99), 1 - 1e-12]
        w = s.weights(f)
        self.assertEqual(w.shape, (len(f), 6))
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(w.sum(axis=-1), 1, atol=2e-15, rtol=0)
        np.testing.assert_allclose(w @ np.arange(-2, 4), f, atol=2e-15, rtol=0)

    def test_arbitrary_gray_volume(self):
        rng = np.random.default_rng(14)
        a = rng.integers(0, 256, (16, 16, 16), dtype=np.uint8)
        p = np.array(
            [
                [2, 2, 2],
                [2.25, 7.39, 11.9],
                [12.99, 3.5, 6.25],
                [4, 8, 12],
                [7.5, 7.5, 7.5],
                [5.1, 11.3, 10.7],
            ]
        )
        expected = np.array([integrate(a, v) for v in p])
        got = s.average(a, p.reshape(2, 3, 3))
        np.testing.assert_allclose(got, expected.reshape(2, 3), atol=1e-12, rtol=0)

    def test_off_axis_ramp(self):
        z, y, x = np.indices((14, 15, 19))
        q = np.array([[4.1, 5.5, 9.3], [10.4, 8, 13.7]])
        np.testing.assert_allclose(
            s.average(7 + 4 * x + 3 * y - 2 * z, q),
            7 + q @ [-2, 3, 4],
            atol=1e-12,
            rtol=0,
        )

    def test_fail_at_coverage_edges(self):
        with self.assertRaises(ValueError):
            s.weights([0.5, 1])
        for p in ([1.99, 3, 4], [4, 4, 9], [4, np.nan, 7]):
            with self.assertRaises(ValueError):
                s.average(np.ones((10, 11, 12)), np.array([p]))


class Clusters(unittest.TestCase):
    def test_whole_band_removal_and_outliers(self):
        d = np.repeat([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0], 12)
        d[1] = 1e12
        out = s.by_band(d)
        self.assertEqual(out["median_of_band_medians"], 5.5)
        self.assertEqual(out["omit_1"]["range"], [5.0, 6.0])
        self.assertEqual(out["omit_1"]["median_of_retained_medians"], 5.5)
        self.assertEqual(out["omit_2"]["median_by_omitted_bands"]["1,2"], 4.5)
        self.assertEqual(len(out["omit_2"]["median_by_omitted_bands"]), 28)
        with self.assertRaises(ValueError):
            s.by_band(d[:-1])

    def test_reversals_ties_and_missing(self):
        x = np.ones((96, 2))
        x[0] = [0.01, -0.01]
        x[1] = [0.011, -0.01001]
        x[2] = [-1, 0]
        x[3] = [np.nan, 0.5]
        x[4] = [-1, -2]
        x[5] = [0, 0]
        got = s.stability(x)
        self.assertEqual(
            got["counts"],
            {
                "always_profile": 90,
                "always_affine": 1,
                "both_signs": 2,
                "ties_no_reversal": 2,
                "incomplete": 1,
            },
        )
        self.assertEqual(got["both_beyond_0.01"], {"n": 1, "ids": ["b01-02"]})
        empty = s.by_band(np.full(96, np.nan))
        self.assertIsNone(empty["omit_2"]["range"])

    def test_bundled_audit(self):
        with patch("requests.Session.request", side_effect=AssertionError("offline")):
            data = json.loads(checked(s.PAGE, s.PIN))
            spec = s.load()
            calculated = s.assemble(spec, data["box_arms_by_site"])
            s.check_close(data, calculated)
        self.assertEqual(
            data["by_reference"]["blurred"]["depth_0"]["profile_minus_affine"]["wins"],
            60,
        )
        self.assertEqual(
            data["profile_minus_affine_signs"]["all_15"]["both_beyond_0.01"]["n"], 12
        )
        with self.assertRaises(ValueError):
            s.check_close({"n": 4}, {"n": 5})
        with self.assertRaises(ValueError):
            s.check_close([0.25], [0.2501])


if __name__ == "__main__":
    unittest.main()
