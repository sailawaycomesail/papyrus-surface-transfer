"""Offline regression checks for the PHerc1447 mask-edge diagnostic."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from failure_case import (
    OUT,
    SITES,
    analyse,
    analyse_all,
    cached_only,
    compare,
    cube,
    extract,
    load_pairs,
    sites,
)


class FailureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch(
            "requests.Session.request",
            side_effect=AssertionError("No external requests"),
        ):
            cls.plan, cls.records = sites()
            with np.load(OUT / "crops.npz", allow_pickle=False) as data:
                cls.inputs = dict(data)
            cls.actual = analyse_all(cls.plan, cls.records, cls.inputs)
            cls.rows = {r["index"]: r for r in cls.actual["sites"]}

    def test_offline_replay(self):
        compare(json.loads((OUT / "measurements.json").read_text()), self.actual)
        self.assertEqual(tuple(self.rows), SITES)
        self.assertEqual(SITES, (1, 4, 14, 35))
        self.assertFalse(any(r["inside_fit_hull"] for r in self.rows.values()))

    def test_support_explains_outliers(self):
        for idx, count, paired, vertex in ((14, 1920, 1760, 608), (35, 1600, 1360, 0)):
            row = self.rows[idx]
            self.assertGreater(row["distance_voxels"], 48)
            self.assertEqual(row["source_nonzero"], count)
            self.assertEqual(row["source_vertex_nonzero_interpolated"], vertex)
            self.assertGreater(row["binary_filtered_ncc_at_peak"], 0.60)
            self.assertGreater(row["raw_with_zeros"]["peak"], 0.8)
            shared = row["raw_common_nonzero"]
            self.assertEqual(shared["n"], paired)
            self.assertLess(abs(shared["peak"]), 0.02)
            self.assertGreater(shared["affine"], 0.50)
            thin = row["raw_common_eroded_once"]
            self.assertLess(thin["n"], paired)
            self.assertGreater(thin["affine"] - thin["peak"], 0.45)

    def test_comparison_sites(self):
        for idx in (1, 4):
            row = self.rows[idx]
            self.assertLess(row["distance_voxels"], 1.0)
            self.assertIsNone(row["binary_filtered_ncc_at_peak"])
            self.assertGreater(row["raw_common_nonzero"]["n"], 63990)
            self.assertGreater(row["raw_common_nonzero"]["peak"], 0.75)

    def test_corruption_and_bounds(self):
        with self.assertRaises(ValueError):
            cube([153, 0, 0])
        with self.assertRaises(ValueError):
            cube([0, -1, 0])
        one = {k: v[0].copy() for k, v in self.inputs.items()}
        one["source"][0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "Occupancy"):
            analyse(self.records[0], one)
        with self.assertRaisesRegex(ValueError, "Decoded CT"):
            extract(np.zeros((64, 64, 64), np.uint8), None, self.records[0])

    def test_cache_miss_cannot_fetch(self):
        with (
            patch("ct.CACHE", Path(__file__)),
            patch(
                "requests.Session.request", side_effect=AssertionError("Tried network")
            ),
        ):
            with self.assertRaises(OSError):
                load_pairs(self.plan, self.records)
            with self.assertRaises(ValueError):
                cached_only("../not-an-object")


if __name__ == "__main__":
    unittest.main()
