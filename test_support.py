"""Offline checks for the optional masks, including a real filtered grid."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from mesh import RESULTS, load_grid, valid_mask
from screen import select
from support import signal


class Screening(unittest.TestCase):
    def test_bins_use_xyz_and_no_wraparound(self):
        a = np.zeros((1, 2, 3), np.uint8)
        a[0, 1, 2] = 80
        points = [[64, 32, 1], [95.99, 63, 31], [-1, 32, 1], [1, 32, 64], [96, 32, 1]]
        np.testing.assert_array_equal(
            signal(points, a), [True, True, False, False, False]
        )

    def test_all_grids_and_probe_breakdown(self):
        data = json.loads((RESULTS / "support.json").read_text())
        n = np.zeros((2, 2), int)
        number = 0
        for sample in data["samples"]:
            for g in sample["grids"]:
                number += 1
                grid, _ = load_grid(RESULTS / g["grid"])
                mask = np.asarray(Image.open(RESULTS / g["mask"]))
                np.testing.assert_array_equal(valid_mask(grid), mask > 0)
                self.assertTrue(np.isin(mask, [0, 1, 3, 5, 7, 9, 11, 13, 15]).all())
                self.assertEqual(g["all_checks"], int((mask == 15).sum()))
                self.assertEqual(g["both_nonzero"], int(((mask & 13) == 13).sum()))
                self.assertEqual(g["inside_hull"], int(((mask & 2) > 0).sum()))
            for row in sample["probe_checks"]:
                n[int(bool(row["flags"] & 2)), int(row["measurable"])] += 1
        self.assertEqual(number, 75)
        np.testing.assert_array_equal(n, [[7, 3], [0, 17]])

    def test_filtered_output_and_existing_path_protection(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "example.tifxyz"
            select("PHerc0139", "20260311000000", folder)
            grid, _ = load_grid(folder)
            self.assertEqual(int(valid_mask(grid).sum()), 81634)
            self.assertTrue((grid[~valid_mask(grid)] == -1).all())
            with self.assertRaises(ValueError):
                select("PHerc0139", "20260311000000", folder)
