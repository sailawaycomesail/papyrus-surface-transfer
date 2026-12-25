"""Small, deterministic tests for the independent interior-crop exporter."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from continuous import save
from eight_grid import SEGMENTS
from eight_region import combine, schedule


class TestRegion(unittest.TestCase):
    def test_every_phase(self):
        for i in range(128):
            origin = (512 + i, 640 + (93 * i) % 128)
            shape = (17, 101)
            coords, parents, top, dims = schedule(SEGMENTS[0], origin, shape)
            n = np.zeros(dims, np.uint8)
            h, w = shape
            for r, c in coords:
                n[r - top[0] : r - top[0] + 128, c - top[1] : c - top[1] + 128] += 1
            y, x = np.subtract(origin, top)
            self.assertTrue((n[y : y + h, x : x + w] == 4).all())
            self.assertTrue(all(r % 128 == c % 128 == 0 for r, c in parents))
            self.assertEqual(len(parents) * 128**2, n.size)

    def test_paired(self):
        start = (480, 530)
        shape = (130, 63)
        coords, _, _, _ = schedule(SEGMENTS[0], start, shape)
        p = np.stack([np.full((128, 128), (r + 2 * c) / 4096, "f4") for r, c in coords])
        mask = np.ones(shape, bool)
        mask[0, 0] = False
        info = {"origin_rc": start, "origins": coords}
        out = combine(info, mask, p, np.ones((128, 128), "f4"))
        self.assertTrue(np.isnan(out["score"][0, 0]))
        self.assertEqual(out["coverage"][0, 0], 0)
        self.assertEqual(out["ink"][0, 0], 0)
        for i, j in [(0, 9), (41, 21), (129, 62)]:
            y, x = start[0] + i, start[1] + j
            expected = [
                (r + 2 * c) / 4096
                for r, c in coords
                if 0 <= y - r < 128 and 0 <= x - c < 128
            ]
            self.assertEqual(len(expected), 4)
            self.assertEqual(out["score"][i, j], np.mean(expected))
            self.assertAlmostEqual(float(out["spread"][i, j]), np.std(expected))
            self.assertEqual(
                out["isolated"][i, j], (y // 128 * 128 + 2 * (x // 128 * 128)) / 4096
            )
        p[-1].fill(np.nan)
        with self.assertRaises(ValueError):
            combine(info, mask, p, np.ones((128, 128), "f4"))

    def test_invalid_request(self):
        for origin, shape in [
            ((0, 0), (1, 1)),
            ((128, 128), (0, 7)),
            ((128, 128), (10, 257)),
            ((4100, 128), (16, 1)),
            ((-1, 14), (10, 10)),
        ]:
            with self.assertRaises(ValueError):
                schedule(SEGMENTS[0], origin, shape)

    def test_one_column(self):
        with TemporaryDirectory() as d:
            a = np.arange(21 * 7, dtype="u1").reshape(21, 7, 1)
            save(Path(d), "stack", a, "ZYX")
            with tifffile.TiffFile(Path(d) / "stack.tif") as f:
                self.assertEqual(len(f.pages), 21)
                np.testing.assert_array_equal(f.asarray(), a)
