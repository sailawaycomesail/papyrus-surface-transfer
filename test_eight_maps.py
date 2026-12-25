"""Synthetic full-canvas export checks. No study data or model needed."""

import unittest
from io import BytesIO

import numpy as np
import tifffile

from eight_maps import images, raster, tiff
from eight_render import ORDER


class TestMaps(unittest.TestCase):
    def test_masked_origin_and_scale(self):
        shape = (320, 270)
        origins = [(128, 128), (0, 0)]
        valid = np.ones((2, 6, 128, 128), bool)
        valid[0, 5, 3, 4] = False
        a = np.full(valid.shape, 0.5, "f4")
        b = np.full(valid.shape, 0.125, "f4")
        counts = np.ones((2, 128, 128), np.uint8)
        counts[1] = 4
        data = dict(
            images(shape, origins, valid, {"fixed": a, "overlap": b}, counts, ORDER)
        )
        self.assertEqual(len(data), 12)
        self.assertEqual(data["fixed-guard"][131, 132], 0)
        self.assertEqual(data["fixed-guard"][132, 131], 127)
        self.assertEqual(data["overlap-guard"][132, 131], 31)
        self.assertEqual(data["overlap-raw"][131, 132], 31)
        self.assertEqual(data["valid-guard"][131, 132], 0)
        self.assertEqual(data["valid-guard"][132, 131], 255)
        self.assertEqual(data["contexts"][123, 12], 4)
        self.assertEqual(data["contexts"][134, 144], 1)
        self.assertTrue(
            all(
                x.shape == shape and not x[256:].any() and not x[:, 256:].any()
                for x in data.values()
            )
        )
        self.assertEqual(data["overlap-reference"][88, 222], 0)
        for k, x in data.items():
            raw = tiff(x, {"map": k})
            np.testing.assert_array_equal(x, tifffile.imread(BytesIO(raw)))

    def test_invalid_roster(self):
        for origins in [[(0, 0), (0, 0)], [(1, 0)], [(128, 0)], [(-128, 0)]]:
            with self.assertRaises(ValueError):
                raster((255, 128), origins, np.zeros((len(origins), 128, 128), "u1"))
