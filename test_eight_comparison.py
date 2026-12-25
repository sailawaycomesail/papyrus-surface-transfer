"""Offline checks of crop selection, orientation, and AP ties."""

import unittest

import numpy as np

from eight_comparison import ap, choose, mosaic


class Comparison(unittest.TestCase):
    def test_order_and_ties(self):
        rc = [(128, 128), (128, 0), (0, 128), (0, 0)]
        mask = np.ones((4, 128, 128), bool)
        info, ids = choose({"b": (rc, mask), "a": (rc, mask)})
        self.assertEqual((info["segment"], info["tied"]), ("a", 2))
        tiles = np.broadcast_to(np.arange(4)[:, None, None], mask.shape)
        np.testing.assert_array_equal(
            mosaic(tiles, ids)[::128, ::128], [[3, 2], [1, 0]]
        )
        other = mask.copy()
        other[1, 10, 10] = False
        self.assertEqual(choose({"b": (rc, mask), "a": (rc, other)})[0]["segment"], "b")

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            choose({"x": ([(0, 0), (0, 128)], np.ones((2, 128, 128), bool))})

    def test_ap_ties(self):
        y = np.array([0, 1, 1], bool)
        x = np.array([1.0, 1.0, 0.0])
        self.assertAlmostEqual(ap(y, x), (0.5 + 2 / 3) / 2)
        self.assertAlmostEqual(ap(y[::-1], x[::-1]), ap(y, x))
