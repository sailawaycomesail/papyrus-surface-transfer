# SPDX-License-Identifier: MIT
import unittest
from base64 import b64decode

import numpy as np

import camera_gallery as gallery


class Display(unittest.TestCase):
    def test_disjoint_blocks(self):
        x = np.arange(600).reshape(20, 30)
        b = gallery.blocks(x)
        self.assertEqual(b.shape, (2, 3))
        self.assertEqual(x.sum(), b.sum())
        self.assertEqual(b[1, 2], x[10:, 20:].sum())
        with self.assertRaises(ValueError):
            gallery.blocks(x[1:])

    def test_compact_coverage(self):
        x = np.empty((20, 30), "f4")
        x.fill(np.nan)
        x[0, 0] = 0.9
        x[4, 5] = 0.1
        x[13, 4] = 0.56754
        support = np.isfinite(x)
        counts = gallery.blocks(support)
        data = gallery.density(x, support, counts)
        values = np.frombuffer(b64decode(data), dtype="<u2")
        np.testing.assert_array_equal(values, [5000, 0, 0, 5675, 0, 0])
        np.testing.assert_array_equal(counts, [[2, 0, 0], [1, 0, 0]])
        with self.assertRaises(ValueError):
            gallery.density(x, ~support, counts)

    def test_one_data_boundary(self):
        page = gallery.TEMPLATE.read_text()
        self.assertEqual(page.count("@@DATA@@"), 1)
        self.assertIn("connect-src 'none'", page)
        self.assertNotIn("<script src", page)
        self.assertNotIn("fetch(", page)
        self.assertEqual(page.count("<canvas "), 3)


if __name__ == "__main__":
    unittest.main()
