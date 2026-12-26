# SPDX-License-Identifier: MIT
"""Audit both coordinates of the XY viewer at every site and depth."""

import base64
import unittest

import numpy as np

import compact_sections as view


class Sections(unittest.TestCase):
    def test_exact_boundary_and_malformed(self):
        y, x = np.indices((5, 5))
        grid = np.stack((20 + x, 30 + 2 * y, 3 * y + x * 0.25), axis=-1).astype(float)
        hit = view.section(grid, 6)
        self.assertEqual(hit.shape, (513, 4))
        np.testing.assert_array_equal(hit[0], [20, 34, 2, 0])
        np.testing.assert_allclose(
            hit[:, 1], 30 + 2 * (6 - 0.25 * hit[:, 3]) / 3, atol=1e-12
        )
        for z in (0, 12, 14):
            with self.assertRaisesRegex(ValueError, "cross"):
                view.section(grid, z)
        grid[2, 1, 2] = grid[1, 1, 2]
        with self.assertRaisesRegex(ValueError, "cross"):
            view.section(grid, 5)

    def test_independent_crossing_replay(self):
        data = view.records()
        self.assertEqual(len(data["sites"]), 8)
        points = 0
        pixels = 0
        max_delta = 0
        for item in data["sites"]:
            samples = base64.b64decode(item["xy"], validate=True)
            self.assertEqual(len(samples), item["width"] * item["height"] * 5)
            pixels += len(samples)
            self.assertEqual(len(item["images"]), 3)
            for image in item["images"]:
                self.assertEqual(len(base64.b64decode(image, validate=True)), 312**2)
            for z in item["levels"]:
                lines = []
                for frame in item["grids"]:
                    g = np.array(frame)
                    actual = view.section(g, z)
                    # Bisection in local row across all four cells. Avoid the
                    # within-cell formula and interpolate in the opposite order.
                    c = np.arange(513, dtype=float) / 128
                    j = np.minimum(c.astype(int), 3)

                    def coord(row, g=g, j=j, c=c):
                        i = np.minimum(row.astype(int), 3)
                        rx = (row - i)[:, None]
                        cx = (c - j)[:, None]
                        a = (1 - rx) * g[i, j] + rx * g[i + 1, j]
                        b = (1 - rx) * g[i, j + 1] + rx * g[i + 1, j + 1]
                        return (1 - cx) * a + cx * b

                    low, high = np.zeros_like(c), np.full_like(c, 4.0)
                    for _ in range(48):
                        mid = (low + high) * 0.5
                        left = coord(mid)[:, 2] < z
                        low = np.where(left, mid, low)
                        high = np.where(left, high, mid)
                    r = (low + high) * 0.5
                    np.testing.assert_allclose(
                        actual,
                        np.column_stack((coord(r)[:, :2], r, c)),
                        rtol=0,
                        atol=1e-9,
                    )
                    lines.append(actual[:, :2])
                    points += len(c)
                diff = np.linalg.norm(lines[1] - lines[2], axis=1)
                max_delta = max(max_delta, float(diff.max()))
                np.testing.assert_array_equal(np.rint(lines[1]), np.rint(lines[2]))
        self.assertEqual((points, pixels), (61560, 1794720))
        self.assertGreater(max_delta, 0.000129)
        self.assertLess(max_delta, 0.000130)

    def test_rebuild_without_network(self):
        page = view.page()
        self.assertIn(b"default-src 'none'", page)
        self.assertNotIn(b"__DATA__", page)
        self.assertEqual(page, (view.ROOT / "sections.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
