"""Synthetic checks and a geometry-only replay of the PHerc0500P2 examples."""

import unittest

import numpy as np

import p2_check as c


class CheckTests(unittest.TestCase):
    def test_layer_phase_and_ties_to_even(self):
        pages = np.arange(118, dtype=np.uint8)[:, None, None] + np.arange(
            2, dtype=np.uint8
        )
        a = c.pooled(pages)
        np.testing.assert_array_equal(a[:, 0, 0], np.arange(18, 99, 4))
        np.testing.assert_array_equal(a[:, 0, 1], np.arange(20, 101, 4))
        self.assertEqual(int(a[10, 0, 0]), 58)
        with self.assertRaises(ValueError):
            c.pooled(pages[1:])

    def test_phase_sign_and_missing_corner(self):
        r, s = np.indices((36, 36))
        grid = np.dstack([3 * r, 4 * s, np.full_like(r, 50)]).astype(float)
        p, n, ok, d = c.frame(grid, [5, 5], [101, 150, 120], "mid")
        np.testing.assert_allclose(p[1, 1], [3.3, 4.4, 50])
        np.testing.assert_allclose(n[1, 1], [0, 0, 1], atol=1e-12)
        self.assertTrue(ok.all())
        self.assertAlmostEqual(d * 4.317, 90.815)
        self.assertFalse(c.correct_orientation(p, -n, d).any())
        grid[2, 2] = -1
        masked = c.frame(grid, [5, 5], [101, 150, 120], "mid")[2]
        self.assertFalse(masked[0, 0])
        self.assertTrue(masked[-1, -1])

    def test_orientation_interior_minimum(self):
        # At the two endpoints both in-plane directions are positive together
        # or negative together. Between 1/4 and 3/4, exactly one has reversed.
        r, s = np.indices((2, 2), dtype=float)
        z = np.zeros_like(r)
        p = np.dstack([r / 4, s * 3 / 4, z])
        n = np.dstack([-r, -s, z + 1])
        self.assertFalse(c.correct_orientation(p, n, 1)[0, 0])
        self.assertTrue(c.correct_orientation(p, n, 0.1)[0, 0])

    def test_eight_midpoints_vs_one_and_absent_pixel(self):
        z, y, x = np.indices((61, 9, 9))
        v = (14 * abs(x - 4) + 8 * abs(y - 4) + 2 * abs(z - 30)).astype(np.int16)
        i, j = np.indices((3, 4))
        p = np.dstack([4 * i, 4 * j, i * 0 + 30]).astype(float)
        n = np.zeros_like(p)
        n[..., 2] = 1.0
        ok = np.array([[True, False]])
        point = c.render(v, np.zeros(3), p, n, ok, "mid", False)
        area = c.render(v, np.zeros(3), p, n, ok, "mid", True)
        # At nominal depth zero the center is a minimum. The four lateral
        # samples have |dx|=|dy|=1 and the two depths have |dz|=2.215/4.317.
        self.assertEqual(int(point[10, 0, 0]), 0)
        self.assertEqual(int(area[10, 0, 0]), round(14 + 8 + 2 * 2.215 / 4.317))
        np.testing.assert_array_equal(
            point[:, 0, 0], np.rint(2 * abs(np.arange(-10, 11)) * 8.86 / 4.317)
        )
        self.assertFalse(area[:, :, 1].any())

    def test_signed_interpolation_and_incomplete_stencil(self):
        z, y, x = np.indices((3, 4, 5))
        v = (200 - 17 * z - 11 * y - 2 * x).astype(np.uint8)
        xyz = np.array([[3.25, 2.5, 1.25]]) + [50, 30, 10]
        shift = np.array([10, 30, 50])
        val = c.tri(v, xyz, shift)
        self.assertEqual(val[0], 200 - 17 * 1.25 - 11 * 2.5 - 2 * 3.25)
        bad = v.astype(np.int16)
        bad[2, 3, 4] = -1
        with self.assertRaisesRegex(ValueError, "undecoded"):
            c.tri(bad, xyz, shift)
        with self.assertRaisesRegex(ValueError, "outside"):
            c.tri(v, xyz + 1, shift)

    def test_public_geometry(self):
        result = c.assess(geometry_only=True)
        self.assertEqual([row["index"] for row in result["fields"]], [7, 66, 160, 186])
        last = result["fields"][-1]["conditions"]
        self.assertEqual(last["mid"]["geometry_ok"], 16314)
        self.assertEqual(last["coarse"]["geometry_ok"], 16322)
