"""Depth planning and recovery tests, no network, CT or renderer required."""

from fractions import Fraction
from unittest import TestCase, main

import numpy as np

from bridge_depth import choose, plan, select


class Planning(TestCase):
    def test_0841(self):
        p = plan()
        self.assertEqual(p["num_slices"], 82)
        self.assertEqual(p["forward"], list(range(1, 82, 4)))
        self.assertEqual(p["reverse"], list(range(80, -1, -4)))
        self.assertLess(p["max_float_offset_error_um"], 0.00001)
        self.assertAlmostEqual(p["target_um"][10], 1.2015)
        self.assertAlmostEqual(p["slice_step"], 2.403 / 9.366)

    def test_minimal_against_finite_search(self):
        for first in range(-7, 8):
            for step in range(1, 7):
                for n in (2, 3, 5, 7):
                    p = plan(first, step, n, "1.9")
                    possible = []
                    for stride in range(1, 15):
                        start = Fraction(first * stride, step)
                        end = start + stride * (n - 1)
                        if (2 * start).denominator == 1:
                            possible.append(int(1 + 2 * max(abs(start), abs(end))))
                    self.assertEqual(p["num_slices"], min(possible))
                    self.assertEqual(
                        p["target_um"], [first + i * step for i in range(n)]
                    )
                    for i, (a, b) in enumerate(
                        zip(p["forward"], p["reverse"], strict=True)
                    ):
                        self.assertEqual(a + b, p["num_slices"] - 1)
                        self.assertAlmostEqual(
                            (a - b) * p["slice_step"] * 1.9 / 2, first + i * step
                        )

    def test_symmetric_and_shifted(self):
        self.assertEqual(plan("-2", "1", 5, "1")["num_slices"], 5)
        p = plan("-94.8395", "9.604", 21, "8.64")
        self.assertEqual(p["forward"], plan()["forward"])
        self.assertEqual(p["target_um"][10], 1.2005)

    def test_reject_unsafe_plans(self):
        for args in [
            (0, 0, 5, 2),
            (0, 1, True, 1),
            (0, 1, 5, 0),
            ("NaN", 1, 5, 1),
            (0, 1, 5000, 1),
            ("0.000017", "1", 21, 1),
            ("1e-200", 1, 7, 1),
        ]:
            with self.assertRaises(ValueError):
                plan(*args)


class Direction(TestCase):
    def setUp(self):
        self.p = plan()
        self.stack = np.random.default_rng(1919).integers(
            0, 256, (82, 24, 32), dtype=np.uint8
        )
        self.ref = self.stack[self.p["forward"]]

    def test_both_orders(self):
        for a, k in ((self.stack, "forward"), (self.stack[::-1], "reverse")):
            aligned, r = select(a, self.ref, self.p)
            self.assertEqual(r["direction"], k)
            np.testing.assert_array_equal(aligned, self.ref)
        self.assertFalse(
            np.array_equal(self.stack[::-1][self.p["forward"]][::-1], self.ref)
        )

    def test_missing_and_unrelated(self):
        self.assertIsNone(choose(self.ref, self.ref, self.ref)["direction"])
        self.assertIsNone(select(self.stack, np.zeros_like(self.ref), self.p)[0])
        self.assertIsNone(select(self.stack, np.roll(self.ref, 11, axis=2), self.p)[0])
        self.assertIsNone(
            select(self.stack, self.ref, self.p, np.zeros((24, 32), bool))[0]
        )
        with self.assertRaises(ValueError):
            select(self.stack[:-1], self.ref, self.p)
        with self.assertRaises(ValueError):
            select(self.stack, self.ref, self.p, np.ones((24, 31), bool))

    def test_spatial_rejection(self):
        a = np.broadcast_to(np.arange(21)[:, None, None], self.ref.shape)
        self.assertIsNone(choose(a, a, a[::-1])["direction"])
        x = a * 100 + self.ref.astype(float)
        self.assertIsNone(choose(x, a * 200 - x, x[::-1])["direction"])

    def test_masked_holes(self):
        mask = np.ones(self.ref.shape[1:], bool)
        mask[:3] = False
        v = self.stack.astype(float)
        v[:, ~mask] = np.nan
        with self.assertRaises(ValueError):
            select(v, self.ref, self.p)
        aligned, r = select(v, self.ref, self.p, mask)
        self.assertEqual(r["support"], 21 * 32)
        self.assertFalse(aligned[:, ~mask].any())
        np.testing.assert_array_equal(aligned[:, mask], self.ref[:, mask])


if __name__ == "__main__":
    main()
