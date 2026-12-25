"""Independent exact arithmetic and numerical witnesses for the local ray check."""

import unittest
from fractions import Fraction
from functools import partial
from itertools import permutations, product

import numpy as np

import ray_check
import ray_guard


def _rational(p, n, depths):
    """One quadrilateral. Work in exact fractions at every stage."""

    def point(row, col, depth):
        return [
            Fraction(int(x)) + depth * Fraction(int(y))
            for x, y in zip(p[row, col], n[row, col], strict=True)
        ]

    def det(row, col, k, l, depth):
        def sub(a, b):
            return [v - w for v, w in zip(a, b, strict=True)]

        vectors = [
            sub(point(1, col, depth), point(0, col, depth)),
            sub(point(row, 1, depth), point(row, 0, depth)),
            point(k, l, 1),
        ]
        vectors[-1] = sub(vectors[-1], point(k, l, 0))
        total = Fraction(0)
        for i, j, h in permutations(range(3)):
            sign = 1 if (i + 1) % 3 == j else -1
            total += sign * vectors[0][i] * vectors[1][j] * vectors[2][h]
        return total

    lower, middle, actual = [], [], []
    sampled = False
    for row, col, k, l in product(range(2), repeat=4):
        f = partial(det, row, col, k, l)

        value = f(0)
        a, b = (f(1) + f(-1)) / 2 - value, (f(1) - f(-1)) / 2
        trial = [f(z) for z in depths]
        own = (row, col) == (k, l)
        if own and min(trial) <= 0:
            sampled = True
        if a > 0 and min(depths) < -b / (2 * a) < max(depths):
            trial.append(f(-b / (2 * a)))
        lower.append(min(trial))
        middle.append(value)
        if own:
            actual.append(min(trial))
    return float(min(lower)), float(min(middle)), float(min(actual)), sampled


def _saddle():
    r, c = np.indices((2, 2), dtype=float) - 0.5
    p = np.stack([r, c, 2 * r * c], axis=-1)
    n = np.stack([-2 * c, -2 * r, np.ones_like(r)], axis=-1) / np.sqrt(3)
    return p, n


class RayCheck(unittest.TestCase):
    def test_exact_fractions(self):
        rng = np.random.default_rng(499)
        p, n = rng.integers(-7, 8, size=(2, 4, 5, 3))
        depths = [Fraction(z, 4) for z in (5, 1, -11, 17, 3, 5)]
        d = list(map(float, depths))
        got = ray_check.audit(p, n, d)
        for r, c in np.ndindex(got.minimum.shape):
            box = np.s_[r : r + 2, c : c + 2]
            want = _rational(p[box], n[box], depths)
            np.testing.assert_allclose(
                [v[r, c] for v in got[:3]], want[:3], atol=1e-10, rtol=1e-13
            )
            self.assertEqual(got.sampled[r, c], want[3])
        low, count = ray_check.corners(p, n, d)
        self.assertEqual(count, int(got.sampled.sum()))
        np.testing.assert_array_equal(low, got.minimum)
        for v, w in zip(ray_check.bounds(p, n, d), got[:2], strict=True):
            np.testing.assert_array_equal(v, w)

    def test_continuous_reversal_between_positive_samples(self):
        # J = (3/8 - t)(1/2 - t) / sqrt(2) at every location.
        r, c = np.indices((2, 2), dtype=float)
        p = np.stack([0.375 * r, 0.5 * c, np.ones_like(r)], axis=-1)
        n = np.stack([0.5 - r, 0.5 - c, np.full_like(r, 1 / np.sqrt(2))], axis=-1)
        floor = -1 / (256 * np.sqrt(2))
        low, count = ray_check.corners(p, n, [1, 0])
        self.assertAlmostEqual(low.item(), floor)
        self.assertEqual(count, 0)
        self.assertEqual(ray_check.corners(p, n, [0, 0.375, 0.5, 0.375, 1])[1], 1)
        self.assertEqual(ray_check.corners(p, n, [0, 0.40625, 0.4375, 1])[1], 1)
        self.assertAlmostEqual(ray_check.corners(p, n, [0.375])[0].item(), 0)
        self.assertEqual(ray_check.corners(p, n, [0.375])[1], 1)
        actual, _ = ray_guard.bounds(p, n, 0, 1)
        self.assertLessEqual(actual.item(), floor)
        self.assertAlmostEqual(actual.item(), floor)

    def test_failed_sufficient_test_without_corner_reversal(self):
        p, n = _saddle()
        q = ray_check.audit(p, n, [0])
        self.assertAlmostEqual(q.lower.item(), -1 / np.sqrt(3))
        self.assertAlmostEqual(q.minimum.item(), np.sqrt(3))
        self.assertFalse(q.sampled.any())
        lo, base = ray_guard.bounds(p, n, 0, 0)
        self.assertFalse(ray_guard.certified(lo, base).any())
        # At the center, the actual determinant is positive as well.
        center = np.stack(
            [
                p[1].mean(0) - p[0].mean(0),
                p[:, 1].mean(0) - p[:, 0].mean(0),
                n.mean((0, 1)),
            ]
        )
        self.assertAlmostEqual(np.linalg.det(center), 1 / np.sqrt(3))

    def test_sign_and_multiplicity(self):
        r, c = np.indices((4, 6))
        p = np.stack([r, c, r * 0], axis=-1)
        n = np.broadcast_to([0.0, 0.0, 1.0], p.shape)
        for sign in (-1, 0, 1):
            q = ray_check.audit(p, sign * n, [-3, 7, 7, 8])
            np.testing.assert_array_equal(q.minimum, np.full((3, 5), sign))
            self.assertEqual(int(q.sampled.sum()), 0 if sign == 1 else 15)
        self.assertEqual(
            ray_check.corners(p.swapaxes(0, 1), n.swapaxes(0, 1), [0])[1], 15
        )

    def test_against_guard_and_interior_determinants(self):
        rng = np.random.default_rng(1793)
        p, n = rng.normal(size=(2, 8, 9, 3))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        for depths in ([-12.5, 7.25], [1.2, 4.7], [0], [-11, -10]):
            q = ray_check.audit(p, n, depths)
            lower, surface = ray_guard.bounds(p, n, min(depths), max(depths))
            for u, v in [(lower, q.lower), (surface, q.surface)]:
                self.assertTrue((u <= v).all())
                np.testing.assert_allclose(u, v, atol=6e-11, rtol=0)
            self.assertTrue((q.lower <= q.minimum).all())
            for r, c, h in rng.random((12, 3)):
                t = min(depths) + h * (max(depths) - min(depths))
                f = p + t * n
                dr = (1 - c) * np.diff(f[:, :-1], axis=0) + c * np.diff(
                    f[:, 1:], axis=0
                )
                dc = (1 - r) * np.diff(f[:-1], axis=1) + r * np.diff(f[1:], axis=1)
                dt = (1 - r) * ((1 - c) * n[:-1, :-1] + c * n[:-1, 1:]) + r * (
                    (1 - c) * n[1:, :-1] + c * n[1:, 1:]
                )
                actual = np.linalg.det(np.stack([dr, dc, dt], axis=-1))
                self.assertTrue((q.lower <= actual + 1e-11).all())

    def test_exterior_vetoes(self):
        from ray_verify import masks

        # Four quads just outside the exported surface veto its four corners.
        flags = np.ones((147, 147), dtype=bool)
        for r, c in product((9, 137), repeat=2):
            flags[r, c] = False
        accepted, valid = masks(flags)
        self.assertTrue(accepted.all())
        expected = np.ones((128, 128), dtype=bool)
        expected[::127, ::127] = False
        np.testing.assert_array_equal(valid, expected)

    def test_taper_and_chord(self):
        from ray_verify import blur, correction

        rng = np.random.default_rng(913)
        # Noisy directions with a consistent axial component force chord clipping.
        n = rng.normal(size=(23, 29, 3))
        n[..., 2] = 3
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        rows, cols = np.indices(n.shape[:2])
        p = np.stack([rows, cols, rows * 0], axis=-1)
        lo, base = ray_guard.bounds(p, n, -7, 11)
        proposed, _, receipt = ray_guard.guard(p, n, [-7, 11])
        self.assertGreater(receipt["capped"], 0)
        other = correction(n, blur(n), ray_guard.certified(lo, base), 11)
        np.testing.assert_allclose(proposed, other, rtol=0, atol=1e-12)

    def test_reject_missing_or_incomplete_geometry(self):
        p, n = _saddle()
        for x, y, d in [
            (p[:1], n[:1], [0]),
            (p, n[:1], [0]),
            (p, n, []),
            (p, n, [np.nan]),
            (p, n, [[0]]),
            (p, np.inf * n, [0]),
            (p, n.astype(complex), [0]),
            (np.ma.array(p, mask=True), n, [0]),
        ]:
            with self.assertRaises(ValueError):
                ray_check.audit(x, y, d)


if __name__ == "__main__":
    unittest.main()
