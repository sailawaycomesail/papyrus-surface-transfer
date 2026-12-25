"""Synthetic orientation, movement and seam checks. No external data."""

import json
from fractions import Fraction
from itertools import product
from unittest import TestCase

import numpy as np

from ray_guard import EPS, HALO, bounds, certified, guard


def plane(h=47, w=65):
    r, c = np.indices((h, w), dtype=float)
    p = np.stack([r, c, r * 0], -1)
    n = np.zeros_like(p)
    n[..., 2] = 1
    return p, n


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def exact_minimum(p, n, lo, hi):
    """Independent exact rational determinants at −1, 0, +1 and quadratic fit."""
    p, n = (np.vectorize(Fraction.from_float, otypes=[object])(a) for a in (p, n))
    lo, hi = Fraction(lo), Fraction(hi)

    def determinant(t, i, j, v):
        x = p + t * n
        a, b = x[1, j] - x[0, j], x[i, 1] - x[i, 0]
        return sum(a[k] * (b[k - 2] * v[k - 1] - b[k - 1] * v[k - 2]) for k in range(3))

    values = []
    for i, j, r, c in product((0, 1), repeat=4):
        left, center, right = [determinant(t, i, j, n[r, c]) for t in (-1, 0, 1)]
        a = (right + left) / 2 - center
        b = (right - left) / 2
        points = [lo, hi]
        if a > 0 and lo < -b / (2 * a) < hi:
            points.append(-b / (2 * a))
        values.extend(a * t**2 + b * t + center for t in points)
    return min(values)


class OrientationTests(TestCase):
    def test_affine_area_sign_and_degenerate_depth(self):
        p, n = plane(7, 9)
        p[..., :2] *= [2, 3]
        for lo, hi in [(-23, 8), (4, 4), (-1, -1), (0, 0)]:
            for sign in [-1, 1]:
                a, b = bounds(p, sign * n, lo, hi)
                self.assertEqual(a.shape, (6, 8))
                for v in (a, b):
                    self.assertTrue((v <= 6 * sign).all())
                    np.testing.assert_allclose(v, 6 * sign, atol=1e-12, rtol=0)

    def test_positive_endpoints_hide_interior_reversal(self):
        p, n = plane(2, 2)
        n[..., 0] = 0.5 - p[..., 0]
        n[..., 1] = 0.25 - 0.5 * p[..., 1]
        z = np.sqrt(1 - 0.5**2 - 0.25**2)
        n[..., 2] = z
        # det = z (1-d)(1-d/2), positive at both endpoints, least at 1.5.
        self.assertTrue(all(bounds(p, n, d, d)[0].item() > 0 for d in (0, 3)))
        a, b = bounds(p, n, 0, 3)
        self.assertAlmostEqual(a.item(), -0.125 * z, places=11)
        self.assertAlmostEqual(b.item(), z, places=11)
        _, ok, _ = guard(p, n, [3, 0], max_move=0)
        self.assertFalse(ok.item())

    def test_opposite_corner_pairs_and_surface_veto(self):
        p, n = plane(2, 2)
        a, b = 2 * p[..., 0] - 1, 2 * p[..., 1] - 1
        p[..., 2] = a * b / 2
        n = unit(np.stack([-b, -a, np.ones_like(a)], -1))
        # Each corner area points along its own unit ray. Opposite corners
        # have a negative dot product, which the sufficient test must catch.
        lo, base = bounds(p, n, 0, 0)
        self.assertAlmostEqual(base.item(), -1 / np.sqrt(3), places=11)
        self.assertTrue((lo <= base).all())
        self.assertFalse(guard(p, n, [-5, 5], max_move=15)[1].item())

    def test_exact_binary64_inputs_against_rational_polynomials(self):
        rng = np.random.default_rng(20261225)
        for i in range(18):
            p = rng.normal(size=(2, 2, 3)) + 2.0 ** (i % 6 * 7)
            n = unit(rng.normal(size=p.shape))
            lo, hi = sorted(rng.uniform(-9, 7, size=2).tolist())
            a, b = bounds(p, n, lo, hi)
            for result, interval in [(a, (lo, hi)), (b, (0, 0))]:
                ref = exact_minimum(p, n, *interval)
                self.assertLessEqual(Fraction.from_float(result.item()), ref)
                self.assertLess(float(ref) - result.item(), 1e-9)

    def test_random_mixed_interior_jacobians(self):
        rng = np.random.default_rng(632)
        p, n = plane(5, 8)
        p += rng.normal(0, 0.28, p.shape)
        n = unit(n + rng.normal(0, 0.4, p.shape))
        lower, _ = bounds(p, n, -11, 5)
        for r, c, t in rng.uniform(size=(81, 3)):
            x = p + (-11 + 16 * t) * n
            dr, dc = np.diff(x, axis=0), np.diff(x, axis=1)
            u = (1 - c) * dr[:, :-1] + c * dr[:, 1:]
            v = (1 - r) * dc[:-1] + r * dc[1:]
            row = (1 - c) * n[:, :-1] + c * n[:, 1:]
            w = (1 - r) * row[:-1] + r * row[1:]
            jac = np.linalg.det(np.stack([u, v, w], -1))
            self.assertTrue((lower <= jac).all())

    def test_strict_absolute_relative_and_original_margin(self):
        self.assertFalse(certified(EPS, 2 * EPS))
        self.assertFalse(certified(1.0, EPS))
        self.assertFalse(certified(1.0, 1.0, EPS))
        self.assertFalse(certified(0.1, 1.0))
        self.assertFalse(certified(0.15, 1.0, 2.0))
        self.assertFalse(certified(0.15, 2.0, 1.0))
        self.assertTrue(certified(0.21, 2.0, 1.0))


class GuardTests(TestCase):
    def test_already_safe_is_exact_identity_including_edges(self):
        p, n = plane()
        n[4, 5] = unit(np.array([0.01, 0, 1]))
        p.flags.writeable = n.flags.writeable = False
        u, ok, stats = guard(p, n, [9, -9, 1])
        self.assertTrue(ok.all())
        self.assertFalse(np.shares_memory(u, n))
        self.assertEqual(u.tobytes(), n.tobytes())
        self.assertEqual(stats["changed"], 0)
        self.assertEqual(stats["peak_move"], 0)
        json.dumps(stats, allow_nan=False)

    def test_taper_strict_locality_and_successful_repair(self):
        p, n = plane()
        n[..., 0] = 0.01 * np.sin(p[..., 0])
        n[24, 31, 0] = 0.117
        n = unit(n)
        orig = p.copy(), n.copy()
        lower, surface = bounds(p, n, -8, 8)
        bad = ~certified(lower, surface)
        self.assertTrue(bad.any())
        r, c = np.indices(bad.shape)
        vr, vc = np.indices(p.shape[:2])
        near = np.zeros_like(vr, bool)
        for i, j in zip(r[bad], c[bad], strict=True):
            for di, dj in product((0, 1), repeat=2):
                near |= (vr - i - di) ** 2 + (vc - j - dj) ** 2 < HALO**2
        u, ok, stats = guard(p, n, [-8, 8])
        np.testing.assert_array_equal(orig[0], p)
        np.testing.assert_array_equal(orig[1], n)
        np.testing.assert_array_equal(u[~near], n[~near])
        self.assertGreater(stats["changed"], 0)
        self.assertTrue(ok.all())
        self.assertLessEqual(stats["peak_move"], 1)
        np.testing.assert_allclose(np.linalg.norm(u, axis=-1), 1, atol=1e-14)
        np.testing.assert_array_equal(ok, certified(*bounds(p, u, -8, 8), surface))

    def test_impossible_margin_capped_and_rechecked(self):
        p, n = plane(17, 31)
        n[4, 8] = [0.5, 0, np.sqrt(0.75)]
        for cap in [0, 1e-13, 0.125, 1]:
            u, ok, s = guard(p, n, [-4, 1, 8], max_move=cap)
            self.assertFalse(ok.all())
            if cap:
                self.assertGreater(s["capped"], 0)
            else:
                np.testing.assert_array_equal(u, n)
            shift = np.linalg.norm(u - n, axis=-1) * 8
            self.assertLessEqual(shift.max(), cap)
            self.assertAlmostEqual(shift.max(), s["peak_move"])
            self.assertEqual(s["risk_after"], int((~ok).sum()))
            np.testing.assert_array_equal(
                ok, certified(*bounds(p, u, -4, 8), bounds(p, n, -4, 8)[1])
            )
            json.dumps(s, allow_nan=False)

    def test_degenerate_and_reversed_inputs_cannot_be_hidden(self):
        p, n = plane(6, 7)
        for xyz, normals in [(p * 0, n), (p, -n)]:
            _, ok, _ = guard(xyz, normals, [-3, 7])
            self.assertFalse(ok.any())
        n[3, 4, 2] = -1
        u, ok, _ = guard(p, n, [1, 2])
        self.assertFalse(ok[2:4, 3:5].any())
        self.assertTrue(np.isfinite(u).all())

    def test_exact_tiled_vertices_and_seam_quads_with_clipping(self):
        p, n = plane(82, 117)
        x, y = p[..., 0], p[..., 1]
        n[..., 0] = 0.009 * np.sin(x / 4)
        n[..., 1] = 0.012 * np.cos(y / 3)
        for i, j in [
            (0, 0),
            (20, 38),
            (27, 37),
            (28, 43),
            (53, 83),
            (62, 91),
            (81, 116),
        ]:
            n[i, j, :2] = [0.21, 0.29]
        n = unit(n)
        d = [-7, 8]
        whole, ok, stats = guard(p, n, d, max_move=0.8)
        self.assertGreater(stats["capped"], 0)
        vertices = np.full_like(whole, np.nan)
        mask = np.zeros_like(ok)
        for r, s in [(0, 27), (27, 53), (53, 81)]:
            for c, t in [(0, 37), (37, 83), (83, 116)]:
                i, j = max(0, r - HALO), max(0, c - HALO)
                view = np.s_[i : s + 1 + HALO, j : t + 1 + HALO]
                a, b, _ = guard(p[view], n[view], d, max_move=0.8)
                core = a[r - i : s - i + 1, c - j : t - j + 1]
                np.testing.assert_array_equal(core, whole[r : s + 1, c : t + 1])
                vertices[r : s + 1, c : t + 1] = core
                mask[r:s, c:t] = b[r - i : s - i, c - j : t - j]
        np.testing.assert_array_equal(vertices, whole)
        np.testing.assert_array_equal(mask, ok)

    def test_invalid_data_fails_closed(self):
        p, n = plane(3, 5)
        for x, v in [
            (p[:1], n[:1]),
            (p, n[:, :-1]),
            (p, n * 0),
            (p, n * 1.000001),
            (p + np.nan, n),
            (p, n + np.inf),
            (p.astype(complex), n),
            (np.ma.array(p, mask=False), n),
            (p[..., 0], n[..., 0]),
        ]:
            with self.assertRaises(ValueError):
                guard(x, v, [0, 1])
        for depths in ([], [0, np.nan], [np.inf], [[0, 1]], 0, ["3"]):
            with self.assertRaises(ValueError):
                guard(p, n, depths)
        for cap in (-1, np.inf, np.nan, True, [1]):
            with self.assertRaises(ValueError):
                guard(p, n, [0], max_move=cap)
        with self.assertRaises(ValueError):
            bounds(p, n, 1, -1)
        with self.assertRaises(ValueError):
            bounds(p * 1e200, n, -1, 1)
        with self.assertRaises(ValueError):
            certified([0, 1], [1])
