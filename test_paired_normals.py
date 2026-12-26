# SPDX-License-Identifier: MIT
"""Planes, refusals and an independent all-samples check on the ten archived sites."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import paired_normals as m
from field_return import require
from scipy.ndimage import map_coordinates


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def normalize(g):
    return g / np.sqrt((g * g).sum(-1, keepdims=True))


def interp(g, uv):
    return np.column_stack(
        [
            map_coordinates(
                c, uv.T, order=1, prefilter=False, mode="constant", cval=np.nan
            )
            for c in g.transpose(2, 0, 1)
        ]
    )


def independent(g, r):
    rc = interp(g, r)
    n = normalize(np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)))
    n = normalize(interp(n, r))
    return rc, n


def exact(p, n, opposite):
    # Eliminate the column coordinate with a scalar triple product in 3D.
    hits = np.zeros((len(n), 3))
    count = np.zeros(len(n), int)
    for r, c in np.ndindex(4, 4):
        corner = opposite[r, c]
        a = corner - p
        b = opposite[r + 1, c] - corner
        d = opposite[r, c + 1] - corner
        e = opposite[r + 1, c + 1] - corner - b - d
        a2 = n @ np.cross(b, e)
        a1 = dot(n, np.cross(a, e) + np.cross(b, d))
        a0 = dot(n, np.cross(a, d))
        require((np.abs(a1) > 1.0e-9).all(), "Degenerate quadratic")
        disc = a1**2 - 4 * a2 * a0
        ok = disc >= 0
        t = -0.5 * (a1 + np.copysign(np.sqrt(np.maximum(0, disc)), a1))
        for u in [a0 / t, np.divide(t, a2, out=np.full_like(t, -1), where=a2 != 0)]:
            i = np.flatnonzero(ok & (u >= 0) & ((u < 1) | ((r == 3) & (u == 1))))
            if not len(i):
                continue
            U = u[i, None]
            v = d + U * e
            w = a[i] + b * U
            nv = np.cross(n[i], v)
            require((dot(nv, nv) > 1e-12).all(), "Parallel ray and edge")
            V = -dot(np.cross(n[i], w), nv) / dot(nv, nv)
            distance = dot(w + V[:, None] * v, n[i])
            good = (
                (V >= 0) & ((V < 1) | ((c == 3) & (V == 1))) & (abs(distance) <= 10.0)
            )
            ii = i[good]
            hits[ii] = np.column_stack([u[ii] + r, V[good] + c, distance[good]])
            count[ii] += 1
    require((count == 1).all(), "Expected exactly one local line intersection")
    return hits


def trilinear(ct, origin, xyz):
    zyx = (xyz - origin)[:, ::-1]
    index = np.floor(zyx).astype(int)
    frac = zyx - index
    total = np.zeros(len(xyz))
    require((index >= 0).all() and (index + 1 < ct.shape).all(), "Outside native CT")
    for corner in np.ndindex(2, 2, 2):
        total += ct[tuple((index + corner).T)] * np.prod(
            np.where(np.array(corner), frac, 1 - frac), axis=1
        )
    return total


class NormalLines(unittest.TestCase):
    def test_tilt_and_refusals(self):
        a, b = np.indices((5, 5))
        g = np.stack((20.0 * b, 22.0 * a, 1.7 * a + 2.1 * b), axis=2)
        r = m.raster()
        dr = g[2, 2] - g[1, 2]
        dc = g[2, 2] - g[2, 1]
        n = normalize(np.cross(dc, dr))
        for shift, dist in [
            (np.zeros(3), 0.0),
            (0.12 * dr, 0.0),
            (1.6 * n, 1.6),
            (0.2 * dc - 2.25 * n, -2.25),
        ]:
            _, _, _, t, _, ok, res = m.solve(g, g + shift, r)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(t, dist, atol=1e-12, rtol=0)
            self.assertLess(res.max(), 1e-11)
        for opposed in [g + 0.51 * dc, g + 10.1 * n, np.zeros_like(g)]:
            self.assertFalse(m.solve(g, opposed, r)[5].any())

    def test_duplicate_crossing(self):
        # A folded grid crosses the same vertical line four times.
        i, j = np.indices((5, 5))
        g = np.stack((j, i % 2, i), axis=2).astype(float)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            exact(np.array([[0.25, 0.75, 1.0]]), np.array([[0.0, 0.0, 1.0]]), g)

    def test_stencil(self):
        data = np.arange(24, dtype="u1").reshape(2, 3, 4)
        base = np.array([40, 25, 3])
        values, ok = m.probe(
            data,
            base,
            base + np.array([[0.5, 0.25, 0.5], [3.0, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
        )
        np.testing.assert_array_equal(ok, [True, False, False])
        self.assertEqual(values[0], 7.5)

    def test_separation_and_ties(self):
        pos = np.array([[0, 0], [5, 5], [6, 0], [6, 7], [12, 6]])
        shift = np.array([1.0, 1.0, 0.75, 1.25, 1.0])
        self.assertIsNone(m.choose(pos, shift, [0], np.array([1])))
        self.assertEqual(m.choose(pos, shift, [0, 4], np.array([1, 2, 3])), (0.0, 4, 1))
        self.assertEqual(m.choose(pos, shift, [0, 4], np.array([2, 3])), (0.25, 0, 2))

    def test_no_network_fallback(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            m.load(Path(tmp))

    def test_real_replay(self):
        crops, blocks = m.load()
        report, values = m.replay(crops, blocks)
        self.assertEqual(len(blocks), 3236)
        self.assertEqual(len(report["study"]), 5)
        self.assertEqual(len(values), 20)
        expected = report["medians"]
        self.assertEqual(
            [expected[k]["larger_mean_difference"] for k in m.GROUPS], [2, 0]
        )
        total = 0
        for study in report["study"]:
            s = study["segment"]
            gg = m.grids(s)
            for group in m.GROUPS:
                r, c = study[group]["rc"]
                g = gg[:, r - 2 : r + 3, c - 2 : c + 3]
                vol, origin = crops[s + "_" + group]
                for j, method in enumerate(("axial", "profile")):
                    scores = values[s + "_" + group + "_" + method]
                    self.assertEqual(scores.shape, (6400, 18))
                    self.assertTrue((scores[:, 14] == 1).all())
                    ij = (np.indices((80, 80)).reshape(2, -1).T + 0.5) / 40 + 1
                    p, n = independent(g[j], ij)
                    hits = exact(p, n, g[1 - j])
                    opp = interp(g[1 - j], hits[:, :2])
                    alt = interp(g[1 - j], ij)
                    self.assertLess(np.abs(hits[:, :2] - ij).max(), 0.5)
                    np.testing.assert_allclose(
                        p + hits[:, 2, None] * n, opp, rtol=0, atol=1e-8
                    )
                    geom = np.column_stack((ij, p, opp, n, hits[:, 2], hits[:, :2]))
                    np.testing.assert_allclose(geom, scores[:, :14], rtol=0, atol=1e-8)
                    gray = np.column_stack(
                        [trilinear(vol, origin, xyz) for xyz in (p, alt, opp)]
                    )
                    np.testing.assert_allclose(gray, scores[:, 15:], rtol=0, atol=1e-7)
                    total += len(gray)
        self.assertEqual(total, 128000)


if __name__ == "__main__":
    unittest.main()
