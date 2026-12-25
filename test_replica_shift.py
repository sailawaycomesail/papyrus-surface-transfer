"""Exhaustively compare the FFT to a direct loop on an asymmetric toy tile."""

import unittest

import numpy as np

from replica_shift import contrasts, ranks


class TestShift(unittest.TestCase):
    def test_each_offset(self):
        rng = np.random.default_rng(13)
        y = rng.integers(-1, 2, (11, 8))
        scores = rng.integers(0, 8, y.shape).astype(np.float32)
        z = contrasts(y, scores)
        self.assertAlmostEqual(z.mean(), 0, places=12)
        # Independent tie-aware ranks using a direct all-pairs comparison.
        a = scores.ravel()
        r = ((a[:, None] > a).mean(1) + 0.5 * (a[:, None] == a).mean(1)).reshape(
            scores.shape
        )
        np.testing.assert_allclose(r, ranks(scores), rtol=0, atol=1e-14)
        for offset in np.ndindex(y.shape):
            moved = np.roll(r, offset, axis=(0, 1))
            self.assertAlmostEqual(
                z[offset], moved[y == 1].mean() - moved[y == 0].mean(), places=12
            )

    def test_ignore_and_missing(self):
        z = np.ones((5, 5))
        with self.assertRaises(ValueError):
            contrasts(z, z)
        with self.assertRaises(ValueError):
            ranks(z * np.nan)
        y = z.copy()
        y[1, 3] = 0
        np.testing.assert_allclose(contrasts(y, z), 0, atol=1e-15)
