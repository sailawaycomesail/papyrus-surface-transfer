"""Offline geometry checks for XYZ order, masks, bounds, serialization and inversion."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from mesh import load_grid, project, remap, save_grid
from probes import interpolate, ncc
from surface_check import SIZE, surface_geometry


class GridChecks(unittest.TestCase):
    def test_transform_and_holes(self):
        p = np.array([[[1, 2, 3], [-1, -1, -1]], [[4, 5, 6], [7, 8, 9]]], np.float32)
        a = np.array([[0, -1, 0, 11], [1, 0, 0, 3], [0, 0, 1, -2]])
        q, stats = remap(p, a, [7, 15, 11])
        np.testing.assert_array_equal(q, [[[9, 4, 1], [-1] * 3], [[6, 7, 4], [-1] * 3]])
        self.assertEqual(stats["n_outside"], 1)
        self.assertEqual(stats["n_holes"], 1)
        self.assertEqual(stats["max_inverse_roundtrip_voxels"], 0.0)
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "example.tifxyz"
            save_grid(
                target,
                q,
                {"format": "tifxyz", "scale": [0.05, 0.05], "type": "seg"},
                stats,
            )
            actual, meta = load_grid(target)
            self.assertEqual(meta["bbox"], [[6, 4, 1], [9, 7, 4]])
            self.assertEqual(meta["scale"], [0.05, 0.05])
            self.assertEqual(meta["uuid"], "example")
            np.testing.assert_array_equal(q, actual)

    def test_source_bounds_and_nans(self):
        p = np.array([[[1, 2, 3], [1, 2, 8], [np.nan] * 3]], np.float32)
        q, info = remap(p, np.eye(3, 4), [12] * 3, [8] * 3)
        self.assertEqual(info["n_outside_source"], 1)
        self.assertEqual(info["n_outside_target_only"], 0)
        np.testing.assert_array_equal(q[0, 1:], -1)
        with self.assertRaises(ValueError):
            project(p, np.zeros((3, 4)))

    def test_native_trilinear_sampling(self):
        class RampVolume:
            def box(self, start, shape):
                indexes = [np.arange(s, s + n) for s, n in zip(start, shape)]
                z, y, x = np.meshgrid(*indexes, indexing="ij")
                return 100 * z + 10 * y + x

        points = np.array([[13.75, 8.25, 7.5], [10.5, 5.5, 8.5]])
        values = interpolate(RampVolume(), points)
        np.testing.assert_allclose(values, [846.25, 915.5])
        self.assertAlmostEqual(ncc(values, 5 * values + 1), 1)
        self.assertAlmostEqual(ncc(values, -values), -1)
        self.assertIsNone(ncc(values, np.ones_like(values)))

    def test_planar_surface_normals(self):
        rows, cols = np.mgrid[:7, :7]
        grid = np.stack([2 * cols, 3 * rows, np.full_like(cols, 10)], axis=-1)
        surface = surface_geometry(grid)
        self.assertEqual(surface.shape, (3, SIZE, SIZE, 3))
        np.testing.assert_allclose(
            surface[:, SIZE // 2, SIZE // 2], [[6, 9, 9], [6, 9, 10], [6, 9, 11]]
        )
        np.testing.assert_allclose(surface[1, -1, -1], [12, 18, 10])
        with self.assertRaises(ValueError):
            surface_geometry(np.zeros_like(grid))


if __name__ == "__main__":
    unittest.main()
