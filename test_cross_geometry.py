"""Offline XYZ conventions, spline normalization and complete-block coverage."""

import unittest

import numpy as np

from cross_geometry import Revision2
from cross_geometry_check import diagnostic


def example():
    # Affine A maps (x, y, z) to (2y+1, 2x+2, 2z+3).
    # The spline contributes (1-||p-origin||/2, normalized_x, 0).
    base = {
        "centre": [1.0, 2.0, 3.0],
        "scale": 2.0,
        "control_points": [[1, 2, 3], [3, 2, 3], [1, 4, 3], [1, 2, 5]],
        "weights": [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "affine": [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]],
    }
    inv = {
        **base,
        "weights": np.zeros((4, 3)).tolist(),
        "affine": [[2, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    }
    return {
        "schema_version": "1.3.0",
        "fixed_volume": "20250728140407-9.362um-test",
        "transformation_matrix": [[0, 2, 0, 1], [2, 0, 0, 2], [0, 0, 2, 3]],
        "deformation": {
            **base,
            "model": "thin-plate-spline",
            "kernel": "-r",
            "inverse": inv,
        },
    }


class CrossGeometryTests(unittest.TestCase):
    def test_normalized_forward_and_fitted_reverse(self):
        reg = Revision2(example(), batch=1)
        x = np.array([[[1, 2, 3], [7, 10, 3]]])
        np.testing.assert_allclose(reg(x), [[[6, 4, 9], [17, 19, 9]]])
        np.testing.assert_allclose(reg.inverse([5, 4, 9]), [3, 2, 4])
        self.assertEqual(reg(np.zeros((0, 3))).shape, (0, 3))

    def test_bad_inputs(self):
        reg = Revision2(example())
        for points in ([-1, -1, -1], [1, np.nan, 3], [1, 2], 1):
            with self.assertRaises(ValueError):
                reg(points)
        data = example()
        data["deformation"]["kernel"] = "+r"
        with self.assertRaises(ValueError):
            Revision2(data)

    def test_incomplete_control_blocks_are_excluded(self):
        y, x = np.mgrid[:8, :8]
        fine = np.stack([x, y, x + y], axis=-1)
        y, x = 4 * np.mgrid[:2, :2] + 1.5
        t2 = np.stack([x, y, x + y], axis=-1)
        fine[1, 2] = -1
        t2[1, 1] = -1
        result = diagnostic(fine, t2, lambda xyz: xyz)
        self.assertEqual(result["compared"], 2)
        self.assertEqual(result["t2_valid_without_complete_fine_block"], 1)
        self.assertEqual(result["t2_missing_with_complete_fine_block"], 1)
        self.assertEqual(result["difference_coarse_voxels_p50_p95_max"], [0, 0, 0])
