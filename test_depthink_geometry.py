# SPDX-License-Identifier: MIT
"""Analytical and failure controls for depthink_geometry.geometry_reference."""

import unittest
from itertools import product

import numpy as np

from depthink_geometry import geometry_reference


class GeometryReference(unittest.TestCase):
    def setUp(self):
        z, y, x = np.indices((4, 5, 6))
        self.input = {
            "ct": (40 * z + 5 * y + x).astype(np.uint8),
            "ct_valid": np.ones((4, 5, 6), bool),
            "origin_zyx": np.array([20, 30, 40]),
            "xyz": np.array([[[41.5, 31.25, 21.0]]]),
            "normals": np.array([[[0.0, 0, 1]]]),
            "voxel_um": 1.5,
            "depth_um": np.array([-0.75, 0, 0.75]),
            "valid": np.ones((1, 1), bool),
        }

    def reference(self, **updates):
        return geometry_reference(**(self.input | updates))

    def test_signed_depth_in_micrometers_with_nonzero_zyx_origin(self):
        # The analytic values on the affine volume are 27.75, 47.75 and 67.75.
        result = self.reference()
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (3, 1, 1))
        self.assertEqual(result.ravel().tolist(), [28, 48, 68])

    def test_reverse_is_exact(self):
        expected = self.reference()[::-1]
        np.testing.assert_array_equal(
            self.reference(depth_um=[0.75, 0, -0.75]), expected
        )
        np.testing.assert_array_equal(
            self.reference(normals=-self.input["normals"]), expected
        )

    def test_round_half_to_even(self):
        result = self.reference(
            xyz=[[[41.5, 31, 21], [42.5, 31, 21]]],
            normals=[[[0, 0, 1], [0, 0, 1]]],
            valid=[[True, True]],
            depth_um=[0],
        )
        self.assertEqual(result.tolist(), [[[46, 48]]])

    def test_each_corner_required_even_at_integer_coordinates(self):
        for iz, iy, ix in product([1, 2], repeat=3):
            with self.subTest(corner=(iz, iy, ix)):
                mask = self.input["ct_valid"].copy()
                mask[iz, iy, ix] = False
                with self.assertRaisesRegex(ValueError, "Missing CT voxel"):
                    self.reference(ct_valid=mask, xyz=[[[41, 31, 21]]], depth_um=[0])

    def test_missing_only_on_final_depth_is_fatal(self):
        self.input["ct_valid"][2, 2, 2] = False
        self.reference(depth_um=[-0.75])
        with self.assertRaisesRegex(ValueError, "Missing CT voxel"):
            self.reference()

    def test_unused_and_zero_voxels_are_distinct(self):
        self.input["ct_valid"][3, 4, 5] = False
        self.assertEqual(self.reference().ravel().tolist(), [28, 48, 68])
        self.assertTrue((self.reference(ct=np.zeros_like(self.input["ct"])) == 0).all())

    def test_explicit_ray_hole_is_zero_and_inputs_are_unchanged(self):
        self.input.update(
            xyz=np.array([[[41.5, 31.25, 21], [np.nan] * 3]]),
            normals=np.array([[[0.0, 0.0, 1.0], [np.nan] * 3]]),
            valid=np.array([[True, False]]),
        )

        arrays = {
            k: v.copy() for k, v in self.input.items() if isinstance(v, np.ndarray)
        }
        for k in arrays:
            self.input[k].setflags(write=False)
        self.assertEqual(self.reference().tolist(), [[[28, 0]], [[48, 0]], [[68, 0]]])
        for k, v in arrays.items():
            np.testing.assert_array_equal(self.input[k], v)
        with self.assertRaises(ValueError):
            self.reference(valid=[[True, True]])

    def test_outside_or_on_last_face_refused(self):
        for point in [[39.99, 31, 21], [45, 31, 21], [41, 34, 21], [41, 31, 23]]:
            with self.subTest(point=point), self.assertRaises(ValueError):
                self.reference(xyz=[[point]], depth_um=[0])

    def test_invalid_masks_and_dtype(self):
        bad = (
            {"ct": self.input["ct"].astype(np.uint16)},
            {"ct": np.zeros((3, 3), np.uint8)},
            {"ct": np.ma.array(self.input["ct"], mask=True)},
            {"ct_valid": self.input["ct_valid"].astype(np.uint8)},
            {"ct_valid": np.ones((1, 1, 1), bool)},
            {"valid": [[1]]},
            {"valid": [[False]]},
            {"valid": [True]},
            {"valid": np.ones((3, 1, 1), bool)},
            {"valid": np.ones((1, 2), bool)},
        )
        for update in bad:
            with self.subTest(key=next(iter(update))), self.assertRaises(ValueError):
                self.reference(**update)

    def test_invalid_coordinates_and_sampling(self):
        invalid = {
            "origin_zyx": [
                [20, 30],
                [-1, 30, 40],
                [20.0, 30.0, 40.0],
                [2**31 + 1, 30, 40],
            ],
            "xyz": [
                [[[-1, 31, 21]]],
                [[[np.inf, 31, 21]]],
                [[[41, 31]]],
                [[["41", "31", "21"]]],
            ],
            "normals": [
                [[[0, 0, 2]]],
                [[[0, 0, 0]]],
                [[[0, np.nan, 1]]],
                [[[0, 0, 1j]]],
            ],
            "voxel_um": [np.nan, np.inf, -1, 0, True, [1.5]],
            "depth_um": [[], 0, [np.inf], [np.nan], [[0]], [0j]],
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.reference(**{key: value})


if __name__ == "__main__":
    unittest.main()
