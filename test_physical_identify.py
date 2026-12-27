# SPDX-License-Identifier: MIT
"""Synthetic, offline checks of signed layer order, coverage and refusal rules."""

import json
import unittest

import numpy as np
from physical_identify import default_schedules, identify


class IdentifyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(49)
        self.volume = rng.integers(0, 256, (31, 27, 29), dtype=np.uint8)
        self.origin = [103, 208, 320]
        y, x = np.mgrid[1:18, 2:19]
        self.xyz = (
            np.stack([x, y, np.full_like(x, 14)], axis=-1).astype(float)
            + self.origin[::-1]
        )
        self.normals = np.zeros_like(self.xyz)
        self.normals[..., 2] = 1
        self.stack = self.volume[4:25, 1:18, 2:19].copy()
        self.opts = {
            "ct": self.volume,
            "origin_zyx": self.origin,
            "xyz": self.xyz,
            "normals": self.normals,
            "stack": self.stack,
            "voxel_um": 9.362,
        }

    def run_case(self, **kw):
        result = identify(**(self.opts | kw))
        json.dumps(result, allow_nan=False)
        if result["status"].startswith("refused"):
            self.assertIsNone(result["selected"])
            self.assertIsNone(result["depth_um"])
        return result

    def test_exact_zero_depth(self):
        a = self.run_case()
        self.assertEqual(a["selected"], "+0.0000_+9.362")
        self.assertEqual(a["status"], "exact_on_footprint")
        self.assertEqual(a["samples"], 525)
        self.assertEqual(a["outside_stencil"], self.stack.size - 525)
        self.assertEqual(a["available"], self.stack.size)
        self.assertIsNone(a["first_difference_krc"])
        self.assertEqual(a["depth_um"][10], 0)
        self.assertEqual(a["ranking"][0]["mae"], 0)

    def test_direction(self):
        result = self.run_case(stack=self.stack[::-1])
        self.assertEqual(result["selected"], "+0.0000_-9.362")
        self.assertEqual(
            self.run_case(normals=-self.normals)["selected"], result["selected"]
        )

    def test_nonzero_center(self):
        h = np.arange(-10, 11)
        z = 14 + (1.1995 + 9.596 * h) / 9.362
        k = np.floor(z).astype(int)
        f = (z - k)[:, None, None]
        cube = self.volume[:, 1:18, 2:19]
        sample = (1 - f) * cube[k] + f * cube[k + 1]
        stack = np.rint(sample.astype(np.float32)).astype(np.uint8)
        self.assertEqual(self.run_case(stack=stack)["selected"], "+1.1995_+9.596")
        self.assertEqual(self.run_case(stack=stack[::-1])["selected"], "+1.1995_-9.596")
        self.assertEqual(
            self.run_case(stack=stack, normals=-self.normals)["selected"],
            "-1.1995_-9.596",
        )

    def test_custom_schedule(self):
        # Deliberately nonuniform, nonmonotone depth indices on another voxel size.
        ids = np.array([9, 0, 1, 4, 7, 15, 19, 17, 14, 10, 12, 8, 6, 3, 16])
        z = (ids - 10) * 4.5
        out = self.run_case(
            stack=self.stack[ids], voxel_um=4.5, schedules={"a": z, "b": -z}
        )
        self.assertEqual(out["selected"], "a")
        self.assertEqual(out["depth_um"], z.tolist())
        self.assertEqual(out["different"], 0)

    def test_masked_missing_ignored(self):
        mask = np.ones_like(self.stack, bool)
        mask[:, 0, :] = False
        self.stack[:, 0, :] ^= 0xFF
        a = self.run_case(valid=mask)
        self.assertEqual(a["different"], 0)
        self.assertEqual(a["available"], self.stack.size - 21 * 17)
        self.assertEqual(a["source_valid"], int(mask.sum()))
        self.assertEqual(a["uncovered"], 0)

    def test_external_voxels_unavailable(self):
        # Remove the last two CT planes actually needed by this stack.
        self.stack[-2:] ^= 0xFF
        a = self.run_case(ct=self.volume[:24])
        self.assertEqual(a["planes"], 17)
        self.assertEqual(a["uncovered"], 2 * 17 * 17)
        self.assertEqual(a["available"], 19 * 17 * 17)
        self.assertEqual(a["status"], "exact_on_footprint")

    def test_nan_is_a_hole(self):
        self.xyz[0, 0] = np.nan
        self.normals[0, 1] = np.nan
        a = self.run_case()
        self.assertEqual(a["uncovered"], 42)
        self.assertEqual(a["different"], 0)

    def test_insufficient_depth_coverage(self):
        mask = np.ones_like(self.stack, bool)
        mask[10:] = False
        a = self.run_case(valid=mask)
        self.assertEqual(a["status"], "refused_sparse")
        self.assertEqual(a["samples"], 250)

    def test_insufficient_spatial_coverage(self):
        mask = np.zeros_like(self.stack, bool)
        mask[:, 8, 8] = True
        a = self.run_case(valid=mask)
        self.assertEqual(a["status"], "refused_sparse")
        self.assertEqual(a["samples"], 21)

    def test_equivalent_hypotheses(self):
        depth = default_schedules()["+0.0000_+9.362"]
        a = self.run_case(schedules={"aa": depth, "ab": depth})
        self.assertEqual(a["status"], "refused_ambiguous")
        self.assertEqual(a["gap"], 0)

    def test_flat_data(self):
        self.volume.fill(0)
        self.stack.fill(0)
        a = self.run_case()
        self.assertEqual(a["samples"], 525)
        self.assertEqual(a["status"], "refused_ambiguous")

    def test_wrong_origin(self):
        self.assertEqual(
            self.run_case(origin_zyx=[103, 208, 321])["status"], "refused_residual"
        )
        self.assertEqual(
            self.run_case(origin_zyx=[999, 999, 999])["status"], "refused_sparse"
        )

    def test_single_byte(self):
        self.stack[4, 3, 12] ^= 5
        a = self.run_case()
        self.assertEqual(a["status"], "identified_mismatch")
        self.assertEqual(a["different"], 1)
        self.assertEqual(a["outside_stencil_different"], 1)
        self.assertEqual(a["first_difference_krc"], [4, 3, 12])

    def test_stencil_outlier(self):
        self.stack[4, 8, 8] ^= 5
        a = self.run_case()
        self.assertEqual(a["status"], "identified_mismatch")
        self.assertEqual(a["different"], 1)
        self.assertEqual(a["outside_stencil_different"], 0)

    def test_misleading_stencil(self):
        # In the 17×17 grid the stencil rows and columns are 2,5,8,11,14.
        self.stack[:, 0, :] ^= 0xFF
        a = self.run_case()
        self.assertEqual(a["ranking"][0]["mae"], 0)
        self.assertEqual(a["status"], "refused_replay")
        self.assertEqual(a["different"], 21 * 17)

    def test_stencil_only(self):
        mask = np.zeros_like(self.stack, bool)
        mask[:, 2:15:3, 2:15:3] = True
        a = self.run_case(valid=mask)
        self.assertEqual(a["status"], "refused_replay")
        self.assertEqual(a["outside_stencil"], 0)
        self.assertIsNone(a["outside_stencil_mae"])

    def test_bad_schedules(self):
        z = np.arange(21)
        for choice in (
            [],
            {},
            {"a": z},
            {"a": z, "": z},
            {"a": z, 2: z},
            {"a": z, "b": z[:10]},
            {"a": z, "b": np.full(21, np.nan)},
            {"a": z, "b": z.astype(complex)},
        ):
            with self.subTest(choice=str(choice)), self.assertRaises(ValueError):
                self.run_case(schedules=choice)

    def test_bad_inputs(self):
        for changes in (
            {"stack": self.stack.astype(float)},
            {"stack": self.stack[0]},
            {"xyz": self.xyz[0]},
            {"normals": self.normals[:4]},
            {"origin_zyx": None},
            {"valid": self.stack},
            {"valid": np.ones((1,), bool)},
            {"voxel_um": 0.0},
            {"normals": self.normals * 2},
        ):
            with self.subTest(key=next(iter(changes))), self.assertRaises(ValueError):
                self.run_case(**changes)


if __name__ == "__main__":
    unittest.main()
