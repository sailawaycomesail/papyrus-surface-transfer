# SPDX-License-Identifier: MIT
"""Synthetic fixtures for the PHerc0343P sampling check. No CT or project needed."""

import json
import unittest

import numpy as np
import support_plan as sp

ORIGIN = (900, 360, 286)
SHAPE = (64, 84, 80)


def plane(z):
    row, col = np.indices((5, 5))
    return np.stack(
        (10 + 13 * col, 20 + 10 * row, np.full_like(row, z, dtype="f4")), axis=-1
    ).astype("f4")


def blocks(origin, shape):
    start = np.asarray(origin)[::-1]
    last = start + shape - 1
    return np.stack((start // sp.BLOCK, last // sp.BLOCK))


class RayTests(unittest.TestCase):
    def test_flat_phase_and_orientation(self):
        g = plane(32)
        xyz = sp.coordinates(g)
        self.assertEqual(xyz.shape, (5, 312, 312, 3))
        self.assertEqual(xyz.dtype, np.dtype("float64"))
        self.assertEqual(sp.PHASE, 0.5338592529296875)
        q = (np.arange(312) + 0.5338592529296875) * float(np.float32(2.215 / 172.8))
        np.testing.assert_allclose(xyz[2, 0, :, 0], 10 + 13 * q, rtol=0, atol=1e-12)
        np.testing.assert_allclose(xyz[2, :, 0, 1], 20 + 10 * q, rtol=0, atol=1e-12)
        for i, d in enumerate([-51.84, -25.92, 0, 25.92, 51.84]):
            np.testing.assert_allclose(
                xyz[i, ..., 2], 32 + d / 2.215, rtol=0, atol=1e-12
            )
        # Reverse the row tangent alone. This reverses the physical depth sign.
        np.testing.assert_allclose(sp.coordinates(g[::-1])[0, ..., 2], xyz[4, ..., 2])

    def test_oblique_row_gradient(self):
        # u = (13,0,0), v = (0,10,5) so the unit normal is (0,-1,2)/sqrt(5).
        g = plane(18)
        g[..., 2] += np.arange(5)[:, None] * 5
        points = sp.coordinates(g)
        offset = np.array([0, -1, 2]) * (51.84 / 2.215 / np.sqrt(5))
        np.testing.assert_allclose(
            points[4] - points[2], np.broadcast_to(offset, points[2].shape), atol=1e-12
        )
        outside = sp.mask(g, SHAPE)
        self.assertEqual(outside.dtype, np.dtype("bool"))
        self.assertEqual(outside.shape, (5, 312, 312))
        self.assertTrue(outside[0].any())
        self.assertFalse(outside[0].all())
        self.assertFalse(outside[1:].any())
        np.testing.assert_array_equal(outside[0], points[0, ..., 2] < 0)

    def test_edge_stencil_and_reserve(self):
        # The first voxel is an ordinary sample. The 0.001 safety reserve
        # is a separate policy from the physical support test.
        edge = plane(24)
        a = sp.plan(edge, edge, ORIGIN, SHAPE)
        self.assertEqual(a["status"], "unchanged")
        self.assertAlmostEqual(a["result"]["base"]["minimum"], 24 - 51.84 / 2.215)
        self.assertEqual(a["result"]["base"]["near"], 0)
        near = plane(51.84 / 2.215 + 0.0005)
        b = sp.plan(edge, near, ORIGIN, SHAPE)
        self.assertEqual(b["original"]["edited"]["outside"], 0)
        self.assertEqual(b["original"]["edited"]["near_by_depth"], [312**2, 0, 0, 0, 0])
        self.assertEqual(b["status"], "extended")
        self.assertEqual(b["result"]["edited"]["near"], 0)
        self.assertFalse(sp.mask(near, SHAPE).any())

    def test_bad_control_and_shape_inputs(self):
        g = plane(32)
        for value in [np.nan, np.inf, -1.0, 640.0]:
            corrupt = g.copy()
            corrupt[1, 1, 0] = value
            with self.assertRaises(ValueError):
                sp.coordinates(corrupt)
        for bad in [g[:, :-1], g.astype("f8"), np.ma.masked_array(g), np.zeros_like(g)]:
            with self.assertRaises(ValueError):
                sp.coordinates(bad)
        with self.assertRaisesRegex(ValueError, "Reversed"):
            sp.plan(g, g[::-1], ORIGIN, SHAPE)
        with self.assertRaisesRegex(ValueError, "outside"):
            sp.plan(g, plane(65), ORIGIN, SHAPE)
        for bad in (
            [0, 0],
            [0, -1, 0],
            [0, True, 0],
            [12.0, 3.0, 6.0],
            [2**64, 0, 0],
            [13100, 0, 0],
        ):
            with self.assertRaises(ValueError):
                sp.plan(g, g, bad, SHAPE)
        for bad in (
            [64, 0, 80],
            [641, 84, 80],
            [512, 512, 257],
            [np.bool_(True), 84, 80],
        ):
            with self.assertRaises(ValueError):
                sp.mask(g, bad)


class ExtensionTests(unittest.TestCase):
    def test_exact_whole_and_no_mutation(self):
        a, b = plane(32.5), plane(23)
        initial = a.copy(), b.copy()
        # Odd start cannot move down to 256 without changing tie-breaking.
        o = [900, 360, 287]
        q = sp.plan(a, b, o, SHAPE)
        self.assertEqual(q["strategy"], "whole")
        self.assertEqual(q["origin_xyz"], [900, 360, 257])
        self.assertEqual(q["shape_zyx"], [127, 84, 80])
        self.assertEqual(q["extra_ct_bytes"], (127 - 64) * 84 * 80)
        self.assertEqual(q["extra_source_chunks"], 0)
        self.assertEqual(
            q["original"]["edited"]["outside_by_depth"], [312**2, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            blocks(o, SHAPE), blocks(q["origin_xyz"], q["shape_zyx"])
        )
        for role, g, old in zip(("base", "edited"), (a, b), initial, strict=True):
            new = sp.rebase(g, o, q["origin_xyz"])
            self.assertEqual(new.dtype, np.dtype("float32"))
            np.testing.assert_array_equal(g, old)
            np.testing.assert_array_equal(
                new.astype(float) + q["origin_xyz"], g.astype(float) + o
            )
            np.testing.assert_array_equal(
                np.rint(new) + q["origin_xyz"], np.rint(g) + o
            )
            self.assertEqual(q["result"][role]["near"], 0)
        self.assertEqual(json.loads(json.dumps(q, allow_nan=False)), q)

    def test_base_also_matters(self):
        q = sp.plan(plane(40), plane(33), ORIGIN, SHAPE)
        self.assertEqual(
            q["original"]["base"]["outside_by_depth"], [0, 0, 0, 0, 312**2]
        )
        self.assertEqual(q["original"]["edited"]["outside"], 0)
        self.assertEqual(q["status"], "extended")
        self.assertEqual(q["result"]["base"]["outside"], 0)

    def test_insufficient_source_and_volume_edge(self):
        q = sp.plan(plane(32), plane(40), [900, 360, 320], SHAPE)
        self.assertEqual(q["status"], "blocked")
        self.assertIsNone(q["result"])
        self.assertEqual(q["extra_ct_bytes"], 0)
        self.assertIn("source blocks", q["reason"])
        q = sp.plan(plane(31), plane(31), [900, 360, 20657], [55, 84, 80])
        self.assertEqual(q["status"], "extended")
        self.assertEqual(q["origin_xyz"][2] + q["shape_zyx"][0], 20714)

    def test_caps_and_minimal_fallback(self):
        q = sp.plan(plane(24), plane(23), ORIGIN, [632, 84, 80])
        self.assertEqual(q["strategy"], "minimal")
        self.assertEqual(q["shape_zyx"], [634, 84, 80])
        self.assertEqual(q["origin_xyz"], [900, 360, 284])
        q = sp.plan(plane(24), plane(23), ORIGIN, [512, 512, 256])
        self.assertEqual(q["status"], "blocked")
        self.assertIn("64 MiB", q["reason"])

    def test_float32_refusal_and_narrower_fallback(self):
        with self.assertRaisesRegex(ValueError, "parity"):
            sp.rebase(plane(31.5), ORIGIN, [900, 360, 285])
        # One-ULP steps survive translation by two at 23, but not at 31.
        # A whole block moves both past a power-of-two boundary.
        good = plane(np.nextafter(np.float32(23), np.float32(24)))
        q = sp.plan(plane(31.5), good, ORIGIN, SHAPE)
        self.assertEqual(q["strategy"], "minimal")
        self.assertEqual(q["extra_ct_bytes"], 2 * 84 * 80)
        bad = plane(np.nextafter(np.float32(31), np.float32(32)))
        q = sp.plan(bad, good, ORIGIN, SHAPE)
        self.assertEqual(q["status"], "blocked")
        self.assertIn("float32", q["reason"])
        with self.assertRaisesRegex(ValueError, "float32"):
            sp.rebase(bad, ORIGIN, [900, 360, 284])


if __name__ == "__main__":
    unittest.main()
