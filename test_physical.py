# SPDX-License-Identifier: MIT
"""Offline replay, signed offset controls and geometry guards."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import physical as ph
import physical_recover as pr


class Sampling(unittest.TestCase):
    def setUp(self):
        z, y, x = np.indices((9, 6, 5))
        self.ct = (x + 10 * y + 15 * z).astype(np.uint8)
        self.origin = np.array([3, 50, 80])
        self.points = np.array([[[81.75, 52.5, 6.5], [80, 50, 3]]])
        self.normals = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]])

    def call(self, **changes):
        d = {
            "ct": self.ct,
            "origin_zyx": self.origin,
            "xyz": self.points,
            "normals": self.normals,
            "voxel_um": 2.5,
            "depth_um": [-5.0, 0.0, 1.25],
        }
        return ph.reslice(**(d | changes))

    def test_affine_field(self):
        image, mask = self.call()
        np.testing.assert_array_equal(image[:, 0, 0], [49.25, 79.25, 86.75])
        self.assertEqual(image.dtype, np.float32)
        np.testing.assert_array_equal(mask[:, 0, 1], [False, True, True])
        self.assertTrue(np.isnan(image[0, 0, 1]))
        self.assertEqual(image[1, 0, 1], 0)
        self.assertEqual(image[2, 0, 1], 0.5)

    def test_no_extrapolation(self):
        image, mask = self.call(depth_um=[9.999, 10, 10.01])
        np.testing.assert_array_equal(mask[:, 0, 1], [True, False, False])
        np.testing.assert_array_equal(np.isfinite(image), mask)

    def test_units_and_sign(self):
        a, b = self.call()
        z, y = self.call(normals=-self.normals, voxel_um=5, depth_um=[10, 0, -2.5])
        np.testing.assert_array_equal(a, z)
        np.testing.assert_array_equal(b, y)

    def test_negative_and_nonfinite(self):
        for v in [-1, np.inf, np.nan]:
            pts = self.points.copy()
            pts[0, 0, 2] = v
            image, mask = self.call(xyz=pts)
            self.assertFalse(mask[:, 0, 0].any())
            self.assertTrue(np.isnan(image[:, 0, 0]).all())
        self.normals[0, 1] = np.nan
        self.assertFalse(self.call()[1][:, 0, 1].any())

    def test_reject_invalid(self):
        for name, values in [
            ("ct", [self.ct.astype(float), self.ct[:1], self.ct[0]]),
            ("origin_zyx", [[-1, 0, 1], [1, 2], [1.0, 2.0, 3.0]]),
            ("xyz", [self.points[0], self.points * 0 - 1, self.points.astype(complex)]),
            ("normals", [self.normals * 2, self.normals[:, :1]]),
            ("depth_um", [[np.nan], [], [np.inf], [[1]], "zero"]),
            ("voxel_um", [0, -2, np.nan, np.inf, "1", True, [1]]),
        ]:
            for v in values:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.call(**{name: v})

    def test_round_even(self):
        np.testing.assert_array_equal(
            ph.rounded([0.0, 1.5, 2.5, 253.5, 254.5]), [0, 2, 2, 254, 254]
        )


class Site(unittest.TestCase):
    def setUp(self):
        self.a = ph.example()

    def test_bounds(self):
        self.assertEqual(len(ph.catalog()), 21)
        for key in ["not-a-site", "20250928235954-4", "../index.json"]:
            with self.assertRaises(ValueError):
                ph.example(key)

    def test_reconstruction(self):
        arr, mask = ph.layers(self.a)
        self.assertEqual(mask.sum(), 80227)
        self.assertTrue(np.isnan(arr[~mask]).all())
        self.assertEqual(ph.rounded(arr)[13, 32, 32], 63)
        self.assertEqual(
            ph.rounded(ph.draw(self.a, ph.STEPS * ph.VOXEL)[0])[13, 32, 32], 76
        )
        self.a["layers"][13, 32, 32] ^= 1
        with self.assertRaises(ValueError):
            ph.layers(self.a)
        np.testing.assert_array_equal(arr, ph.draw(self.a)[0])

    def test_intersection(self):
        row = ph.compare(self.a)
        self.assertEqual(row["signed"]["common"], 75011)
        self.assertEqual(row["signed"]["integer"]["different"], 56435)
        self.assertEqual(row["local"]["common"], 33711)
        self.assertEqual(row["local"]["reversed"]["different"], 26703)

    def test_against_archive(self):
        doc = json.loads((ph.ROOT / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["index"], ph.INDEX)
        self.assertEqual(doc["summary"]["supported"], 1693267)
        self.assertEqual(doc["sites"][ph.EXAMPLE], ph.compare(self.a))

    def test_save_immutable(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.npz"
            self.assertEqual(ph.save(out, self.a, ph.EXAMPLE), 80227)
            with self.assertRaises(FileExistsError):
                ph.save(out, self.a, ph.EXAMPLE)
            with np.load(out, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["depth_um"], ph.DEPTH)
                np.testing.assert_array_equal(f["valid"], np.isfinite(f["image"]))

    def test_identity_and_reversal(self):
        b = self.a["layers"]
        order = pr.probe(self.a, b)
        reverse = pr.probe(self.a, b[::-1])
        self.assertEqual(order["selected"], "+1.1995_+9.596")
        self.assertEqual(reverse["selected"], "+1.1995_-9.596")
        self.assertEqual(reverse["status"], "exact_on_footprint")
        self.assertEqual(reverse["uncovered"], 8498)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "replayed.npz"
            pr.write_replay(out, self.a, reverse, ph.EXAMPLE)
            with np.load(out, allow_pickle=False) as f:
                self.assertEqual(json.loads(str(f["report"])), reverse)
                np.testing.assert_array_equal(f["image"], ph.layers(self.a)[0][::-1])

    def test_wrong_address(self):
        reply = pr.probe(self.a, self.a["layers"][:, ::-1, ::-1])
        self.assertIsNone(reply["selected"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "missing.npz"
            with self.assertRaises(ValueError):
                pr.write_replay(out, self.a, reply, ph.EXAMPLE)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
