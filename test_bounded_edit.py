# SPDX-License-Identifier: MIT
"""Reproduce local brush edits and exercise refusals without network or Villa."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import bounded_ct as bc
import bounded_edit as be
import bounded_render as br
import range_recovery as rr


class Brush(unittest.TestCase):
    def test_demo(self):
        d = be.replay(be.EXAMPLE)
        self.assertAlmostEqual(
            d["original_image"][4, 32, 32].item(), 66.849533, places=5
        )
        self.assertAlmostEqual(d["image"][4, 32, 32].item(), 21.054333, places=5)
        self.assertEqual(d["image"][4, 32, 32], d["original_image"][5, 32, 32])
        np.testing.assert_array_equal(d["valid"], d["original_valid"])
        changed = d["valid"] & (d["image"] != d["original_image"])
        self.assertEqual(changed.sum(), 4477)
        self.assertEqual(json.loads(d["edit_json"].item()), be.EXAMPLE)

    def test_all_edits(self):
        audit = json.loads((br.MESH.parent / "edits.json").read_bytes())
        self.assertEqual(len(audit["cases"]), 13)
        total = 0
        for key, case in audit["cases"].items():
            for edit, item in zip(audit["by_edit"], case["edits"], strict=True):
                recipe = {
                    **be.EXAMPLE,
                    "key": key,
                    "height_voxels": edit["height"],
                    "radius_pixels": edit["radius"],
                }
                out = be.replay(recipe)
                before, after = out["original_valid"], out["valid"]
                self.assertEqual(
                    sha256(after.tobytes()).hexdigest(), item["support_sha256"]
                )
                self.assertEqual((after & ~before).sum(), item["gained"])
                self.assertEqual((before & ~after).sum(), item["lost"])
                self.assertEqual(out["image"][4, 32, 32], item["numpy_center"])
                self.assertTrue(np.isnan(out["image"][~after]).all())
                total += int(after.sum())
        self.assertEqual(total, 1616102)

    def test_smooth_half_step_at_edge(self):
        base = br.render(bc.fixture())
        original = base["xyz"].copy()
        new = be.shift(base, 64, 0, -0.5, 4)
        np.testing.assert_allclose(
            new[64, 0] - original[64, 0], -0.5 * base["normals"][64, 0], atol=1e-11
        )
        np.testing.assert_allclose(
            new[64, 2] - original[64, 2],
            -0.5 * (1 - 0.25) ** 2 * base["normals"][64, 2],
            atol=1e-11,
        )
        np.testing.assert_array_equal(new[:, 4:], original[:, 4:])
        np.testing.assert_array_equal(new[:61], original[:61])
        np.testing.assert_array_equal(base["xyz"], original)

    def test_hole(self):
        base = br.render(bc.fixture())
        base["normals"][32, 31] = np.nan
        with self.assertRaises(rr.Refused):
            be.shift(base, 32, 31, 1, 12)
        np.testing.assert_array_equal(
            be.shift(base, 32, 32, 1, 12)[32, 31], base["xyz"][32, 31]
        )

    def test_refuse_bad_parameters(self):
        for update in [
            {"format": "other"},
            {"unknown": 3},
            {"center_rc": [-1, 2]},
            {"center_rc": [32]},
            {"center_rc": [True, 4]},
            {"center_rc": [65, 4]},
            {"key": "unknown"},
            {"key": None},
            {"height_voxels": 0.25},
            {"height_voxels": 5},
            {"height_voxels": float("nan")},
            {"height_voxels": True},
            {"radius_pixels": 2},
            {"radius_pixels": 29},
            {"radius_pixels": 7.5},
        ]:
            with self.subTest(update=update), self.assertRaises(rr.Refused):
                be.replay({**be.EXAMPLE, **update})

    def test_file_controls(self):
        with TemporaryDirectory() as d:
            p = Path(d).resolve() / "edit.json"
            p.write_text(json.dumps(be.EXAMPLE))
            self.assertEqual(be.read(p), be.EXAMPLE)
            for text in ['{"key":"x","key":"y"}', " " * 4097]:
                p.write_text(text)
                with self.assertRaises(rr.Refused):
                    be.read(p)


if __name__ == "__main__":
    unittest.main()
