# SPDX-License-Identifier: MIT
"""Offline round-trip and numerical tests for the field planner and local review."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import field_return as field
import fieldmap_demo as demo
import fieldmap_examples as examples
import fieldmap_kit as kit
import fieldmap_view as view


class FieldViewTests(unittest.TestCase):
    def test_saturation_can_exceed_255_by_roundoff(self):
        ct = np.full((2, 2, 2), 255, dtype="u1")
        p = np.array([[0.21, 0.32, 0.43]])
        with patch.object(
            view, "map_coordinates", return_value=np.array([255.00000000000006])
        ):
            self.assertEqual(view.sample(ct, p).item(), 255)
        for bad in (255.0001, -0.001, np.nan):
            with (
                patch.object(view, "map_coordinates", return_value=np.array([bad])),
                self.assertRaises(ValueError),
            ):
                view.sample(ct, p)
        self.assertEqual(view.sample(ct, p).item(), 255)

    def test_xyz_stencil(self):
        ct = np.arange(24, dtype="u1").reshape(2, 3, 4)
        np.testing.assert_array_equal(
            view.sample(ct, np.array([[1.5, 1, 0.5], [0, 0, 0]])), [12, 0]
        )
        for p in ((3, 0, 0), (0, 2, 0), (0, 0, 1), (-0.1, 1, 0.1), (np.nan, 0, 0)):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                view.sample(ct, np.array([p]))
        with self.assertRaisesRegex(ValueError, "byte crop"):
            view.sample(ct.astype(float), np.zeros((1, 3)))

    def test_raw_sections_remain_available_without_valid_offset(self):
        r, c = np.indices((5, 5))
        p = np.stack([c + 40, np.full_like(c, 40), r + 40], axis=-1)
        _, _, ok = view.controls(p, [96] * 3)
        self.assertTrue(all(ok))
        p[..., 1] = 3
        _, _, ok = view.controls(p, [96] * 3)
        self.assertTrue(ok[2])
        self.assertFalse(all(ok))
        self.assertEqual(view.trace_planes(p, 96), list(range(2, 83, 10)))
        with self.assertRaises(ValueError):
            view.trace_planes(np.zeros_like(p), 96)

    def test_no_html_injection(self):
        for bad in ("</script>", "<b>", float("nan")):
            with self.assertRaises(ValueError):
                view.page({"data": bad})

    def test_pinned_archive_and_demo(self):
        body, stats = examples.run()
        self.assertEqual(body, examples.PAGE.read_bytes())
        self.assertEqual(
            (stats["meshes"], stats["edits"], stats["placements"]), (8, 10, 20)
        )
        self.assertEqual((stats["geometry_pass"], stats["fully_pinned"]), (59682, 10))
        self.assertIsNone(stats["different_by_one"])
        self.assertIn(b"Raw CT only", body)
        with TemporaryDirectory() as td:
            with patch.object(examples, "PIN", "0" * 64), self.assertRaises(ValueError):
                examples.unpack(Path(td))
            self.assertFalse(list(Path(td).iterdir()))

    def test_demo_receipt_and_refusals(self):
        with TemporaryDirectory() as td:
            area = Path(td)
            project = area / "PHerc0343P"
            edit = project / "saved.tifxyz"
            out = area / "result"
            with ZipFile(kit.ARCHIVE) as z:
                for leaf in [
                    *kit.project(),
                    *("saved.tifxyz/" + p for p in field.COMPONENTS),
                ]:
                    z.extract("PHerc0343P/" + leaf, area)
            with patch.object(demo, "EXAMPLE", project):
                receipt = demo.run(out)
                self.assertEqual(
                    receipt, json.loads((out / "checks.json").read_bytes())
                )
                self.assertEqual(receipt["view"]["changed_controls"], 25)
                self.assertLess(receipt["view"]["max_cycle_voxels"], 0.002014)
                self.assertNotIn(td.encode(), (out / "review.html").read_bytes())
                self.assertEqual(len(list(out.glob("*/*/*.tifxyz"))), 6)
                with self.assertRaises(ValueError):
                    demo.run(out)
            for args in [
                {"root": project},
                {
                    "root": project,
                    "edit": edit,
                    "expected": "0" * 64,
                    "include_rim": True,
                },
                {"root": project, "edit": edit, "expected": demo.IDENTITY},
            ]:
                with self.assertRaises(ValueError):
                    demo.run(area / "refused", **args)
                self.assertFalse((area / "refused").exists())
            symlink = area / "linked"
            symlink.symlink_to(project, target_is_directory=True)
            with self.assertRaises(ValueError):
                demo.run(
                    area / "linked-output",
                    root=symlink,
                    edit=edit,
                    expected=demo.IDENTITY,
                    include_rim=True,
                )
            self.assertFalse((area / "linked-output").exists())
            self.assertEqual(
                sorted(p.name for p in area.iterdir()),
                ["PHerc0343P", "linked", "result"],
            )


if __name__ == "__main__":
    unittest.main()
