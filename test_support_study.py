# SPDX-License-Identifier: MIT
"""Offline replay, intensity arithmetic, and project boundaries."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import tifffile

import compact_kit
import support_compare as compare
import support_render as render
import support_study as study
from test_support_plan import plane


class Intensities(unittest.TestCase):
    def test_unsigned_extremes_and_empty_subset(self):
        a = np.zeros((5, 312, 312), dtype="u1")
        b = a.copy()
        a[0, 0, :3] = [0, 255, 254]
        b[0, 0, :3] = [255, 0, 255]
        outside = np.zeros_like(a, dtype=bool)
        result = compare.measure(a, b, b, outside)
        self.assertEqual(
            result["inside"]["tight"],
            {
                "samples": a.size,
                "different": 3,
                "over_one": 2,
                "maximum": 255,
                "absolute_sum": 511,
                "zeros": a.size - 2,
                "reference_zeros": a.size - 2,
            },
        )
        self.assertIsNone(result["outside"]["extended"]["maximum"])
        self.assertEqual(result["inside"]["extended"]["different"], 0)
        with self.assertRaises(ValueError):
            compare.measure(a, b, b, outside.astype("u1"))

    def test_linear_ramp_planes_and_orientation(self):
        z, y, x = np.indices((64, 84, 80))
        ct = (x + y + z).astype("u1")
        q = plane(32)
        rendered = render.portable(ct, q)
        u = (np.arange(312) + 0.5338592529296875) * float(np.float32(2.215 / 172.8))
        for i, d in enumerate((-51.84, -25.92, 0, 25.92, 51.84)):
            expected = np.rint(62 + 13 * u + 10 * u[:, None] + d / 2.215)
            np.testing.assert_array_equal(rendered[i], expected)
        # A reversed surface flips its normal and samples from the other
        # end with the same subpixel phase. A naive image flip loses phase.
        reverse = render.portable(ct, q[::-1])
        for i, d in enumerate((-51.84, -25.92, 0, 25.92, 51.84)):
            expected = np.rint(102 + 13 * u - 10 * u[:, None] - d / 2.215)
            np.testing.assert_array_equal(reverse[i], expected)

    def test_no_padding_and_no_nonfinite_values(self):
        ct = np.ones((64, 84, 80), dtype="u1")
        for g in (plane(23), plane(50), plane(np.nan)):
            with self.assertRaises(ValueError):
                render.portable(ct, g)

    def test_newly_published_source_pin_beats_conflicting_receipt(self):
        with ZipFile(study.ROOT / "exports.zip") as z:
            spec = json.loads(z.read("20250902170447/field.json"))
        box = render._box(spec["origin_xyz"], spec["shape_zyx"])
        source = render.raw.prepare([box])
        measured = study.load("trial/objects.json")["sha256"]
        pin = "be5e114f2b16c22e0b67bbf8fce01f6d2dbd63503543b8b0545fc1bed42c8be8"
        pins = {k: measured[k] for k in source["objects"]}
        report = {
            k: spec[k] for k in ("segment", "center_rc", "shape_zyx", "origin_xyz")
        }
        report.update(box_zyx=box, source_plan=source, field_sha256=pin, sha256=pins)
        self.assertEqual(render._pins(report, spec, pin), pins)
        pins[next(k for k in pins if k != render.raw.HEADER)] = "0" * 64
        with self.assertRaisesRegex(ValueError, "conflicting source pin"):
            render._pins(report, spec, pin)

    def test_recompute_all_locked_outcomes(self):
        record = study.verify()
        self.assertFalse(record["source_checked"])
        self.assertFalse(record["native_replayed"])
        for name, expected in {
            "saved": (2, 1, 5, 165, 16, 16, 31),
            "directed": (8, 1, 5, 7298, 2704, 2684, 134),
            "stress": (8, 0, 8, 6136, 6136, 6106, 183),
        }.items():
            r = record["results"][name]
            self.assertEqual(r["fields"], 8)
            before = r["outside"]["tight"]
            self.assertEqual(
                (
                    r["outside_fields"],
                    r["status"]["blocked"],
                    r["paired_fields"],
                    r["outside_samples"],
                    before["samples"],
                    before["different"],
                    before["maximum"],
                ),
                expected,
            )
            self.assertEqual(r["outside"]["extended"]["different"], 0)
            self.assertEqual(r["inside"]["extended"]["over_one"], 0)
        with self.assertRaises(ValueError):
            study.verify(appimage=Path("absent"))


class CompactProject(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.root = self.home / "row-131"
        with ZipFile(
            Path(compact_kit.__file__).resolve().parent
            / "results/compact/PHerc0343P-compact.zip"
        ) as z:
            for k in z.namelist():
                if k.startswith("row-131/"):
                    z.extract(k, self.home)
        self.edit = self.root / "surfaces.vcobj"
        self.pin = "ea634a2c82674dcfa8825a2a4d196ef32f303b4de40575e83b9265a6536ebbf8"

    def test_unchanged_store_produces_matching_stacks(self):
        out = self.home / "result"
        report = render.run(self.root, self.edit, expected=self.pin, output=out)
        self.assertEqual(report["source_kind"], "compact")
        self.assertEqual(report["plan"]["status"], "unchanged")
        self.assertEqual(report["changed_controls"], 0)
        self.assertEqual(len(report["files"]), 18)
        self.assertFalse(report["source_cache_checked"])
        self.assertEqual(report["files"]["before.tif"], report["files"]["after.tif"])
        self.assertFalse(tifffile.imread(out / "outside-original.tif").any())
        with self.assertRaises((ValueError, FileExistsError)):
            render.run(self.root, self.edit, expected=self.pin, output=out)

    def test_reject_wrong_pin_duplicate_json_and_nested_output(self):
        with self.assertRaises(ValueError):
            render.inspect(self.root, self.edit, expected="0" * 64)
        receipt = self.home / "receipt.json"
        receipt.write_text('{"verified":false,"verified":true,"built":true}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            render.load_report(receipt)
        out = self.root / "unexpected"
        with self.assertRaises(ValueError):
            render.run(self.root, self.edit, expected=self.pin, output=out)
        self.assertFalse(out.exists())

    def test_reject_drift_after_validation_and_blocked_result(self):
        case = render.inspect(self.root, self.edit, expected=self.pin)
        ct, _ = case.crop()
        out = self.home / "unexpected"
        altered = ct.copy()
        altered[0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            render.write_stacks(case, altered, out)
        case.edited = case.edited.copy()
        case.edited[2, 2, 0] += 1
        with self.assertRaises(ValueError):
            render.write_stacks(case, ct, out)
        case.receipt["plan"]["status"] = "blocked"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            render.write_stacks(case, ct, out)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
