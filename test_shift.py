# SPDX-License-Identifier: MIT
"""Tests for the second draw, measurement rules and guarded inverse transfer."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from field_return import read_grid
from local_source import SAMPLES, grid
from project_check import members
from shift_check import sensitivity
from shift_measure import interpolate, moments, panel, sheet, transfer
from shift_plan import ROOT, plan, reserved, windows
from shift_profile import apply_profile, candidates, training
from shift_replay import document, earlier, no_overlap, verify
from shift_return import handle, reverse_motion, slope_bound
from shift_score import correlation, evaluate


class Draw(unittest.TestCase):
    def test_no_reuse(self):
        self.assertEqual(plan(), document("requests"))
        for sample, rows in document("requests").items():
            a, b = reserved(sample)
            self.assertEqual(
                [r["group"] for r in rows], ["interior"] * 64 + ["edge"] * 48
            )
            for row in rows:
                x, y = windows(row["ijk"])
                self.assertNotIn(x, a)
                self.assertFalse(y & b)
                a.add(x)
                b.update(y)

    def test_byte_intersection(self):
        old = earlier()
        fresh = document("payloads")
        no_overlap(old, fresh)
        h = "0" * 64
        for a, b in [
            ({"path": [20, h]}, {"path": [20, h]}),
            ({"vol/0/c/a.23-90": [68, h]}, {"vol/0/c/a.90-112": [23, h]}),
            ({"vol/0/c/a.-65540": [65540, h]}, {"vol/0/c/a.-65540": [65540, "f" * 64]}),
        ]:
            with self.assertRaises(ValueError):
                no_overlap(a, b)

    def test_fits(self):
        self.assertEqual(len(list(candidates())), 55)
        for s, n in zip(SAMPLES, (128, 121), strict=True):
            x, y = training(s)
            self.assertEqual(len(x), n)
            self.assertEqual(y.shape, x.shape)
            fitted = apply_profile(s, x)
            self.assertEqual(fitted.shape, x.shape)
            self.assertTrue(np.all(np.isfinite(fitted)))

    def test_bad_inputs(self):
        for point in ([-1, 0, 0], [np.nan, 1, 2], 3, [3, 2]):
            with self.assertRaises(ValueError):
                apply_profile(SAMPLES[0], point)
        with self.assertRaises(ValueError):
            apply_profile("other", np.ones(3))
        with self.assertRaises(ValueError):
            verify(fetch=True)

    def test_summaries(self):
        sites, results = evaluate(document("requests"), document("evidence"))
        for s, counts, wins in zip(
            SAMPLES, [(112, 112, 112), (105, 108, 107)], [104, 87], strict=True
        ):
            r = results[s]["all"]
            self.assertEqual(
                [r[k]["measured"] for k in ("error", "cube", "sheet")], list(counts)
            )
            self.assertEqual(r["error"]["profile_against"]["affine"]["wins"], wins)
            self.assertGreater(sensitivity(sites[s])["error"]["drop_one_gain"][0], 0)
        with self.assertRaises(ValueError):
            evaluate(document("requests"), {s: [] for s in SAMPLES})


class Patches(unittest.TestCase):
    def test_ramp(self):
        z, y, x = np.indices((4, 5, 6))
        v = (x + 5 * y + 20 * z).astype(np.uint8)
        val = interpolate(v, [4, 5, 6], np.array([[6.25, 6.5, 5.75]]))
        self.assertAlmostEqual(val[0], 42.75)
        self.assertIsNone(interpolate(v, [4, 5, 6], np.zeros((1, 3))))

    def test_grid(self):
        y, x = np.indices((3, 3))
        points = np.stack([x * 20, y * 20, x * 20 + y * 40], -1)
        result = sheet(points)
        self.assertEqual(result.shape, (17, 17, 3))
        self.assertTrue(np.allclose(result[8, 8], [20, 20, 60]))
        self.assertTrue(np.allclose(result[-1, 0], [12, 28, 68]))

    def test_moments(self):
        a = np.arange(30, dtype=float)
        for z in (None, a * 0):
            self.assertIsNone(correlation(moments(z, a)))
            self.assertIsNone(correlation(moments(a, z)))
        self.assertAlmostEqual(correlation(moments(a, 1 - 5 * a)), -1)
        with self.assertRaises(ValueError):
            correlation([120, 1, 1])
        self.assertEqual(
            base64.b64decode(panel(np.array([0, 1.01, 254.9]))), b"\x00\x01\xff"
        )


class Inverse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        members(ROOT.parent / "region" / "PHerc0343-offline.zip", cls.folder)
        cls.field = cls.folder / "PHerc0343/profile"
        cls.export = cls.field / "example-edit.tifxyz"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_displacements(self):
        for s in SAMPLES:
            x = training(s)[0]
            d = np.broadcast_to([0.25, 0.4, -0.7], x.shape)
            for method in ("profile", "axial"):
                self.assertLess(slope_bound(s, method), 1)
                y = reverse_motion(s, method, x, d)
                self.assertTrue(
                    np.allclose(
                        transfer(s, method, y) - transfer(s, method, x),
                        d,
                        rtol=0,
                        atol=1e-7,
                    )
                )
                with self.assertRaises(ValueError):
                    reverse_motion(s, method, x, d * 8)

    def test_noop(self):
        result = handle(self.field, self.field / "surfaces.vcobj")
        self.assertEqual(result["changed"], 0)
        self.assertEqual(result["xyz_sha256"], result["parent_sha256"])

    def test_edits(self):
        out = self.folder / "trial"
        with self.assertRaises(ValueError):
            handle(self.field, self.export, output=out)
        self.assertFalse(out.exists())
        r = handle(self.field, self.export, include_rim=True, output=out)
        self.assertEqual(r["changed"], 49)
        self.assertLess(r["max_forward_error_voxels"], 0.002)
        original = grid(r["sample"], r["segment"])
        directory = next((out / "historical").glob("*.tifxyz"))
        data, meta = read_grid(directory, list(original.shape[:2]))
        self.assertEqual(meta["coordinates"]["volume_uuid"], str(r["target"]))
        changed = (data != original).any(-1)
        self.assertEqual(changed.sum(), 49)
        self.assertTrue(np.array_equal(data[~changed], original[~changed]))
        self.assertTrue(np.array_equal(data < 0, original < 0))
        with self.assertRaises(ValueError):
            handle(self.field, self.export, include_rim=True, output=out)

    def test_mixed_identity(self):
        other = self.field.parent / "axial" / "example-edit.tifxyz"
        with self.assertRaises(ValueError):
            handle(self.field, other, include_rim=True)
        with self.assertRaises(ValueError):
            handle(
                self.field,
                self.export,
                include_rim=True,
                output=self.field / "overwrite",
            )
        with TemporaryDirectory() as tmp:
            fake = Path(tmp) / "field.json"
            spec = json.loads((self.field / "field.json").read_bytes())
            spec["method"] = "other"
            fake.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                handle(fake.parent, self.export, include_rim=True)
