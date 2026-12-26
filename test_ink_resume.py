# SPDX-License-Identifier: MIT
"""Self-contained planning, incremental and exact-blend tests without weights."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile as tif

import ink_resume as ir


def write(p, a):
    tif.imwrite(p, a, photometric="minisblack", metadata=None)


def stub(mode, checkpoint):
    def predict(x, ids):
        a = np.full((128, 128), x[2:19].mean() / 256, dtype="f4")
        return a + np.float32(sum(ids) * 1e-6)

    return np.ones((128, 128), "f4"), predict, {"mode": mode}


class InkResume(unittest.TestCase):
    def setUp(self):
        ctx = tempfile.TemporaryDirectory()
        self.addCleanup(ctx.cleanup)
        self.root = Path(ctx.name)
        self.ct = self.root / "depth.tif"
        self.mask = self.root / "valid.tif"
        self.arr = np.full((21, 161, 161), 91, "u1")
        self.valid = np.ones_like(self.arr)
        self.inputs()
        mock = patch.object(ir, "runtime", stub)
        mock.start()
        self.addCleanup(mock.stop)

    def inputs(self):
        write(self.ct, self.arr)
        write(self.mask, self.valid)

    def run_case(self, name=None, **kw):
        return ir.run(
            self.ct, self.root / name if name else None, valid=self.mask, **kw
        )

    def test_one_gap_changes_context_and_repair_only_one_tile(self):
        self.valid[2, 3, 4] = 0
        self.inputs()
        report = self.run_case("first")
        self.assertEqual(report["missing_rays"], 1)
        self.assertEqual(report["retained"], 161**2 - 128**2)
        self.assertEqual(report["evaluated"], 3)
        first = self.root / "first"
        reason = tif.imread(first / "reason.tif")
        self.assertEqual(reason[3, 4], 3)
        self.assertEqual(reason[100, 100], 2)
        self.assertEqual(reason[128, 100], 0)
        self.assertTrue(
            np.array_equal(np.isnan(tif.imread(first / "score.tif")), reason != 0)
        )
        self.valid[:] = 1
        self.inputs()
        done = self.run_case("done", reuse=first)
        self.assertEqual((done["evaluated"], done["reused"]), (1, 3))
        self.assertEqual(done["outputs"], self.run_case("full")["outputs"])

    def test_keep_view_schedule_and_original_context(self):
        self.arr[:, 0:20, :] = 176
        self.arr[:, :, 130:] = 23
        self.inputs()
        baseline = self.run_case("all", mode="weave")
        self.valid[10, 150, 150] = 0
        self.inputs()
        check = self.run_case("check", mode="weave", reuse=self.root / "all")
        self.assertEqual(check["reused"], 3)
        self.assertEqual(check["evaluated"], 0)
        ok = tif.imread(self.root / "check/valid.tif") > 0
        a, b = [tif.imread(self.root / name / "score.tif") for name in ("all", "check")]
        np.testing.assert_array_equal(a[ok], b[ok])
        self.assertGreater(baseline["retained"], check["retained"])

    def test_only_the_middle_seventeen_are_consumed(self):
        self.run_case("first")
        self.valid[[0, 1, 19, 20]] = 0
        self.inputs()
        self.assertEqual(self.run_case("next", reuse=self.root / "first")["reused"], 4)
        self.valid[18, 67, 31] = 0
        self.inputs()
        self.assertEqual(self.run_case()["windows"]["blocked"], 2)

    def test_changed_ct_or_changed_configuration(self):
        self.run_case("old")
        self.arr[3, 0, 0] = 19
        self.inputs()
        self.assertEqual(self.run_case("repair", reuse=self.root / "old")["reused"], 3)
        with self.assertRaisesRegex(ValueError, "runtime"):
            self.run_case("wrong", reuse=self.root / "old", mode="full")
        self.assertFalse((self.root / "wrong").exists())

    def test_corrupt_tile_rejected_before_publication(self):
        self.run_case("old")
        p = self.root / "old/tiles/0_0.f32"
        p.write_bytes(bytes(p.stat().st_size))
        with self.assertRaisesRegex(ValueError, "Damaged score cache"):
            self.run_case("result", reuse=self.root / "old")
        self.assertFalse((self.root / "result").exists())
        with self.assertRaisesRegex(ValueError, "new output"):
            self.run_case("old")

    def test_all_unknown_and_stored_zeros_differ(self):
        self.valid[2, 50, 50] = 0
        self.inputs()
        r = self.run_case("blocked")
        self.assertEqual(r["retained"], 0)
        self.assertEqual(r["windows"]["blocked"], 4)
        self.assertTrue(np.isnan(tif.imread(self.root / "blocked/score.tif")).all())
        self.arr[:] = 0
        self.valid[:] = 255
        self.inputs()
        no = self.run_case()
        self.assertEqual(no["windows"]["blank"], 4)
        self.assertEqual(no["missing_rays"], 0)

    def test_check_render_hash_and_nans(self):
        self.arr = self.arr.astype(np.float32)
        self.arr[8, 0, 0] = np.nan
        self.inputs()
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.run_case()
        self.valid[8, 0, 0] = 0
        self.inputs()
        pins = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (self.ct, self.mask)
        }
        (self.root / "report.json").write_text(
            json.dumps(
                {
                    "sha256": pins,
                    "rendered": True,
                    "layers": [{"offset": i} for i in range(-10, 11)],
                }
            )
        )
        plan = ir.run(self.root)
        self.assertEqual(plan["retained"], 161**2 - 128**2)
        self.assertEqual(plan["inputs"]["render_offsets_voxels"], list(range(-10, 11)))
        r = self.root / "report.json"
        saved = r.read_bytes()
        bad = json.loads(saved)
        bad["layers"][10], bad["layers"][11] = bad["layers"][11], bad["layers"][10]
        r.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            ir.run(self.root)
        r.write_bytes(saved)
        self.valid[:] = 1
        self.inputs()
        with self.assertRaisesRegex(ValueError, "do not match"):
            ir.run(self.root)

    def test_reject_wrong_ranges_and_mask(self):
        write(self.mask, np.full((161, 161), 2, "u1"))
        with self.assertRaisesRegex(ValueError, "Mask values"):
            self.run_case()
        write(self.mask, np.ones((161, 161), "u1"))
        self.assertEqual(self.run_case()["retained"], 161**2)
        write(self.ct, self.arr.astype("f4") * 3)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            self.run_case()
        write(self.ct, self.arr[:20])
        with self.assertRaisesRegex(ValueError, "21 CT"):
            self.run_case()


if __name__ == "__main__":
    unittest.main()
