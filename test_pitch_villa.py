"""Offline scale, mask and coordinate-convention tests for the Villa bridge."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

import pitch_villa as pv


def fixture():
    r, c = np.indices((5, 7))
    xyz = np.stack((3 * c + 7, 2 * r + 21, 100 + r * c), -1).astype("f4")
    xyz[3, 4] = -1
    return xyz


class Reference(unittest.TestCase):
    def test_float32_size_and_half_ties(self):
        # 7 / 0.4 = 17.5 in double but falls below the tie with float32 scale.
        self.assertEqual(pv.full_shape([5, 7], [0.375, 0.4]), [13, 17])
        self.assertEqual(pv.full_shape([5, 3], [2, 10]), [3, 1])

    def test_validity_is_per_cell(self):
        g = fixture()
        p = pv.interpolate(g, [0, 0], [1, 1], [6, 8])
        np.testing.assert_array_equal(p[4, 6], g[4, 6])
        self.assertTrue(np.isnan(p[5]).all() and np.isnan(p[:, 7]).all())
        self.assertTrue(np.isnan(p[2, 3]).all())
        self.assertTrue(np.isfinite(g[2, 3]).all())
        p = pv.interpolate(g, [0.5, 0.25], [1, 1], [1, 1])
        np.testing.assert_allclose(p[0, 0], [7.75, 22, 100.125])

    def test_upper_middle(self):
        g = np.zeros((3, 2, 3), "f4")
        g[:, :, 0] = np.array([0, 1, 5])[:, None]
        g[:, :, 1] = [0, 3]
        self.assertEqual(pv.medians(g, np.ones((3, 2), bool)), [4, 3])

    def test_receipt(self):
        report = pv.read(pv.REPORT)
        self.assertEqual(report["villa_commit"], pv.COMMIT)
        self.assertEqual(report["target_um"], pv.TARGET)
        rows = list(report["grids"].values())
        self.assertEqual(pv.summarize(rows), report["summary"])
        s = report["summary"]
        self.assertEqual((s["grids"], s["valid"], s["holes"]), (94, 7496586, 4027220))
        self.assertEqual(s["window_axes_closer"], 187)
        for mode in ["original", "adjusted"]:
            self.assertLess(s[mode]["max_reference_error_voxels"], 0.005)
            self.assertEqual(s[mode]["raster_pixels"], 94 * 6 * 49**2)
        fields = report["reader_xyz"]
        self.assertEqual(len(fields), 6)
        self.assertEqual(sum(f["archived_xyz"] for f in fields.values()), 632437)
        for f in fields.values():
            self.assertEqual(f["center_extra"], 0)
            self.assertLess(f["center_p50_p95_max_voxels"][2], 0.005)
            self.assertGreater(f["zero_phase_p50_p95_max_voxels"][0], 0.7)


@unittest.skipUnless(
    os.environ.get("PITCH_VILLA_BINARY"), "Set PITCH_VILLA_BINARY for native tests"
)
class Native(unittest.TestCase):
    def setUp(self):
        self.exe = Path(os.environ["PITCH_VILLA_BINARY"]).resolve()
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.grid = Path(d.name) / "small.tifxyz"
        self.grid.mkdir()
        self.g = fixture()
        for i, name in enumerate("xyz"):
            tifffile.imwrite(self.grid / (name + ".tif"), self.g[..., i], metadata=None)
        meta = {
            "uuid": "small",
            "format": "tifxyz",
            "type": "seg",
            "scale": [0.4, 0.375],
        }
        (self.grid / "meta.json").write_text(json.dumps(meta), encoding="utf8")

    def test_native_resolution_and_padding(self):
        head, xyz, valid, maps = pv.invoke(
            self.exe, self.grid, [([0, 0], None, [13, 17])], vertices=True
        )
        self.assertEqual(head["uuid"], "small")
        self.assertEqual(head["scale_rc"], [0.375, 0.4])
        self.assertEqual(head["full_shape_rc"], [13, 17])
        self.assertEqual(head["windows"][0]["step_rc"], [0.375, 0.4])
        np.testing.assert_array_equal(xyz, self.g)
        self.assertEqual(valid.dtype, np.bool_)
        np.testing.assert_array_equal(valid, self.g[..., 0] >= 0)
        ref = pv.interpolate(self.g, [0, 0], [0.375, 0.4], [13, 17])
        self.assertLess(pv.check_map(maps[0], ref), 0.0001)
        self.assertTrue(np.isnan(maps[0][-1]).all())
        np.testing.assert_array_equal(maps[0][0, 0], self.g[0, 0])

    def test_custom_raster(self):
        for origin, step, shape in [
            ([0.5, 0.25], [0.3, 0.2], [5, 7]),
            ([-0.2, -0.3], [0.2, 0.1], [3, 9]),
            ([4, 6], [0.5, 0.5], [1, 1]),
            ([2, 3], [1, 1], [1, 1]),
        ]:
            with self.subTest(origin=origin):
                a = pv.raster(self.exe, self.grid, origin, step, shape)
                self.assertLess(
                    pv.check_map(a, pv.interpolate(self.g, origin, step, shape)), 0.0001
                )

    def test_rejected_rasters(self):
        for args in [
            "--full -1 0 1 1",
            "--full 0 0 14 17",
            "--full 0 0 1x 2",
            "--uv 0 0 0 1 2 3",
            "--uv nan 0 1 1 1 1",
            "--uv 1 2 1 1 5000 5000",
        ]:
            p = subprocess.run(
                [self.exe, self.grid, *args.split()], check=False, capture_output=True
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(p.stdout)


if __name__ == "__main__":
    unittest.main()
