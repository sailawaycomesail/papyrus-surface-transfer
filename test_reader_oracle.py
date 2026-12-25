"""Synthetic geometry and raw CT checks. No downloads, labels or checkpoint."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import reader_oracle as ro


def surface():
    row, col = np.indices((10, 10), dtype="f4")
    return np.stack([8 + 2 * col, 12 + 3 * row, np.full_like(row, 30)], -1)


class OracleTest(unittest.TestCase):
    def test_uv_phase_axis_sign_and_one_sided_derivatives(self):
        xyz, norm, ok = ro.frames(surface(), (0, 0), (50, 50))
        r, c = np.indices(ok.shape)
        np.testing.assert_array_equal(ok, (r < 45) & (c < 45))
        self.assertTrue(np.isnan(xyz[~ok]).all())
        np.testing.assert_allclose(xyz[5, 7], [11, 15.3, 30])
        np.testing.assert_allclose(norm[ok], np.tile([0, 0, -1], (ok.sum(), 1)))
        np.testing.assert_array_equal(norm[~ok], 0)

    def test_hole_long_edges_degenerate(self):
        for value in (-1, np.nan, 49):
            g = surface()
            g[2, 2] = value
            xyz, _, ok = ro.frames(g, (0, 0), (30, 30))
            keep = np.ones_like(ok)
            keep[5:15, 5:15] = False
            np.testing.assert_array_equal(ok, keep)
            self.assertTrue(np.isnan(xyz[~ok]).all())
        g = surface()
        g[..., 1] = 20
        self.assertFalse(ro.frames(g, (5, 7), (8, 10))[2].any())

    def test_eight_corners_and_last_voxel(self):
        def f(x, y, z):
            return 1 + 2 * x + 3 * y + 5 * z + 2 * x * y + x * y * z

        data = f(*np.indices((4, 4, 4))[::-1]).astype("u1")
        p = np.array([[0.125, 2.3, 1.2], [3, 0, 3], [3, 3, 3], [1.2, 0.4, 1.7]])
        np.testing.assert_allclose(ro.trilinear(data, p), f(*p.T), atol=1e-12, rtol=0)
        for bad in (-0.1, 3.01, np.nan):
            with self.assertRaisesRegex(ValueError, "outside CT box"):
                ro.trilinear(data, np.array([[bad, 0, 0]]))

    def test_float32_then_nearest_even(self):
        values = np.array([6.50000001, 7.49999999, 8.5, 9.5])
        np.testing.assert_array_equal(ro.quantize(values), [6, 8, 8, 10])
        np.testing.assert_array_equal(np.rint(values), [7, 7, 8, 10])

    def test_read_guard_and_absent_cache(self):
        v = Mock(shape=(128, 128, 128))
        p = np.array([[63.5, 64, 1], [70, 64, 2]])
        seen = set()
        with self.assertRaisesRegex(ValueError, "Unrecorded CT chunk"):
            ro.block(v, p, {(0, 1, 1)}, seen)
        v.box.assert_not_called()
        self.assertEqual(seen, set())
        allowed = {(0, 1, 0), (0, 1, 1)}
        _, base = ro.block(v, p, allowed, seen)
        self.assertEqual(seen, allowed)
        np.testing.assert_array_equal(base, [63, 64, 1])
        with (
            TemporaryDirectory() as tmp,
            patch.object(ro.ct, "CACHE", Path(tmp)),
            self.assertRaises(FileNotFoundError),
        ):
            ro.cached("absent", "10-20", sparse=True)

    def test_all_offsets_known_ramp_and_detected_mutations(self):
        row = {"id": "ramp", "origin": [5, 7], "shape": [8, 10]}
        ledger = {"chunks_zyx": [[0, 0, 0]], "context_rc": [0, 0, 64, 64]}
        vol = Mock(shape=(64, 64, 64))
        volume = np.broadcast_to(
            4 * np.arange(64, dtype="u1")[:, None, None], vol.shape
        )
        vol.box.side_effect = lambda start, size: volume[
            tuple(slice(s, s + n) for s, n in zip(start, size, strict=True))
        ]
        idx = np.arange(13, 97).reshape(21, 4).mean(1)
        offset = (idx - 54) * 2.399 / 9.362
        np.testing.assert_allclose(offset, ro.DEPTH, rtol=1e-14)
        expected = np.rint(4 * (30 - offset)).astype("u1")
        r, c = np.indices((8, 10))
        xyz = np.stack([8 + (c + 7.5) * 0.4, 12 + (r + 5.5) * 0.6, 30 + r * 0])
        data = {
            "stack": np.broadcast_to(expected[:, None, None], (21, 8, 10)).copy(),
            "xyz": xyz.astype("f4"),
            "support": np.ones((8, 10), "u1"),
        }

        def run():
            return ro.verify_field(row, data, ledger, vol, surface())

        result = run()
        self.assertEqual(result["ct_mismatches"], 0)
        self.assertEqual(result["xyz_other_differences"], 0)
        self.assertEqual(result["different_at_zero_offset_vs_layer_10"], 80)
        self.assertEqual(result["different_with_reversed_normal_first_20"], 1600)
        data["stack"][7, 0, 0] += 5
        data["xyz"][0, 0, 0] = np.nextafter(np.float32(11), np.float32(12))
        changed = run()
        self.assertEqual(changed["ct_mismatches"], 1)
        self.assertEqual(changed["max_byte_difference"], 5)
        self.assertEqual(changed["xyz_other_differences"], 1)
        data["support"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "Geometry"):
            run()


if __name__ == "__main__":
    unittest.main()
