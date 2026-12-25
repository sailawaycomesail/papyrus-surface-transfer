"""Offline, synthetic checks of the December export and Villa hole semantics."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from mesh import save_grid
from ray_villa import choose, map_support, native, verify_export

BINARY = os.environ.get("PITCH_VILLA_BINARY")


class ExportTests(TestCase):
    def test_post_hoc_selection_uses_decline_then_full_id(self):
        def row(a, b):
            return {"native": {"reversed": a}, "guard": {"reversed": b}}

        sites = {
            "A/k-2": row(8, 3),
            "A/k-1": row(6, 1),
            "A/k-3": row(90, 86),
            "B/t-1": row(1, 0),
        }
        self.assertEqual(choose(sites), {"A": "A/k-1", "B": "B/t-1"})

    def test_interior_and_trailing_cell_choice(self):
        valid = np.ones((6, 9), bool)
        valid[2, 3] = False
        valid[-1, -1] = False
        cells, raster = map_support(valid)
        expected = np.ones((5, 8), bool)
        expected[1:3, 2:4] = False
        expected[-1, -1] = False
        np.testing.assert_array_equal(expected, cells)
        result = np.ones_like(valid)
        result[1:3, 2:4] = False
        result[-2:, -2:] = False
        np.testing.assert_array_equal(result, raster)
        self.assertEqual((valid & ~raster).sum(), 6)

    def test_zero_sampling_plane_holes_and_signed_directions(self):
        r, c = np.indices((4, 7), dtype=float)
        p = np.stack([r + 2, c + 3, r * 0 + 5], -1)
        n = np.zeros_like(p)
        n[..., 2] = 1
        valid = np.ones(r.shape, bool)
        valid[1, 2] = False
        quad = map_support(valid)[0]
        a = {
            "valid": valid.astype("u1"),
            "quad_ok": quad.astype("u1"),
            "stack": np.broadcast_to(
                np.arange(21, dtype="u1")[:, None, None], (21, *r.shape)
            ).copy(),
            "xyz": np.where(valid[..., None], p, -1).transpose(2, 0, 1).astype("f4"),
            "normal": np.where(valid[..., None], n, 0).transpose(2, 0, 1).astype("f4"),
        }
        a["stack"][:, ~valid] = 0
        a["plane10"] = a["stack"][10].copy()
        depths = (np.arange(-10, 11) + 0.125) * 9.596 / 8.64
        # A valid ray can contain all zeros. Geometry alone determines its mask.
        a["stack"][:, 0, 0] = 0
        a["plane10"][0, 0] = 0
        _, err = verify_export(a, p, n, quad, valid, depths)
        self.assertEqual(err, 0)
        for key, idx, change in [
            ("normal", (2, 0, 1), -1),
            ("xyz", (2, 2, 2), 5 + depths[10]),
            ("xyz", (0, 1, 2), 0),
            ("stack", (5, 1, 2), 7),
            ("plane10", (3, 4), 12),
            ("quad_ok", (0, 0), 0),
        ]:
            bad = {**a, key: a[key].copy()}
            bad[key][idx] = change
            with self.assertRaises(ValueError):
                verify_export(bad, p, n, quad, valid, depths)

    @skipUnless(BINARY, "Set PITCH_VILLA_BINARY to exercise the native bridge")
    def test_non_square_native_round_trip(self):
        r, c = np.indices((11, 17), dtype=np.float32)
        xyz = np.stack([40 + 3 * c, 30 + 2 * r, 60 + r + c], -1)
        valid = np.ones(r.shape, bool)
        valid[7, 8] = False
        xyz[~valid] = -1
        with TemporaryDirectory() as temp:
            grid = Path(temp) / "test.tifxyz"
            save_grid(
                grid,
                xyz,
                {"format": "tifxyz", "type": "seg", "scale": [1.0, 1.0]},
                {"bbox": [xyz[valid].min(0).tolist(), xyz[valid].max(0).tolist()]},
            )
            result = native(BINARY, grid, xyz, valid)
        self.assertEqual(result["holes"], 1)
        self.assertEqual(result["additional_integer_gaps"], 3)
        self.assertEqual(result["first_additional_gap_rc"], [6, 7])
        self.assertEqual(result["max_center_error_voxels"], 0)
