"""Synthetic March geometry, mask, CT and export tests. No scan cache or network."""

import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import ray_fine as fine

KEY = "20260225160055"
CONTROL = "20260226000000"
ORIGIN = (32, 32)


def grid(tilt=0.0, gap=80):
    r, c = np.indices((40, 40))
    # A ridge at control column 3. The piecewise planar surface is continuous.
    xyz = np.stack(
        [512 + gap * c, 512 + gap * r, 400 - tilt * gap * np.abs(c - 3)], axis=-1
    )
    return xyz.astype(np.float32)


class Volume:
    shape = fine.SHAPE

    def __init__(self):
        self.seen = set()

    def chunk(self, k):
        self.seen.add(k)
        z = ((k[0] * 64 + np.arange(64)) % 256).astype(np.uint8)
        return np.broadcast_to(z[:, None, None], (64,) * 3)


class FineTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(
            patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("Unexpected network request"),
            )
        )
        self.enterContext(patch.object(fine.ct, "CACHE", self.root / "ct"))
        self.enterContext(
            patch.dict(os.environ, {"RAY_GRID_CACHE": str(self.root / "grid")})
        )
        self.codes = np.full((39, 39), fine.OPEN, dtype=np.uint8)
        self.enterContext(
            patch.object(
                fine, "lattice", return_value=(None, None, self.codes, [800, 800])
            )
        )

    def mock_grid(self, g):
        return patch.object(fine, "fine_grid", return_value=(g, "synthetic", {}))

    def test_two_physical_scales_same_centers(self):
        r, c = np.indices((256, 256))
        for segment, gap, step in [(KEY, 80, 0.0125), (CONTROL, 20, 0.05)]:
            with self.subTest(segment=segment), self.mock_grid(grid(gap=gap)):
                m, p, n, q, v = fine.geometry(segment, ORIGIN, radius=1)
                self.assertEqual(m["dense_step"], step)
                self.assertEqual(m["shape_rc"], [256, 256])
                self.assertEqual(m["depth_voxels"], [-1, 0, 1])
                self.assertEqual(p.shape, (256, 256, 3))
                self.assertEqual(q.shape, (255, 255))
                self.assertTrue(q.all() and v.all())
                np.testing.assert_allclose(p[..., 0], 640.5 + c, atol=1e-10, rtol=0)
                np.testing.assert_allclose(p[..., 1], 640.5 + r, atol=1e-10, rtol=0)
                np.testing.assert_allclose(p[..., 2], 400, atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    n, np.broadcast_to([0.0, 0.0, -1.0], n.shape), atol=1e-10, rtol=0
                )
                # The centroid of each group of four follows the v2.8 centered UV rule.
                centers = p[:, :, 0].reshape(64, 4, 64, 4).mean(axis=(1, 3))
                expected = 512 + 4 * (32 + np.arange(64) + 0.5)
                np.testing.assert_allclose(
                    centers, np.broadcast_to(expected, (64, 64)), atol=1e-10, rtol=0
                )

    def test_shifted_guard_agrees_including_boundary(self):
        with self.mock_grid(grid(tilt=0.28)):
            m, p, n, q, v = fine.geometry(KEY, ORIGIN)
            _, p2, n2, q2, v2 = fine.geometry(KEY, (33, 33))
            _, p0, n0, _, _ = fine.geometry(KEY, ORIGIN, method="native")
        self.assertGreater(m["changed_rays"], 0)
        self.assertGreater(m["max_move_voxels"], 0.5)
        self.assertLessEqual(np.linalg.norm(n - n0, axis=-1).max() * 10, 1)
        self.assertTrue(v.any() and (~v).any())
        np.testing.assert_array_equal(p, p0)
        for a, b in [(p, p2), (n, n2), (q, q2), (v, v2)]:
            np.testing.assert_array_equal(a[4:, 4:], b[:-4, :-4], strict=True)

    def test_physical_uses_four_dense_pixels(self):
        with self.mock_grid(grid(tilt=0.15)):
            m, p, n, _, _ = fine.geometry(KEY, ORIGIN, method="physical", radius=1)
        self.assertEqual(m["tangent_radius_pixels"], 4)
        i, j = 125, 111
        a = np.cross(p[i + 4, j] - p[i - 4, j], p[i, j + 4] - p[i, j - 4])
        np.testing.assert_allclose(n[i, j], a / np.linalg.norm(a), rtol=0, atol=1e-14)

    def test_full_incident_ring(self):
        d = fine.PAD
        q = np.ones((fine.SIDE + 2 * d - 1,) * 2, dtype=bool)
        q[d - 1, d + 12] = False
        q[d + 255, d + 255] = False
        q[d + 14, d + 15] = False
        q[d - 2, d + 40] = False  # outside the incident ring
        core, v = fine.masks(q)
        self.assertEqual(np.argwhere(~core).tolist(), [[14, 15]])
        self.assertEqual(
            np.argwhere(~v).tolist(),
            [[0, 12], [0, 13], [14, 15], [14, 16], [15, 15], [15, 16], [255, 255]],
        )
        with self.assertRaisesRegex(ValueError, "No valid"):
            fine.masks(np.zeros_like(q))

    def test_sampled_chunks_exclude_invalid_rays(self):
        p = np.array([[[63.5, 63.5, 63.5], [800, 800, 800]]])
        n = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]])
        valid = np.array([[True, False]])
        keys = fine.footprint(p, n, valid, [-1, 0, 1])
        self.assertEqual(keys, list(map(list, product((0, 1), repeat=3))))
        with self.assertRaisesRegex(ValueError, "leaves"):
            fine.footprint(p - [0, 0, 63], n, valid, [-1, 0, 1])

    def test_export_and_validity_on_artificial_ct(self):
        vol = Volume()
        blocked = np.ones((275, 275), bool)
        blocked[9, 15] = False
        blocked[44, 59] = False
        with (
            self.mock_grid(grid()),
            patch.object(fine, "open_march", return_value=vol),
            patch.object(fine.ray_guard, "certified", return_value=blocked),
        ):
            data = fine.render(KEY, ORIGIN, method="native", radius=1)
        meta, stack, p, n, q, v = data
        self.assertEqual(meta["failed_exterior_quads_rc"], [[-1, 5]])
        self.assertEqual(meta["valid_pixels"], 256**2 - 6)
        self.assertEqual(set(map(tuple, meta["chunks_zyx"])), vol.seen)
        self.assertEqual(meta["stack_sha256"], fine.digest(stack))
        self.assertTrue((stack[:, ~v] == 0).all())
        for i, plane in enumerate(stack):
            self.assertTrue((plane[v] == (401 - i) % 256).all())
        out = self.root / "example"
        doc = fine.export(out, data)
        self.assertEqual(json.loads((out / "map.json").read_bytes()), doc)
        self.assertEqual((out / "DATA.md").read_bytes(), fine.CREDITS.read_bytes())
        dense, header = fine.load_grid(out / doc["dense_grid"])
        self.assertEqual(header["scale"], [1, 1])
        self.assertEqual(header["uuid"], Path(doc["dense_grid"]).stem)
        np.testing.assert_array_equal(dense[v], p[v].astype(np.float32), strict=True)
        self.assertTrue((dense[~v] == -1).all())
        out_n = np.moveaxis(tifffile.imread(out / "normal.tif"), 0, -1)
        self.assertTrue((out_n[~v] == 0).all())
        np.testing.assert_array_equal(out_n[v], n[v].astype(np.float32), strict=True)
        for key, expect in (
            ("stack", stack),
            ("surface", stack[1]),
            ("xyz", dense.transpose(2, 0, 1)),
            ("valid", v.astype("u1")),
            ("quad_ok", q.astype("u1")),
        ):
            result = tifffile.imread(out / (key + ".tif"))
            np.testing.assert_array_equal(result, expect, strict=True)
            self.assertEqual(
                fine.digest(result), doc["files"][key + ".tif"]["array_sha256"]
            )
        with self.assertRaisesRegex(ValueError, "new output"):
            fine.export(out, data)

    def test_validation_and_no_fallback(self):
        with self.assertRaisesRegex(ValueError, "Missing original"):
            fine.geometry(KEY, ORIGIN)
        for args in (
            {"radius": 0},
            {"radius": 55},
            {"radius": True},
            {"method": "other"},
        ):
            with self.assertRaises(ValueError):
                fine.geometry(KEY, ORIGIN, **args)
        with self.mock_grid(grid()):
            with self.assertRaisesRegex(ValueError, "SCROLL_CACHE"):
                fine.render(KEY, ORIGIN, radius=1)
            with self.assertRaisesRegex(ValueError, "halo"):
                fine.geometry(KEY, (0, 0))
            self.codes[1, 1] = 0
            with self.assertRaisesRegex(ValueError, "Blocked"):
                fine.geometry(KEY, ORIGIN)
        self.codes[:] = fine.OPEN
        g = grid()
        g[1, 1] = -1
        with self.mock_grid(g), self.assertRaisesRegex(ValueError, "Hole"):
            fine.geometry(KEY, ORIGIN)
        with (
            self.mock_grid(np.zeros_like(g)),
            self.assertRaisesRegex(ValueError, "Degenerate"),
        ):
            fine.geometry(KEY, ORIGIN)

    def test_cli_no_accidental_network(self):
        with (
            self.mock_grid(grid()),
            patch.object(fine, "open_march", side_effect=AssertionError("CT access")),
        ):
            with (
                patch.object(
                    sys,
                    "argv",
                    ["ray_fine.py", KEY, "32", "32", "--check", "--radius", "1"],
                ),
                redirect_stdout(StringIO()) as out,
            ):
                fine.main()
            self.assertEqual(json.loads(out.getvalue())["valid_pixels"], 65536)
            for args in [[], ["--fet"], ["--fetch", "--cache-only"]]:
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["ray_fine.py", KEY, "32", "32", str(self.root / "new"), *args],
                    ),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit) as stop,
                ):
                    fine.main()
                self.assertEqual(stop.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
