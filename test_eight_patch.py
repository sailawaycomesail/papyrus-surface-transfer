"""Offline tests for PHerc0841 patch placement, masks, metadata and readback."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

import eight_patch as ep
from mesh import load_grid


class PatchTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch(
                "requests.Session.request",
                side_effect=AssertionError("Unexpected network read"),
            )
        )
        self.scan = self.enterContext(
            patch.object(
                ep.render, "scan", side_effect=AssertionError("No raw CT in tests")
            )
        )
        self.seg = ep.eg.SEGMENTS[0]
        self.origin = ep.EXAMPLES[self.seg]
        self.out = self.root / "field"

    def synthetic(self):
        info, frame = ep.geometry(self.seg, self.origin)
        info["chunk_sha256_zyx"] = {
            ",".join(map(str, idx)): "a" * 64 for idx in info["chunks_zyx"]
        }
        stack = np.broadcast_to(
            np.arange(21, dtype="u1")[:, None, None], (21, 128, 128)
        ).copy()
        stack[:, ~frame[3]] = 0
        return info, stack, frame

    def test_all_grids_and_absolute_centers(self):
        for s, origin in ep.EXAMPLES.items():
            g, off = ep.grid(s)
            self.assertEqual(off.shape, ep.eg.SHAPES[s])
            info, (p, n, ok, valid) = ep.geometry(s, origin)
            self.assertEqual(info["outside_fine_controls_with_halo"], 0)
            self.assertEqual(info["valid_pixels"], int(valid.sum()))
            self.assertAlmostEqual(info["depth_um"][10], 1.2015)
            np.testing.assert_allclose(
                np.diff(info["depth_voxels"]), 9.612 / 9.366, rtol=1e-13
            )
            for i, j in [(0, 0), (3, 89), (127, 127)]:
                r, c = (np.array(origin) + [i, j] + 0.5) / 5
                a, b = int(r), int(c)
                u, v = r - a, c - b
                expected = np.einsum(
                    "i,j,ijk->k", [1 - u, u], [1 - v, v], g[a : a + 2, b : b + 2]
                )
                np.testing.assert_allclose(p[i, j], expected, rtol=0, atol=1e-10)
            self.assertEqual(ok.shape, (127, 127))
            np.testing.assert_allclose(
                np.linalg.norm(n, axis=-1), 1, rtol=0, atol=1e-12
            )
        self.scan.assert_not_called()

    def test_non_aligned_overlap_and_method_independent_xyz(self):
        r, c = self.origin
        _, a = ep.geometry(self.seg, [r, c], "guard")
        _, b = ep.geometry(self.seg, [r + 1, c + 3], "guard")
        np.testing.assert_array_equal(a[0][1:, 3:], b[0][:-1, :-3])
        np.testing.assert_allclose(a[1][1:, 3:], b[1][:-1, :-3], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(a[3][1:, 3:], b[3][:-1, :-3])
        for k in ("wide", "smooth", "native"):
            _, raw = ep.geometry(self.seg, self.origin, k)
            np.testing.assert_array_equal(raw[0], a[0])

    def test_invalid_roster_and_overwrite_fail_before_scan(self):
        for s, o, m in [
            ("?", self.origin, "guard"),
            (self.seg, [0, 0], "guard"),
            (self.seg, [20, 20], "guard"),
            (self.seg, [20, -1], "native"),
            (self.seg, [9999, 1], "wide"),
            (self.seg, [1.2, 2], "smooth"),
            (self.seg, self.origin, "raw"),
        ]:
            with self.assertRaises(ValueError):
                ep.run(s, o, self.out, method=m)
            self.assertFalse(self.out.exists())
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            ep.run(self.seg, self.origin, self.out, fetch=True)
        self.scan.assert_not_called()

    def test_extrapolated_control_requires_opt_in_before_read(self):
        g, off = ep.grid(self.seg)
        lo, _ = ep.rect(self.origin, ep.eg.SCALE)
        off[tuple(lo)] = True
        with patch.object(ep, "grid", return_value=(g, off)):
            self.assertEqual(
                ep.run(self.seg, self.origin)["outside_fine_controls_with_halo"], 1
            )
            with self.assertRaisesRegex(ValueError, "Outside fine CT"):
                ep.run(self.seg, self.origin, self.out)
        self.scan.assert_not_called()

    def test_donor_readback_using_synthetic_intensity(self):
        info, stack, frame = self.synthetic()
        result = ep.export(
            self.out, info, stack, frame, os.environ.get("PITCH_VILLA_BINARY")
        )
        self.assertEqual(json.loads((self.out / "map.json").read_bytes()), result)
        grid, m = load_grid(self.out / result["dense_grid"])
        self.assertEqual(m["scale"], [1.0, 1.0])
        xyzn = tifffile.imread(self.out / "normal.tif").transpose(1, 2, 0)
        np.testing.assert_array_equal(tifffile.imread(self.out / "stack.tif"), stack)
        np.testing.assert_array_equal(
            tifffile.imread(self.out / "plane10.tif"), stack[10]
        )
        np.testing.assert_array_equal(tifffile.imread(self.out / "valid.tif"), frame[3])
        np.testing.assert_array_equal(
            tifffile.imread(self.out / "quad_ok.tif"), frame[2]
        )
        v = frame[3]
        self.assertTrue(v.any() and (~v).any())
        np.testing.assert_array_equal(grid[v], frame[0][v].astype("f4"))
        np.testing.assert_array_equal(xyzn[v], frame[1][v].astype("f4"))
        self.assertTrue((grid[~v] == -1).all() and not xyzn[~v].any())

    def test_corrupt_chunk_masks_or_depth_leave_no_output(self):
        info, stack, frame = self.synthetic()
        for k, v in (
            ("chunk_sha256_zyx", {}),
            ("valid_pixels", 0),
            ("depth_voxels", list(reversed(info["depth_voxels"]))),
        ):
            with self.assertRaises(ValueError):
                ep.export(self.out, {**info, k: v}, stack, frame)
            self.assertFalse(self.out.exists())
        stack[:, ~frame[3]] = 1
        with self.assertRaisesRegex(ValueError, "zero"):
            ep.export(self.out, info, stack, frame)
        self.assertFalse(self.out.exists())

    def test_synthetic_bundle_detects_tampering(self):
        with self.assertRaisesRegex(ValueError, "Different example"):
            ep.verify_examples(b"invalid")

    def test_interrupted_output_is_discarded(self):
        info, stack, frame = self.synthetic()
        with (
            patch.object(ep, "save_grid", side_effect=OSError("simulated error")),
            self.assertRaisesRegex(OSError, "simulated"),
        ):
            ep.export(self.out, info, stack, frame)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.iterdir()))

    def test_published_examples_verify_offline(self):
        released = (ep.eg.ROOT / "examples.zip").read_bytes()
        ep.verify_examples(released, os.environ.get("PITCH_VILLA_BINARY"))
        self.scan.assert_not_called()

    def test_bad_names_and_partial_origin_do_not_stage_a_folder(self):
        info, stack, frame = self.synthetic()
        for updates in (
            {"segment": "unknown"},
            {"origin_rc": [1]},
            {"origin_rc": [0, False]},
        ):
            with self.assertRaises(ValueError):
                ep.export(self.out, {**info, **updates}, stack, frame)
        self.assertFalse(self.out.exists())
