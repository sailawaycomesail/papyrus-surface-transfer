"""Offline PHerc0814 patch tests. No raw CT, model, mesh cache or labels required."""

import json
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

import pitch_patch as tool

FIRST = "20250928235954"
ORIGIN = (256, 1792)
SHIFTED = (257, 1793)


class PatchTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.enterContext(patch.object(tool.ct, "CACHE", self.root / "empty"))
        self.enterContext(
            patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("Unexpected network access"),
            )
        )

    def test_all_published_stacks_scores_and_registration(self):
        self.enterContext(
            patch.object(
                tool.ct, "Volume", side_effect=AssertionError("Raw scan access")
            )
        )
        self.enterContext(
            patch.object(tool, "run_cpu", side_effect=AssertionError("Model access"))
        )
        scores = json.loads((tool.ROOT / "scores.json").read_bytes())
        checked = set()
        with np.load(tool.ROOT / "scores.npz", allow_pickle=False) as maps:
            for key, row in tool.segments().items():
                _, grid, _, _ = tool.get_grid(tool.SAMPLE, key)
                step = 0.2 if key == "20260226000000" else 0.05
                for i, site in enumerate(row["sites"], 1):
                    name = f"{key}-{i}"
                    with self.subTest(site=name):
                        out = self.root / name
                        meta = tool.extract(key, site["origin_rc"], out, "published")
                        self.assertEqual(
                            json.loads((out / "map.json").read_bytes()), meta
                        )
                        self.assertEqual(
                            (out / "DATA.md").read_bytes(), tool.CREDITS.read_bytes()
                        )
                        self.assertEqual(meta["aligned_step"], step)
                        self.assertEqual(meta["site"], name)
                        self.assertAlmostEqual(meta["depth_um"][10], 1.1995)
                        self.assertEqual(
                            len(meta["chunks_zyx"]), len(meta["chunk_sha256_zyx"])
                        )
                        images = {}
                        for stem in ["stack", "surface", "score", "xyz", "normal"]:
                            path = out / (stem + ".tif")
                            a = tifffile.imread(path)
                            self.assertEqual(
                                tool.digest(a), meta["files"][path.name]["array_sha256"]
                            )
                            images[stem] = a
                        with np.load(
                            tool.ROOT / (name + ".npz"), allow_pickle=False
                        ) as z:
                            np.testing.assert_array_equal(
                                images["stack"], z["aligned"], strict=True
                            )
                        np.testing.assert_array_equal(
                            images["surface"], images["stack"][10], strict=True
                        )
                        np.testing.assert_array_equal(
                            images["score"],
                            maps[name][scores["order"].index("aligned")],
                            strict=True,
                        )
                        xyz, n = images["xyz"], images["normal"]
                        self.assertEqual(xyz.shape, (3, 128, 128))
                        self.assertEqual(xyz.dtype, np.float32)
                        self.assertEqual(n.shape, xyz.shape)
                        np.testing.assert_allclose(
                            np.linalg.norm(n, axis=0), 1, atol=2e-7
                        )
                        # Check both UV phase and XYZ page order against a direct four-corner sum.
                        for rc in [(0, 0), (72, 11), (127, 127)]:
                            uv = (np.asarray(site["origin_rc"]) + rc + 0.5) * step
                            r, c = np.floor(uv).astype(int)
                            u, v = uv - [r, c]
                            g = grid[r : r + 2, c : c + 2].astype(float)
                            p = (1 - u) * ((1 - v) * g[0, 0] + v * g[0, 1]) + u * (
                                (1 - v) * g[1, 0] + v * g[1, 1]
                            )
                            np.testing.assert_allclose(
                                xyz[:, *rc], p, rtol=7e-8, atol=1e-5
                            )
                        a, b = np.gradient(xyz.astype(float), axis=(1, 2))
                        dot = (np.cross(a, b, axis=0) * n).sum(axis=0)
                        self.assertTrue((dot > 0).all())
                        checked.add(name)
        self.assertEqual(len(checked), 21)
        self.assertEqual(checked, set(scores["sites"]))

    def test_geometry_only_unaligned_origin_and_cli(self):
        self.enterContext(
            patch.object(
                tool.ct, "Volume", side_effect=AssertionError("Raw scan access")
            )
        )
        with (
            patch.object(sys, "argv", ["pitch_patch.py", "--list"]),
            redirect_stdout(StringIO()) as out,
        ):
            tool.main()
        self.assertEqual(len(out.getvalue().splitlines()), 8)
        self.assertIn("256,1792", out.getvalue())
        with (
            patch.object(
                sys, "argv", ["pitch_patch.py", FIRST, "257", "1793", "--check"]
            ),
            redirect_stdout(StringIO()) as out,
        ):
            tool.main()
        meta = json.loads(out.getvalue())
        self.assertIsNone(meta["site"])
        self.assertEqual(meta["cells_start_rc"], [12, 89])
        self.assertEqual(meta["origin_rc"], list(SHIFTED))
        self.assertEqual(meta["canvas_rc"], [2340, 3480])
        with self.assertRaisesRegex(ValueError, "No published patch"):
            tool.extract(FIRST, SHIFTED, self.out, "published")
        self.assertFalse(self.out.exists())

    def test_invalid_requests_before_any_scan(self):
        self.enterContext(
            patch.object(
                tool.ct, "Volume", side_effect=AssertionError("Raw scan access")
            )
        )
        for key, origin, msg in [
            ("46527", ORIGIN, "Unknown"),
            (FIRST, (1.5, 26), "integer"),
            (FIRST, (False, 26), "integer"),
            (FIRST, (-1, 26), "nonnegative"),
            (FIRST, (0, 0), "Blocked atlas cell"),
            (FIRST, (2213, 1792), "fit in canvas"),
            (FIRST, (2212, 1792), "last interpolable"),
        ]:
            with self.subTest(origin=origin), self.assertRaisesRegex(ValueError, msg):
                tool.extract(key, origin, self.out, "cache-only")
        with self.assertRaisesRegex(ValueError, "--checkpoint and --python"):
            tool.extract(FIRST, ORIGIN, self.out, "cache-only", python=sys.executable)
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint"):
            tool.extract(
                FIRST,
                ORIGIN,
                self.out,
                "cache-only",
                python=sys.executable,
                checkpoint=tool.CREDITS,
            )
        with (
            patch.object(sys, "argv", ["pitch_patch.py", FIRST, "1", "2", "--fet"]),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as stop,
        ):
            tool.main()
        self.assertEqual(stop.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_no_overwrite_and_failure_cleanup(self):
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            tool.extract(FIRST, ORIGIN, self.out, "published")
        link = self.root / "dangling"
        link.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "new output"):
            tool.extract(FIRST, ORIGIN, link, "published")
        with (
            patch.object(tool, "save", side_effect=OSError("disk error")),
            self.assertRaisesRegex(OSError, "disk error"),
        ):
            tool.extract(FIRST, ORIGIN, self.root / "failed", "published")
        self.assertEqual(set(self.root.iterdir()), {self.out, link})

    def test_cache_miss_is_offline(self):
        with self.assertRaisesRegex(ValueError, "SCROLL_CACHE"):
            tool.extract(FIRST, ORIGIN, self.out, "cache-only")
        self.assertFalse(self.out.exists())

    def test_off_roster_fake_ct_no_checkpoint(self):
        class ConstantVolume:
            shape = tuple(tool.REG["target_shape_zyx"])

            def chunk(self, k):
                return np.full((64,) * 3, 93, np.uint8)

        with patch.object(tool.ct, "Volume", return_value=ConstantVolume()) as volume:
            meta = tool.extract(FIRST, SHIFTED, self.out, "cache-only")
        volume.assert_called_once_with("PHerc0814", "20261223201937")
        self.assertNotIn("score.tif", meta["files"])
        self.assertFalse((self.out / "score.tif").exists())
        np.testing.assert_array_equal(tifffile.imread(self.out / "stack.tif"), 93)

    def test_chunk_crossing_and_scan_bounds(self):
        p = np.array([[[63.75, 63.25, 63.5]]])
        n = np.array([[[0.0, 0.0, 1.0]]])
        self.assertEqual(tool.stencils(p, n), list(product([0, 1], repeat=3)))
        with self.assertRaisesRegex(ValueError, "leaves"):
            tool.stencils(p - [0, 0, 60], n)

    def test_changed_published_stack_and_wrong_receipt(self):
        base = self.root / "altered"
        base.mkdir()
        for name in ["study.json", "scores.json", "scores.npz"]:
            (base / name).write_bytes((tool.ROOT / name).read_bytes())
        np.savez(base / (FIRST + "-1.npz"), aligned=np.zeros((21, 128, 128), np.uint8))
        with self.assertRaisesRegex(ValueError, "differs"):
            tool.extract(FIRST, ORIGIN, self.out, "published", base=base)
        (base / "scores.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Wrong release file"):
            tool.extract(FIRST, ORIGIN, self.out, "published", base=base)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
