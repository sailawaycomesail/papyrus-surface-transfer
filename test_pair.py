"""Offline detector workflow checks, with optional pinned CPU inference."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

import pair


def taper():
    a = np.hanning(128)
    return np.maximum(np.outer(a, a) / a.max() ** 2, 0.001).astype("f4")


def dummy(x):
    return x[:, 4:6].astype(np.float32) / 255


def write(path, a, **kwargs):
    tifffile.imwrite(path, a, photometric="minisblack", metadata=None, **kwargs)


class TestPair(unittest.TestCase):
    def test_edge_schedule_and_probabilities(self):
        shape = (199, 229)
        stack = np.random.default_rng(543).integers(
            1, 256, (21, *shape), dtype=np.uint8
        )
        ok, coords, plan = pair.prepare(stack)
        expected = [(r, c) for r in (0, 64, 71) for c in (0, 64, 101)]
        self.assertEqual(coords, expected)
        self.assertEqual(plan["forward_passes"], 18)
        weights = taper()

        # Prediction depends on the window's origin, making averaging observable.
        def probe(x):
            return np.broadcast_to(dummy(x)[:, :, :1, :1], (1, 2, 128, 128))

        arrays = pair.combine(stack, ok, coords, weights, probe)
        a, b = arrays["baseline"], arrays["turn"]
        self.assertEqual(arrays["coverage"].max(), 9)
        self.assertEqual(arrays["coverage"].min(), 1)
        for y, x in ((0, 0), (198, 228), (71, 101), (127, 127), (34, 181)):
            used = [
                (r, c) for r, c in expected if 0 <= y - r < 128 and 0 <= x - c < 128
            ]
            w = [float(weights[y - r, x - c]) for r, c in used]
            scores = [stack[4:6, r, c] / 255.0 for r, c in used]
            direct = np.average(scores, weights=w, axis=0)
            np.testing.assert_allclose([a[y, x], b[y, x]], direct, atol=2e-7, rtol=0)
            self.assertEqual(arrays["coverage"][y, x], len(used))
        np.testing.assert_array_equal(arrays["paired"], (a + b) * 0.5)
        np.testing.assert_array_equal(arrays["disagreement"], np.abs(a - b))

    def test_rectangular_mosaic_matches_study_blend(self):
        from p2_cpu import blend

        origins = [(0, 0), (0, 128), (128, 0), (128, 128)]
        rng = np.random.default_rng(78)
        x = rng.integers(1, 256, size=(21, 256, 256), dtype="u1")
        ok, coords, _ = pair.prepare(x, rng.random((256, 256)) > 0.08)
        values = {q: rng.random((1, 2, 128, 128), dtype="f4") for q in coords}
        gated = np.stack([ok[r : r + 128, c : c + 128] for r, c in origins])[:, None]
        expected, count = blend(origins, gated, values, taper())
        preds = iter(values.values())
        actual = pair.combine(x, ok, coords, taper(), lambda tile: next(preds))
        for i, (r, c) in enumerate(origins):
            region = np.s_[r : r + 128, c : c + 128]
            for name, key in (
                ("baseline", "base"),
                ("turn", "turn"),
                ("paired", "paired"),
            ):
                np.testing.assert_array_equal(
                    np.nan_to_num(actual[name][region]), expected[key][i, 0]
                )
            np.testing.assert_array_equal(
                actual["coverage"][region], count[i] * ok[region]
            )

    def test_mask_before_scoring_and_dropout(self):
        stack = np.full((21, 128, 256), 37, "u1")
        stack[2:19, :, :128] = 0
        stack[18, 0, 128] = 0
        stack[2:18, 0, 129] = 0
        valid = np.ones((128, 256), bool)
        valid[18, 180] = False
        ok, coords, plan = pair.prepare(stack, valid)
        self.assertEqual(plan["blank_windows_skipped"], 1)
        self.assertEqual(plan["signal_excluded_inside_mask"], 128**2)
        self.assertEqual(plan["mask_excluded"], 1)
        self.assertTrue(ok[0, 128] and ok[0, 129])
        seen = []

        def inspect(x):
            r, c = coords[len(seen)]
            seen.append(c)
            self.assertFalse(x[:, :, ~ok[r : r + 128, c : c + 128]].any())
            return dummy(x)

        maps = pair.combine(stack, ok, coords, taper(), inspect)
        self.assertEqual(seen, [64, 128])
        self.assertEqual(stack[10, 18, 180], 37)
        for k, a in maps.items():
            if k in ("coverage", "valid"):
                np.testing.assert_array_equal(a > 0, ok)
            else:
                np.testing.assert_array_equal(np.isfinite(a), ok)
                self.assertTrue(np.isnan(a[~ok]).all())

    def test_bad_inputs(self):
        x = np.ones((21, 128, 128), "u1")
        for bad in [x[:20], x[:, :-1], x[:, :, :-1], x.astype("i1"), x * 0]:
            with self.assertRaises(ValueError):
                pair.prepare(bad)
        for bad in [np.ones((127, 128), bool), x[0], np.zeros((128, 128), bool)]:
            with self.assertRaises(ValueError):
                pair.prepare(x, bad)
        ok, coords, _ = pair.prepare(x)
        for bad in [np.nan, -0.1, 1.001, np.inf]:
            with self.assertRaises(ValueError):
                pair.combine(
                    x,
                    ok,
                    coords,
                    taper(),
                    lambda a, value=bad: np.full((1, 2, 128, 128), value, "f4"),
                )

    def test_tiff_plan_and_output(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "stack.tif"
            mask = Path(d) / "valid.tif"
            dest = Path(d) / "new"
            x = np.full((21, 128, 154), 23, "u1")
            write(source, x)
            v = np.ones(x.shape[1:], bool)
            v[5:8] = False
            for a in (v, v.astype("uint8"), v.astype("uint8") * 255):
                write(mask, a)
                plan = pair.run(source, None, mask)
                self.assertEqual(plan["mask"], pair.digest(v))
                self.assertEqual(plan["windows"], 2)
            arrays = pair.combine(x, *pair.prepare(x, v)[:2], taper(), dummy)
            report = pair.save(dest, arrays, plan)
            self.assertEqual(report, json.loads((dest / "pair.json").read_bytes()))
            for name, a in arrays.items():
                t = tifffile.imread(dest / f"{name}.tif")
                self.assertEqual(t.dtype, a.dtype)
                np.testing.assert_array_equal(t, a)
                self.assertEqual(
                    pair.digest(t), report["outputs"][f"{name}.tif"]["array_sha256"]
                )
            with self.assertRaises(ValueError):
                pair.save(dest, arrays, plan)
            write(mask, v.astype("uint8") * 2)
            with self.assertRaises(ValueError):
                pair.run(source, None, mask)
            for bad in (x.astype("u2"), x[:20], x[:, :120]):
                write(source, bad)
                with self.assertRaises(ValueError):
                    pair.run(source, None)
            write(source, x, extratags=[(274, "H", 1, 3, False)])
            with self.assertRaises(ValueError):
                pair.run(source, None)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and os.getenv("INK_REFERENCE_CHECKPOINT"),
        "set INK_REFERENCE_CHECKPOINT in a CPU PyTorch environment for model replay",
    )
    def test_cpu_against_two_independent_calls(self):
        import torch

        from continuous_cpu import hann
        from ink_reference import score

        checkpoint = Path(os.environ["INK_REFERENCE_CHECKPOINT"])
        x = np.random.default_rng(54).integers(0, 256, (21, 128, 128), dtype="u1")
        with tempfile.TemporaryDirectory() as d:
            source, dest = Path(d) / "example.tif", Path(d) / "prediction"
            write(source, x)
            pair.run(source, dest, checkpoint=checkpoint)
            for name, reverse in (("baseline", False), ("turn", True)):
                t = np.rot90(x, 2, axes=(1, 2)).copy() if reverse else x
                logits = score(t, d4=False, checkpoint=checkpoint)
                p = torch.sigmoid(torch.from_numpy(logits)).numpy()
                expected = (np.rot90(p, 2) if reverse else p) * hann() / hann()
                np.testing.assert_array_equal(
                    tifffile.imread(dest / f"{name}.tif"), expected
                )


if __name__ == "__main__":
    unittest.main()
