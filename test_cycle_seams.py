"""Synthetic checks for the sparse 128-pixel grid diagnostics."""

import json
import unittest

import numpy as np

from cycle_seams import jumps, summarize


def dense(origins, valid, scores):
    """Independent full-canvas differences, leaving missing tiles as NaN."""
    canvas = np.full(np.max(origins, axis=0) + 128, np.nan)
    for (r, c), v, x in zip(origins, valid, scores, strict=True):
        canvas[r : r + 128, c : c + 128] = np.where(v, x, np.nan)
    out = {}
    for offset in (0, 32, 64, 96):
        n = edge = flanks = 0
        for view in (canvas, canvas.T):
            d = np.abs(np.diff(view, axis=0))
            for k in range(offset or 128, len(view) - 16, 128):
                a, b, c = d[[k - 17, k - 1, k + 15]]
                keep = np.isfinite(a + b + c)
                n += int(keep.sum())
                edge += float(b[keep].sum())
                flanks += float((a[keep] + c[keep]).sum()) / 2
        out[str(offset)] = {"n": n, "edge": edge, "flanks": flanks}
    return out


class TestSeams(unittest.TestCase):
    def test_sparse_two_axis_agreement(self):
        from eight_controls import jumps as previous

        origins = [(128, 256), (0, 0), (128, 0), (0, 128), (256, 0)]
        rng = np.random.default_rng(329)
        x = rng.random((len(origins), 128, 128), dtype=np.float32)
        v = rng.random(x.shape) > 0.08
        x[~v] = np.nan
        got = jumps(origins, v, x)
        self.assertEqual(got, dense(origins, v, x))
        n, sums = previous(origins, v, {"test": x})
        a, b, c = sums[0]
        self.assertEqual(got["0"], {"n": n, "edge": b, "flanks": (a + c) / 2})
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)

    def test_affine_ramp_and_sparse_gap(self):
        origins = [(0, 0), (0, 128), (0, 384), (128, 0)]
        y, x = np.indices((128, 128))
        a = np.array([2 * (y + r) + (x + c) for r, c in origins], "f4")
        raw = jumps(origins, np.ones_like(a, bool), a)
        self.assertEqual(raw["0"], {"n": 256, "edge": 384, "flanks": 384})
        for key in ("32", "64", "96"):
            self.assertEqual(raw[key], {"n": 1024, "edge": 1536, "flanks": 1536})
        self.assertTrue(all(row["ratio"] == 1 for row in summarize([raw]).values()))

    def test_each_of_six_pixels_needed_and_axes_equivalent(self):
        for k in (32, 64, 96):
            a = np.zeros((1, 128, 128), "f4")
            a[:, :, k:] = 1
            v = np.ones_like(a, bool)
            for i, offset in enumerate((-17, -16, -1, 0, 15, 16)):
                v[0, i, k + offset] = False
            a[~v] = np.inf
            row = jumps([(0, 0)], v, a)
            col = jumps([(0, 0)], v.transpose(0, 2, 1), a.transpose(0, 2, 1))
            self.assertEqual(row, col)
            self.assertEqual(row[str(k)], {"n": 250, "edge": 122, "flanks": 0})
            self.assertEqual(row["0"]["n"], 0)
            self.assertIsNone(summarize([row])[str(k)]["ratio"])

    def test_pooled_ratio_uses_sums_and_handles_empty_support(self):
        x = np.zeros((1, 128, 128), "f4")
        x[0, 0, [16, 32, 48]] = [1, 2, 3]
        v = np.ones_like(x, bool)
        a = jumps([(0, 0)], v, x)
        x[0, 0, [16, 32, 48]] = [4, 1, 4]
        b = jumps([(0, 0)], v, x)
        combined = summarize([a, b])
        self.assertEqual(
            combined["32"], {"n": 512, "edge": 3, "flanks": 6, "ratio": 0.5}
        )
        empty = jumps([(0, 0)], ~v, x)
        self.assertEqual(summarize([empty]), summarize([]))
        self.assertIsNone(summarize([empty])["32"]["ratio"])

    def test_invalid_inputs(self):
        x = np.ones((1, 128, 128), "f4")
        v = x.astype(bool)
        for bad in ([], [(False, 0)], [(-128, 0)], [(0, 64)], [(0.0, 0)], [(0,)]):
            with self.assertRaises(ValueError):
                jumps(bad, v, x)
        with self.assertRaises(ValueError):
            jumps([(0, 0)] * 2, v.repeat(2, 0), x.repeat(2, 0))
        for mask, scores in (
            (v[0], x),
            (x, x),
            (v, x.astype(float)),
            (v, x[:, 1:]),
            (v, x * np.nan),
        ):
            with self.assertRaises(ValueError):
                jumps([(0, 0)], mask, scores)
        with self.assertRaises(ValueError):
            summarize([{}])
        raw = jumps([(0, 0)], v, x)
        raw["32"]["flanks"] = np.nan
        with self.assertRaises(ValueError):
            summarize([raw])
