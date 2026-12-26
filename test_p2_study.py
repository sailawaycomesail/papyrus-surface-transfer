"""Public-data-independent checks of the P2 geometry, detector blend and scoring."""

import unittest
from itertools import product

import numpy as np
from continuous_blend import merge
from nine_overlap import windows

from p2_cpu import blend
from p2_eval import panel, table
from p2_render import UM, coordinates, frame, pool, rays


class Bins(unittest.TestCase):
    def test_half_depth(self):
        raw = np.broadcast_to(
            np.arange(118, dtype=np.uint8)[:, None, None], (118, 128, 128)
        )
        a = pool(raw)
        np.testing.assert_array_equal(a[:, 0, 0], np.arange(18, 99, 4))
        self.assertEqual(UM[10], 0)
        np.testing.assert_allclose(
            (np.arange(17, 101).reshape(21, 4).mean(1) - 58.5) * 2.215, UM
        )
        empty = np.zeros_like(raw)
        empty[:17] = 255
        empty[101:] = 255
        self.assertFalse(pool(empty).any())
        for x in [raw[1:], raw.astype(np.int8), raw[:, :, :127]]:
            with self.assertRaises(ValueError):
                pool(x)

    def test_quarter_cells(self):
        a = np.arange(6 * 6 * 3).reshape(6, 6, 3)
        np.testing.assert_array_equal(rays(a), a[1:-1, 1:-1])
        for y, x in product([-1, 1], repeat=2):
            expected = (
                9 * a[1, 1] + 3 * a[1 + y, 1] + 3 * a[1, 1 + x] + a[1 + y, 1 + x]
            ) / 16.0
            np.testing.assert_allclose(rays(a, y / 4, x / 4)[0, 0], expected)

    def test_holes_and_edges(self):
        y, x = np.indices((36, 36))
        g = np.stack((100 + y * 5, 200 + x * 5, np.full_like(x, 100)), axis=-1).astype(
            "<f4"
        )
        p, n, m = frame(g, [10, 10], "coarse")
        self.assertTrue(m.all())
        np.testing.assert_allclose(p[1, 1], [110.5, 210.5, 100.0])
        np.testing.assert_allclose(n[1, 1], [0, 0, 1], atol=1e-12)
        g[12, 13] = -1
        a, good = coordinates(g, [-1, 0.2, 11.9, 12.5], [12.5, 15, 35])
        self.assertFalse(good[0].any())
        self.assertFalse(good[:, 2].any())
        self.assertFalse(good[2:, 0].any())
        self.assertTrue(good[1, 0])
        np.testing.assert_array_equal(a[~good], 0)
        self.assertFalse(frame(g, [10, 10], "mid")[2][50, 55])
        self.assertFalse(frame(g, [0, 0], "mid")[2][:2].any())


class Windows(unittest.TestCase):
    def setUp(self):
        self.ori = [(128, 0), (0, 0), (0, 128), (128, 128)]
        self.valid = np.ones((4, 2, 128, 128), bool)
        self.valid[1, 0, 7:10] = False
        self.valid[3, 1, 56:80] = False
        rng = np.random.default_rng(198)
        self.values = {
            k: rng.random((2, 2, 128, 128), dtype=np.float32) for k in windows(self.ori)
        }
        self.taper = rng.random((128, 128), dtype=np.float32) + 0.01

    def test_independent_windows(self):
        maps, count = blend(self.ori, self.valid, self.values, self.taper)
        for i, (r, c) in enumerate(self.ori):
            ids = sorted(
                k for k in self.values if abs(k[0] - r) < 128 and abs(k[1] - c) < 128
            )
            for j in range(2):
                mask = self.valid[i, j]
                for n, k in enumerate(["base", "turn"]):
                    p = np.stack([self.values[o][j, n] for o in ids])
                    d = merge((r, c), mask, ids, p, self.taper)
                    np.testing.assert_array_equal(
                        maps[k][i, j], np.where(mask, d["score"], 0)
                    )
                    np.testing.assert_array_equal(count[i] * mask, d["count"])
                np.testing.assert_array_equal(
                    maps["isolated"][i, j], self.values[(r, c)][j, 0] * mask
                )
        np.testing.assert_array_equal(
            maps["paired"], (maps["base"] + maps["turn"]) * 0.5
        )
        self.assertEqual(set(np.unique(count)), {1, 2, 4})

    def test_bad_predictions(self):
        for key in [None, np.inf, np.nan, -0.2, 1.1]:
            v = {k: q.copy() for k, q in self.values.items()}
            if key is None:
                v.popitem()
            else:
                v[0, 0][0, 0, 0, 0] = key
            with self.assertRaises(ValueError):
                blend(self.ori, self.valid, v, self.taper)

    def test_sparse_context(self):
        origins = self.ori[:3]
        v = {k: self.values[k] for k in windows(origins)}
        self.assertEqual(len(v), 5)
        _, c = blend(origins, self.valid[:3], v, self.taper)
        self.assertEqual(c.max(), 3)
        self.assertFalse((c == 0).any())


class Ranks(unittest.TestCase):
    def test_ties_and_single_class(self):
        y = np.array([False, True, True, False])
        a = np.array([0.2, 0.2, 0.8, 0.2], dtype=np.float32)
        out = table(y, {"a": a}, np.ones(4, bool))
        self.assertAlmostEqual(out["a"]["ap"], 0.75)
        self.assertAlmostEqual(out["a"]["auroc"], 0.75)
        for sel in (y, ~y, y & ~y):
            self.assertIsNone(table(y, {"a": a}, sel)["a"]["ap"])

    def test_omissions(self):
        y = np.array(
            [[False, True], [True, True], [False, False], [False, True]], bool
        )[:, None]
        maps = {k: y.astype(np.float32) for k in ("base", "turn", "paired", "isolated")}
        maps["base"][0] = 0.5
        data = panel(
            y, maps, np.ones_like(y), np.arange(1, 5), [(0, 128 * i) for i in range(4)]
        )
        self.assertEqual(data["within"]["ap"]["mixed"], 2)
        self.assertEqual(data["within"]["ap"]["up"], 1)
        self.assertEqual(data["within"]["ap"]["same"], 1)
        self.assertEqual(data["omitting"][0]["base"]["ap"], 1)
        self.assertEqual(data["pooled"]["positives"], 4)


if __name__ == "__main__":
    unittest.main()
