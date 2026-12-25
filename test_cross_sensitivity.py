"""Synthetic, public tests for threshold ties, masks and paired tile omissions."""

import unittest

import numpy as np

from cross_sensitivity import compare, pooled, ranks, sensitivity


class SensitivityTests(unittest.TestCase):
    def test_cross_class_tie_and_ignored_value(self):
        y = np.array([1, 0, 1, 0, -1])
        score = np.array([3, 2, 2, 1, np.nan])
        result = ranks(y, score)
        self.assertAlmostEqual(result["ap"], 5 / 6)
        self.assertAlmostEqual(result["auroc"], 7 / 8)
        self.assertEqual(result["cross_class_tie_fraction"], 0.25)
        self.assertEqual(result["n_ignored"], 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            ranks(np.where(y == -1, 1, y), score)

    def test_brute_force_repeated_scores(self):
        rng = np.random.default_rng(81)
        for _ in range(20):
            y = rng.integers(-1, 2, 90)
            score = rng.integers(-4, 5, 90).astype(np.float32)
            pos, neg = score[y == 1], score[y == 0]
            ap = np.mean([np.mean(y[(y >= 0) & (score >= s)]) for s in pos])
            diff = pos[:, None] - neg[None, :]
            roc = np.mean((diff > 0) + 0.5 * (diff == 0))
            got = ranks(y, score)
            self.assertAlmostEqual(got["ap"], ap)
            self.assertAlmostEqual(got["auroc"], roc)

    def test_single_class_pool_and_degenerate_omissions(self):
        y = np.array([[[0, 0]], [[1, 1]], [[-1, -1]]])
        score = np.ones_like(y)
        row = pooled(y, score)
        self.assertEqual(row["ap"], 0.5)
        self.assertEqual(row["auroc"], 0.5)
        self.assertEqual(row["two_class_tiles"], 0)
        self.assertIsNone(row["within_tile_auroc"])
        self.assertEqual(
            [t["status"] for t in row["tiles"]],
            ["single_class", "single_class", "no_supervision"],
        )
        methods = {k: score for k in ("smooth", "axial", "unchanged")}
        out = sensitivity(y, methods, {k: row for k in methods})
        self.assertEqual(
            out["axial"]["omit_one_nonempty_tile_pooled_ap_delta"]["undefined"], 2
        )

    def test_unweighted_tile_mean_and_reference_mismatch(self):
        y = np.array([[[0, 1, -1, -1]], [[0, 0, 1, 1]]])
        score = np.array([[[1, 0, 0, 0]], [[0, 0, 1, 1]]])
        row = pooled(y, score)
        self.assertEqual(row["within_tile_auroc"], 0.5)
        with self.assertRaisesRegex(ValueError, "auroc"):
            compare(row, {**row, "auroc": row["auroc"] + 0.001})


if __name__ == "__main__":
    unittest.main()
