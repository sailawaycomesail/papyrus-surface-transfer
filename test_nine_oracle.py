"""Synthetic tests for the PHerc0009B full-report rank verifier."""

import json
import unittest
from fractions import Fraction
from itertools import product

import numpy as np

import nine_oracle as oracle


def exact(x, y):
    """Small independent reference by explicit precision sets and every pair."""
    positive = [float(a) for a, b in zip(x, y, strict=True) if b]
    negative = [float(a) for a, b in zip(x, y, strict=True) if not b]
    if not positive or not negative:
        return {"ap": None, "auroc": None}
    precision = sum(
        Fraction(
            sum(a >= t for a in positive), sum(a >= t for a in positive + negative)
        )
        for t in positive
    )
    twice = sum(2 * (p > q) + (p == q) for p, q in product(positive, negative))
    return {
        "ap": float(precision / len(positive)),
        "auroc": float(Fraction(twice, 2 * len(positive) * len(negative))),
    }


class RankTest(unittest.TestCase):
    def test_exhaustive_ties_and_missing_classes(self):
        for scores in product((0.0, 0.25, 1.0), repeat=4):
            for labels in product((True, False), repeat=4):
                found = oracle.rank(scores, labels)
                for k, want in exact(scores, labels).items():
                    self.assertAlmostEqual(found[k], want)
        self.assertEqual(oracle.rank([], np.array([], bool)), exact([], []))
        adjacent = np.nextafter(np.float32(0.25), np.float32(1))
        self.assertEqual(
            oracle.rank(np.array([0.25, adjacent], np.float32), [False, True]),
            {"ap": 1.0, "auroc": 1.0},
        )
        with self.assertRaises(ValueError):
            oracle.rank([np.nan, 1.0], [True, False])

    def test_wide_integer_ranks(self):
        y = np.arange(155000) % 2 == 0
        self.assertEqual(
            oracle.rank(np.zeros_like(y, dtype=np.float32), y),
            {"ap": 0.5, "auroc": 0.5},
        )


class ReportTest(unittest.TestCase):
    def setUp(self):
        origins = [[0, 0], [128, 256], [512, 128], [512, 256], [1024, 0]]
        rng = np.random.default_rng(815)
        x = rng.integers(0, 9, (5, 9, 128, 128), dtype=np.int16).astype(np.float32) / 8
        gate = np.ones_like(x, dtype=bool)
        v = np.zeros((5, 128, 128), bool)
        y = v.copy()
        for i in range(5):
            for j, (r, c) in enumerate(
                [(7, 7), (8, 8), (30, 40), (60, 72), (100, 77), (119, 119), (120, 120)]
            ):
                v[i, r, c] = True
                y[i, r, c] = (i + j) % 3 == 0
        y[3] = False
        # Non-finite scores and exclusions exercise different denominators.
        gate[0, 4, 30, 40] = False
        gate[1, 4, 60, 72] = False
        gate[2, 7, 100, 77] = False
        gate[4, 5] = False
        gate[1, 3, 30, 48] = False
        x[1, 8, 119, 119] = np.nan
        x[2, 7, 8, 8] = np.nan
        x[3, 8] = np.nan
        self.result = oracle.calculate(x, gate, y, v, origins)
        self.x = x
        self.y = y
        self.common = gate[:, :8].all(axis=1) & np.isfinite(x[:, :8]).all(axis=1)
        self.guard = gate[:, 7] & np.isfinite(x[:, 7])
        self.native = gate[:, 4] & np.isfinite(x[:, 4])
        self.valid = v
        self.rc = origins

    def check_row(self, row, include, offset=(0, 0)):
        indices = list(zip(*np.nonzero(include), strict=True))
        truth = [self.y[i, r, c] for i, r, c in indices]
        self.assertEqual(row["n_supervised"], len(truth))
        self.assertEqual(row["n_positive"], sum(truth))
        for name, scores in row["methods"].items():
            index = oracle.ORDER.index(name)
            values = [
                self.x[i, index, r + offset[0], c + offset[1]] for i, r, c in indices
            ]
            target = exact(values, truth)
            for k, want in target.items():
                self.assertAlmostEqual(scores[k], want)

    def test_fields_and_deletions(self):
        main = self.result["metrics"]
        for key, eligible in (
            ("common", self.common),
            ("native_guard", self.native & self.guard),
        ):
            keep = self.valid & eligible
            panel = main[key]
            self.check_row(panel["pooled"], keep)
            for i in range(5):
                take = (np.arange(5) == i)[:, None, None]
                self.check_row(panel["fields"][i], keep & take)
                self.check_row(panel["leave_one_out"][i], keep & ~take)
        blocks = self.result["blocks"]
        self.assertEqual(len(blocks["blocks"]), 3)
        for row, drop in zip(
            blocks["blocks"], blocks["leave_one_block_out"], strict=True
        ):
            selected = np.array(
                [
                    0 <= r - row["origin_rc"][0] < 512
                    and 0 <= c - row["origin_rc"][1] < 512
                    for r, c in self.rc
                ]
            )[:, None, None]
            self.check_row(row, self.valid & self.common & selected)
            self.check_row(drop, self.valid & self.common & ~selected)
        self.assertEqual(blocks["strata"]["native_excludes"]["n_fields"], 2)
        self.assertEqual(main["common"]["macro"]["n_mixed_fields"], 2)
        self.assertEqual(main["common"]["fields"][2]["status"], "single_class")

    def test_offsets_strictly_within_field(self):
        offsets = ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8))
        keep = self.valid.copy()
        for i, r, c in zip(*np.nonzero(keep), strict=True):
            keep[i, r, c] = all(
                0 <= r + a < 128 and 0 <= c + b < 128 and self.common[i, r + a, c + b]
                for a, b in offsets
            )
        self.assertFalse(keep[1, 30, 40])
        for shift in self.result["metrics"]["shift"].values():
            self.check_row(shift["pooled"], keep, shift["offset_rc"])

    def test_all_raw_comparisons(self):
        ablation = self.result["ablation"]
        regions = {
            "raw_all": True,
            "guard_rejected": ~self.guard,
            "guard_accepted": self.guard,
            "guard_restored": self.guard & ~self.native,
            "common": self.common,
            "triple": self.guard & self.native,
        }
        for name, region in regions.items():
            self.check_row(
                ablation[name]["pooled"],
                self.valid & np.isfinite(self.x[:, 8]) & region,
            )
        self.assertEqual(ablation["guard_restored"]["pooled"]["n_supervised"], 2)
        self.assertEqual(ablation["coverage"]["pooled"]["n_omitted_nonfinite"], 8)

    def test_audit_requires_nulls_shape_counts_and_scores(self):
        released = json.loads(json.dumps(self.result, allow_nan=False))
        receipt = oracle.compare(self.result, released)
        self.assertEqual(receipt["max_absolute_error"], {"ap": 0.0, "auroc": 0.0})
        self.assertGreater(receipt["null"]["ap"], 0)
        self.assertGreater(receipt["defined"]["ap"], 0)
        row = released["metrics"]["common"]["pooled"]
        row["n_positive"] += 1
        with self.assertRaises(ValueError):
            oracle.compare(self.result, released)
        row["n_positive"] -= 1
        row["methods"]["reference"]["ap"] += 1e-5
        with self.assertRaises(ValueError):
            oracle.compare(self.result, released)
        with self.assertRaises(ValueError):
            oracle.compare({"ap": None}, {"ap": 0.0})
        with self.assertRaises(ValueError):
            oracle.compare({"x": [1, 2]}, {"x": [1]})
