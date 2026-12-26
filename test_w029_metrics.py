# SPDX-License-Identifier: MIT
"""Small synthetic panels with known ranks, ties and spatial partitions."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from sweep_views import MODES
from w029_metrics import evaluate


def example():
    # Four eligible pixels per field. The first two fields straddle a seam.
    rc = [(0, 128), (0, 0), (512, 384), (512, 512), (1024, 0)]
    mask = np.zeros((len(rc), 128, 128), bool)
    scores = {k: np.full(mask.shape, np.nan, "f4") for k in MODES}
    y = np.ones_like(mask)
    count = np.full(mask.shape, 2, np.uint8)
    for i in range(4):
        sl = np.s_[i, 0, 124:128] if i in (1, 2) else np.s_[i, 0, :4]
        mask[sl] = True
        y[sl] = [True, False, True, False] if i < 3 else False
        count[sl] = [4, 4, 2, 2]
        for a in scores.values():
            a[sl] = 0.5
        scores["full"][sl] = [1, 0, 1, 0]
    scores["weave"][0, 0, :4] = [1, 0, 1, 0]
    scores["weave"][1, 0, 124:] = [0, 1, 0, 1]
    safe = mask.copy()
    safe[1:] = False
    return rc, y, mask, safe, scores, count


class MetricsTest(unittest.TestCase):
    def test_deltas_ties_absent_and_spatial_order(self):
        result = evaluate(*example())
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        fields = result["fields"]
        self.assertEqual(
            [f["status"] for f in fields],
            ["ok"] * 3 + ["single_class", "no_supervision"],
        )
        self.assertIsNone(fields[-2]["weave"]["ap"])
        self.assertIsNone(fields[-1]["full"]["auroc"])
        self.assertEqual(result["pooled"]["n"], 16)
        self.assertEqual(result["pooled"]["positives"], 6)
        self.assertEqual(result["pooled"]["mirror"], {"ap": 0.375, "auroc": 0.5})
        self.assertEqual(result["safe"]["weave"], {"ap": 1.0, "auroc": 1.0})
        self.assertEqual(fields[1]["weave"], {"ap": 0.5, "auroc": 0.0})
        # Reversing two equal-sized groups still gives AP .5 here.
        self.assertEqual(
            result["within"]["weave_vs_mirror"],
            {"wins": 1, "ties": 2, "losses": 0, "mixed": 3, "mean_delta_ap": 0.5 / 3},
        )
        self.assertEqual(
            result["within"]["full_vs_mirror"],
            {"wins": 3, "ties": 0, "losses": 0, "mixed": 3, "mean_delta_ap": 0.5},
        )
        # Three positive thresholds. Precision 1/2, 4/12 and 6/16.
        self.assertAlmostEqual(result["primary"], (0.5 + 4 / 12 + 6 / 16) / 3 - 0.375)
        self.assertEqual(
            [r["first_rc"] for r in result["regions"]], [[0, 124], [512, 508]]
        )
        self.assertEqual([r["n"] for r in result["regions"]], [8, 8])
        self.assertEqual([r["positives"] for r in result["regions"]], [4, 2])
        self.assertEqual(result["count4"]["n"], 8)
        self.assertEqual(result["count_lt4"]["n"], 8)
        self.assertEqual(result["audit"]["null_ranks"], 2 * 2 * len(MODES))
        self.assertEqual(result["audit"]["numeric_ranks"], 9 * 2 * len(MODES))

    def test_loss_and_all_four_offsets(self):
        rc = [(0, 0), (0, 128)]
        mask = np.ones((2, 128, 128), bool)
        y = np.zeros_like(mask)
        y[:, :, 64:] = True
        scores = {k: y.astype("f4") for k in MODES}
        scores["weave"][:] = 0.5
        out = evaluate(rc, y, mask, mask, scores, np.ones_like(mask, np.uint8))
        self.assertEqual(out["primary"], -0.5)
        self.assertEqual(out["within"]["weave_vs_mirror"]["losses"], 2)
        self.assertEqual(out["count4"]["status"], "no_supervision")
        for row in out["seams"].values():
            self.assertEqual(
                {k: d["n"] for k, d in row.items()},
                {"0": 128, "32": 512, "64": 512, "96": 512},
            )
        self.assertEqual(out["seams"]["mirror"]["0"]["edge"], 128)
        self.assertEqual(out["seams"]["weave"]["0"]["edge"], 0)

    def test_no_mixed_or_eligible_fields(self):
        rc, y, m, _s, maps, count = example()
        for support in (m, np.zeros_like(m)):
            out = evaluate(rc, np.zeros_like(y), support, support, maps, count)
            self.assertIsNone(out["primary"])
            self.assertIsNone(out["within"]["weave_vs_mirror"]["mean_delta_ap"])
            self.assertEqual(out["audit"]["numeric_ranks"], 0)
            self.assertEqual(len(out["fields"]), len(rc))

    def test_bad_inputs(self):
        rc, y, m, s, maps, count = example()
        for index, value in [
            (0, [rc[0]] * len(rc)),
            (0, [(True, 0), *rc[1:]]),
            (0, [(15, 0), *rc[1:]]),
            (1, y.astype("u1")),
            (1, np.ma.array(y)),
            (2, m[:1]),
            (3, ~s),
            (4, {}),
            (4, {**maps, "full": maps["full"].astype("f8")}),
            (4, {**maps, "full": np.full(m.shape, np.nan, "f4")}),
            (5, count.astype("i8")),
            (5, np.zeros_like(count)),
            (5, np.full_like(count, 5)),
        ]:
            args = list(example())
            args[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                evaluate(*args)

    def test_oracle_discrepancy_fails(self):
        with (
            patch("w029_metrics.rank", return_value={"ap": 0.0, "auroc": 0.0}),
            self.assertRaisesRegex(ValueError, "Independent ap"),
        ):
            evaluate(*example())
