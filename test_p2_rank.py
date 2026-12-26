"""Synthetic tests for the independent PHerc0500P2 ranking audit."""

import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import p2_eval
import p2_rank as audit


def fake():
    rng = np.random.default_rng(918)
    sites = [[0, 0], [0, 8], [0, 24], [16, 8], [16, 24], [16, 32]]
    regions = [1, 1, 2, 3, 4, 4]
    m = np.ones((6, 8, 8), bool)
    m[:, 3:5, 3:5] = False
    y = rng.random(m.shape) < 0.4
    y[0] = False
    y[1] = True
    valid = rng.random((6, 4, 8, 8)) > 0.07
    valid[0, 0] = False
    valid[3, 2] = False
    maps = {
        k: rng.integers(0, 7, size=valid.shape).astype("f4") / np.float32(6)
        for k in audit.VARIANTS[:-1]
    }
    maps["paired"] = (maps["base"] + maps["turn"]) * np.float32(0.5)
    for arr in maps.values():
        arr[~valid] = 0
    count = np.ones_like(m, dtype="u1")
    count[[0, 4], :, 4:] = 2
    count[[1, 5], :, :4] = 2
    plan = {
        "order": list(audit.VIEWS),
        "fields": [
            {
                "origin": o,
                "region": r,
                "n": int(a.sum()),
                "mask": sha256(a.tobytes()).hexdigest(),
            }
            for o, r, a in zip(sites, regions, m, strict=True)
        ],
        "windows": 8,
    }
    with redirect_stdout(StringIO()):
        metrics = p2_eval.measure(y, m, plan, maps, valid, count)
    return plan, maps, valid, count, y, m, metrics


class Ranks(unittest.TestCase):
    def test_pairwise_and_precision(self):
        # Direct definition with no sorting. Include exact ties, adjacent floats and signed zero.
        x = np.array(
            [
                0.2,
                0.5,
                0.8,
                -0.0,
                +0.0,
                0.2,
                0.6,
                0.5,
                np.nextafter(np.float32(0.5), np.float32(1)),
            ],
            dtype="f4",
        )
        y = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
        positive = x[y]
        negative = x[~y]
        ap = sum(y[x >= p].mean() for p in positive) / len(positive)
        area = np.mean(
            (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
        )
        for idx in [np.arange(len(x)), np.arange(len(x))[::-1]]:
            row = audit.rank(y[idx], x[idx])
            self.assertAlmostEqual(row["ap"], ap, places=15)
            self.assertAlmostEqual(row["auroc"], area, places=15)
        self.assertEqual(audit.rank(y, np.ones_like(x)), {"ap": 4 / 9, "auroc": 0.5})
        self.assertEqual(audit.rank(y, y.astype("f4")), {"ap": 1.0, "auroc": 1.0})

    def test_empty_single_and_invalid(self):
        for data in [[], [True], [False, False]]:
            self.assertEqual(
                audit.rank(np.asarray(data, bool), np.zeros(len(data), "f4")),
                {"ap": None, "auroc": None},
            )
        for x in [np.array([np.nan], "f4"), np.array([1.0]), np.array([], dtype="f4")]:
            with self.assertRaises(ValueError):
                audit.rank(np.array([True]), x)

    def test_end_to_end_ties_and_denominators(self):
        args = fake()
        receipt = audit.audit(*args)
        self.assertEqual(receipt["tables"], 75)
        self.assertEqual(receipt["numeric_ranks"] + receipt["null_ranks"], 75 * 8)
        self.assertEqual(receipt["numeric_ranks"], receipt["mixed_tables"] * 8)
        self.assertEqual(receipt["max_abs_rank_error"], 0.0)
        self.assertEqual(receipt["panels"]["primary"]["empty"], 1)
        self.assertEqual(receipt["panels"]["primary"]["single_class"], 2)
        self.assertEqual(receipt["panels"]["common_mid"]["empty"], 2)
        self.assertGreater(
            receipt["population"]["coverage"]["coarse"]["kept"],
            receipt["population"]["shared"],
        )
        self.assertEqual(receipt, json.loads(json.dumps(receipt, allow_nan=False)))
        # Changes outside the support must not alter any ranking.
        args[4][~args[5]] = True
        self.assertEqual(audit.audit(*args), receipt)

    def test_wrong_partition_context_or_scores(self):
        for change in (
            "region",
            "window",
            "count",
            "origin",
            "mask",
            "pairedoff",
            "unsupported",
        ):
            with self.subTest(change=change):
                args = fake()
                plan, maps, valid, count, _, m, _ = args
                if change == "region":
                    plan["fields"][3]["region"] = 1
                elif change == "window":
                    plan["windows"] = 7
                elif change == "count":
                    count[1, 0, 0] = 1
                elif change == "origin":
                    plan["fields"][1]["origin"] = [0, 0]
                elif change == "mask":
                    m[1, 1, 1] = False
                elif change == "pairedoff":
                    maps["paired"][valid] = 0
                else:
                    maps["isolated"][~valid] = 0.2
                with self.assertRaises(ValueError):
                    audit.audit(*args)

    def test_tampered_report(self):
        for change in (
            "coverage",
            "context",
            "region",
            "omitting",
            "within",
            "null",
            "field",
            "positives",
            "auroc",
            "tie",
        ):
            with self.subTest(change=change):
                args = fake()
                metrics = args[-1]
                primary = metrics["primary"]
                shared = metrics["common"]["fine"]
                if change == "coverage":
                    metrics["coverage"]["point"]["omitted"] += 1
                elif change == "context":
                    metrics["contexts"][0] -= 1
                elif change == "region":
                    primary["regions"][1]["isolated"]["ap"] = 0.3
                elif change == "omitting":
                    shared["omitting"][3]["paired"]["ap"] = 0.123
                elif change == "within":
                    primary["within"]["auroc"]["same"] += 1
                elif change == "null":
                    primary["fields"][0]["base"]["ap"] = 1.0
                elif change == "field":
                    shared["fields"][2]["region"] = 4
                elif change == "positives":
                    shared["pooled"]["positives"] += 1
                elif change == "auroc":
                    primary["pooled"]["turn"]["auroc"] = float("nan")
                else:
                    args[1]["turn"][:] = args[1]["base"]
                    args[1]["paired"][:] = args[1]["base"]
                    with redirect_stdout(StringIO()):
                        expected = p2_eval.measure(args[4], args[5], *args[:4])
                    expected["primary"]["pooled"]["paired"]["ap"] += 1e-15
                    args = (*args[:-1], expected)
                with self.assertRaises(ValueError):
                    audit.audit(*args)

    def test_file_order_and_no_fetch(self):
        args = fake()
        with (
            TemporaryDirectory() as tmp,
            patch.object(p2_eval, "ROOT", Path(tmp)),
            patch.object(p2_eval, "audit_scores", return_value=args[:4]) as score,
            patch.object(
                p2_eval,
                "targets",
                return_value=(args[4], args[5], {"sha256": "fixture"}),
            ) as targets,
        ):
            d = Path(tmp)
            for name in ("plan", "scores", "classes", "metrics"):
                (d / (name + ".json")).write_text(
                    json.dumps(args[-1] if name == "metrics" else {"sha256": "fixture"})
                )
            with self.assertRaises(FileNotFoundError):
                audit.run(d, d)
            targets.assert_not_called()
            (d / "predictions.json").write_text("{}")
            score.side_effect = ValueError("Unverified scores")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                audit.run(d, d)
            targets.assert_not_called()
            score.side_effect = None
            verified = audit.run(d, d)
            targets.assert_called_once_with(d, args[0], fetch=False)
            self.assertEqual(len(verified["source_sha256"]), 5)


if __name__ == "__main__":
    unittest.main()
