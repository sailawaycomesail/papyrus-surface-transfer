# SPDX-License-Identifier: MIT
"""Offline checks of the challenge, its receipt and the optional cache."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import depthink_trial as trial


class PageTrial(unittest.TestCase):
    def test_frozen_receipt(self):
        plan = trial.plan()
        result = json.loads((trial.ROOT / "results.json").read_bytes())
        self.assertEqual(result["plan_sha256"], trial.PLAN)
        self.assertEqual(plan["windows"], {"primary": [0, 118], "subset": [28, 90]})
        self.assertEqual(len({s["key"] for s in plan["sites"]}), 4)
        for site in plan["sites"]:
            _, rows, cols = site["shape"]
            self.assertEqual(site["origin_rc"], [rows // 256 * 128, cols // 256 * 128])
            self.assertTrue(site["key"].endswith(f"/0/0/{rows // 256}/{cols // 256}"))
        for key, (lo, hi) in plan["windows"].items():
            summary = result[key]
            self.assertEqual(len(summary["sites"]), 4)
            self.assertEqual(summary["planned_per_type"], 20)
            self.assertEqual(summary["exact_orders"], 20)
            self.assertEqual(summary["controls_refused"], 20)
            for row in summary["sites"]:
                self.assertEqual(row["shape"], [hi - lo, 128, 128])
                self.assertEqual(row["distinct_pages"], hi - lo)
                self.assertEqual(
                    row["orders"]["as_saved"]["input_sha256"], row["sha256"]
                )
                self.assertEqual(set(row["orders"]), set(trial.permutations(hi - lo)))
                for order in row["orders"].values():
                    self.assertTrue(order["exact"] and order["positions"])
                self.assertEqual(
                    set(row["refusals"]),
                    {"duplicate", "missing", "width", "one_bit", "wrong_card_digest"},
                )
                self.assertTrue(all(row["refusals"].values()))

    def test_shuffles_and_controls(self):
        a = np.broadcast_to(
            np.arange(118, dtype=np.uint8)[:, None, None], (118, 7, 7)
        ).copy()
        self.assertEqual(
            trial.permutations(12)["decimal_names"].tolist(),
            [0, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8],
        )
        result = trial.report(trial.plan(), [a])
        for group in ("primary", "subset"):
            self.assertEqual(result[group]["planned_per_type"], 5)
            self.assertEqual(result[group]["exact_orders"], 5)
            self.assertEqual(result[group]["controls_refused"], 5)
        a[3] = a[4]
        ambiguous = trial.report(trial.plan(), [a])
        self.assertIn("reference_refused", ambiguous["primary"]["sites"][0])
        self.assertEqual(ambiguous["primary"]["exact_orders"], 0)
        self.assertEqual(ambiguous["primary"]["controls_refused"], 0)
        self.assertEqual(ambiguous["subset"]["exact_orders"], 5)

    def test_cache(self):
        site = trial.plan()["sites"][0]
        raw = bytes(trial.SIZE)
        expected = trial.sha(raw)
        with (
            TemporaryDirectory() as d,
            patch.object(trial, "download", return_value=raw) as get,
        ):
            cache = Path(d)
            with self.assertRaisesRegex(ValueError, "Missing trial"):
                trial.tile(site, cache, False, expected)
            get.assert_not_called()
            stack = trial.tile(site, cache, True, expected)
            self.assertEqual(stack.shape, (118, 128, 128))
            self.assertEqual(stack.dtype, np.uint8)
            self.assertFalse(stack.any())
            trial.tile(site, cache, False, expected)
            get.assert_called_once_with(site)
            data = next(cache.iterdir())
            for changed in (raw + b"x", raw[:-1], b"x" + raw[1:]):
                data.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "Tile changed"):
                    trial.tile(site, cache, True, expected)
                self.assertEqual(data.read_bytes(), changed)
            get.assert_called_once_with(site)


if __name__ == "__main__":
    unittest.main()
