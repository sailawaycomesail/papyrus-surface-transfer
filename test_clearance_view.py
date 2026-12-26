# SPDX-License-Identifier: MIT
"""Offline checks for the historical field and pair explorer."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import clearance_view as view


class TestExplorer(unittest.TestCase):
    def setUp(self):
        self.fields, self.witnesses = (
            view.pinned(view.BASE / "audit", name) for name in view.PINS
        )

    def test_pairs_and_control_distances_are_distinct(self):
        result = view.check(self.fields, self.witnesses)
        w = result["pairs"][0]
        self.assertAlmostEqual(w["nearest"], 56.94896656, places=7)
        self.assertEqual(w["thresholds"]["100"], {"n": 22282, "fields": 9})
        self.assertEqual(w["thresholds"]["250"], {"n": 100148, "fields": 17})
        for pair in result["pairs"]:
            a, b = pair["candidate_xyz"], pair["other_xyz"]
            d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) * 2.399
            self.assertAlmostEqual(d, pair["nearest"], places=7)
        f = next(
            f
            for f in self.fields
            if f["case"] == "w028" and f["origin"] == [6272, 2560]
        )
        self.assertEqual(f["joint"], 16384)
        self.assertEqual(round(f["tile"]["dist"]["w023"]["um"], 2), 57.69)
        self.assertEqual(f["context"]["dist"]["w023"]["depth_lower"], 0)
        self.assertFalse(f["strict"])

    def test_cohort_filters(self):
        self.assertEqual(len(self.fields), 167)
        self.assertEqual(sum(f["joint"] for f in self.fields), 1585774)
        self.assertEqual(sum(f["strict"] for f in self.fields), 34)
        self.assertEqual(sum(f["joint"] for f in self.fields if f["strict"]), 419310)
        for kind, expected in (("tile", [0, 31, 8]), ("context", [13, 42, 24])):
            counts = [
                sum(
                    min(v["um"] for v in f[kind]["dist"].values()) <= 250
                    for f in self.fields
                    if f["case"] == case
                )
                for case in view.EXPECTED
            ]
            self.assertEqual(counts, expected)
        self.assertEqual(sum(f["context"]["missing"] > 0 for f in self.fields), 8)
        for f in self.fields:
            c = f["context"]
            self.assertEqual(
                f["strict"],
                c["missing"] == 0
                and min(p["surface_lower"] for p in c["dist"].values())
                > 250 + 2 * 60 * 2.399,
            )

    def test_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "fields.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "Different audit"):
                view.build(Path(tmp))
        self.fields[0]["strict"] = not self.fields[0]["strict"]
        with self.assertRaisesRegex(ValueError, "clearance"):
            view.check(self.fields, self.witnesses)

    def test_changed_xyz(self):
        self.fields[0]["tile"]["dist"]["w013"]["other_xyz"][1] += 10
        with self.assertRaisesRegex(ValueError, "distance"):
            view.check(self.fields, self.witnesses)

    def test_published_bytes(self):
        built = view.build()
        self.assertEqual(built, view.PAGE.read_bytes())
        self.assertLess(len(built), 1024**2)
        self.assertIn(b"connect-src 'none'", built)
        self.assertNotIn(b"fetch(", built)
        self.assertNotIn(b"@@DATA@@", built)
        payload = built.split(b'<script id="data" type="application/json">')[1].split(
            b"</script>"
        )[0]
        doc = json.loads(payload)
        self.assertEqual(doc["fields"], self.fields)
        self.assertEqual(doc["pins"], view.PINS)
        self.assertEqual(len(doc["pairs"]), 4)
        self.assertEqual(set(doc), {"fields", "pairs", "sources", "pitch", "pins"})


if __name__ == "__main__":
    unittest.main()
