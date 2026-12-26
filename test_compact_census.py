# SPDX-License-Identifier: MIT
"""Boundary, geometry and aggregate checks for the offline compact census."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import compact_census as cc
import numpy as np
import requests


def brute(start, length, slack, limit):
    """Try every legal absolute origin, counting chunks as a Python range."""
    left = start + slack // 2
    right = left + length - slack
    best = min(
        (len(range(o // 128, (o + length - 1) // 128 + 1)), abs(o - start), o - start)
        for o in range(max(0, right - length), min(left, limit - length) + 1)
        if (start - o) % 2 == 0
    )
    return best[2]


class CensusTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(
                requests.Session,
                "send",
                side_effect=AssertionError("Census went online"),
            )
        )

    def test_every_chunk_phase_length_and_slack(self):
        # 128 residues, every aligned length through 640 and all 16 slack values.
        phase, sizes, slack = np.indices((128, 40, 16)).reshape(3, -1)
        o = phase + 128
        n = 16 * (sizes + 1)
        lo = o + slack // 2
        hi = lo + n - slack
        got = cc.choose(o, n, lo, hi, 1408)
        expected = [
            brute(a, b, c, 1408)
            for a, b, c in zip(o.tolist(), n.tolist(), slack.tolist(), strict=True)
        ]
        self.assertTrue(np.array_equal(got, expected))
        self.assertEqual(set(map(int, got)), set(range(-8, 8, 2)))

    def test_no_scan_overrun_and_no_move_to_equal_cost(self):
        # [125,269) touches 0,1,2. Dropping chunk 0 requires moving +3,
        # rounded to +4. Truncating the right margin at 272 forbids that.
        self.assertEqual(int(cc.choose(125, 144, 129, 265, 273)), 4)
        self.assertEqual(int(cc.choose(125, 144, 129, 265, 272)), 0)
        self.assertEqual(int(cc.choose(113, 144, 117, 253, 400)), -2)
        self.assertEqual(int(cc.choose(1, 128, 5, 125, 500)), 0)
        self.assertEqual(int(cc.choose(257, 128, 261, 381, 500)), 0)
        self.assertEqual(int(cc.choose(128, 128, 132, 252, 500)), 0)
        # Even if a one-voxel move would help, cutting the guard is forbidden.
        self.assertEqual(int(cc.choose(113, 144, 113, 256, 400)), 0)

    def test_bad_envelope(self):
        for args in (
            (-1, 64, 0, 60, 200),
            (1, 64, 4, 64, 200),
            (0, 63, 0, 63, 200),
            (0, 64, 0, 65, 200),
            (8, 64, 16, 64, 200),
            (0, 64, 0, 64, 63),
            (0.0, 64, 0, 64, 64),
            (True, 64, 1, 65, 200),
            (0, 64, 64, 64, 200),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cc.choose(*args)
        with self.assertRaises(ValueError):
            cc.plans("unrecognized")

    def test_translated_float32_and_even_ties(self):
        p = np.array([[[134.5, 90.5, 190.5], [131.5, 91.5, 192.0]]])
        center = np.array([[113, 63, 136]])
        old = cc._restore(p, center)
        self.assertTrue(np.array_equal(old, cc._restore(p, center + [[-2, 2, 4]])))
        self.assertFalse(np.array_equal(old, cc._restore(p, center + [[1, 0, 0]])))
        self.assertFalse(np.array_equal(old, np.rint(p)))
        p[0, 0, 0] += 1e-9
        with self.assertRaisesRegex(ValueError, "Inexact"):
            cc._restore(p, center)

    def test_overlap_and_boundaries(self):
        known = np.zeros((3, 3, 3), dtype=bool)
        known[0, 0, 0] = True
        origins = np.array([[0, 0, 0], [127, 127, 127], [128, 128, 128]])
        sizes = np.array([[128, 128, 128], [2, 2, 2], [128, 128, 128]])
        visits, missing = cc._usage(origins, sizes, known)
        self.assertEqual(missing.tolist(), [0, 7, 1])
        self.assertEqual(int((visits > 0).sum()), 8)
        self.assertEqual(int(visits.sum()), 10)
        self.assertEqual(int(visits[1, 1, 1]), 2)
        self.assertEqual(int(visits[2, 2, 2]), 0)

    def test_real_one_plane_intersection(self):
        a = cc.plans("20250511003658")
        (i,) = np.flatnonzero((a["rc"] == [134, 69]).all(1))
        self.assertEqual(a["shift_zyx"][i].tolist(), [-2, 0, 0])
        self.assertEqual(a["shape_zyx"][i].tolist(), [352, 208, 400])
        self.assertEqual(a["canonical_zyx"][i, 0] + 352, 103 * 128 + 1)
        self.assertEqual((a["canonical_chunks"][i], a["compact_chunks"][i]), (32, 24))

    def test_history_and_no_replacement(self):
        with TemporaryDirectory() as folder:
            changed = Path(folder) / "history.json"
            changed.write_text("{}\n")
            with (
                patch.object(cc, "ROOT", Path(folder)),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                cc._history()
            with (
                patch.object(
                    sys, "argv", ["compact_census.py", "--output", str(changed)]
                ),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cc.main()
            self.assertEqual(changed.read_text(), "{}\n")

    def test_replay(self):
        data = cc.build()
        self.assertEqual(cc.encoded(data), (cc.ROOT / "census.json").read_bytes())
        totals = data["totals"]
        self.assertEqual(totals["fields"], 59682)
        self.assertEqual(totals["excluded"], 101138)
        self.assertEqual(sum(totals["first_exclusion"].values()), totals["excluded"])
        self.assertEqual((totals["reduced"], totals["unchanged"]), (7551, 52131))
        self.assertEqual(totals["half_voxel_visits"], 2867)
        self.assertEqual(totals["different_if_globally_rounded"], 1403)
        self.assertEqual(
            totals["plan_sha256"],
            "389a1416c1472e1e9ff56faa9a9bbb9591790dc8652acbd791d3ca7110d006a7",
        )
        self.assertEqual(
            sum(int(k) * n for k, n in totals["saved_histogram"].items()), 100525
        )
        self.assertEqual(len(data["newly_covered_by_history"]), 3)
        for side, row in {
            "canonical": (2623241, 34180, 33032, 27, 20),
            "compact": (2522716, 33708, 32561, 30, 18),
        }.items():
            q = totals[side]
            self.assertEqual(
                tuple(
                    q[k]
                    for k in (
                        "separate_chunks",
                        "unique_chunks",
                        "unique_less_known",
                        "ready_fields",
                        "using_observed_404_key",
                    )
                ),
                row,
            )
            self.assertEqual(q["unique_unattempted"] + 1, q["unique_less_known"])
        dropped = [
            r["center_rc"] for r in data["using_failed_key"] if not r["still_requested"]
        ]
        self.assertEqual(dropped, [[134, 69], [137, 67]])
        self.assertEqual(json.loads(cc.encoded(data)), data)


if __name__ == "__main__":
    unittest.main()
