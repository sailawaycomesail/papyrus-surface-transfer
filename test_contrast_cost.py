# SPDX-License-Identifier: MIT
"""Check the object replay against native-shaped synthetic blocks and fixed totals."""

import unittest
from unittest.mock import patch

import contrast_cost as cost
import contrast_probe as probe
import fine_reader as raw
import numpy as np


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.offline = self.enterContext(
            patch.object(
                raw.requests.Session,
                "send",
                side_effect=AssertionError("Offline replay"),
            )
        )

    def test_independent_native_sections_and_schedule(self):
        site = probe._site("20250511003658", [125, 81])
        positions = np.array(site.addresses)
        # Global X mod 128 deliberately crosses native block boundaries.
        cubes = np.broadcast_to(
            (positions[:, 2, None, None, None] + np.arange(-6, 7)) % 128,
            (25, 13, 13, 13),
        ).astype(np.uint8)
        block = bytes(range(128)) * (raw.CHUNK_BYTES // 128)

        def get(key):
            return block, probe.digest(block)

        warm = {tuple(x) for x in site.cubes["chunks_zyx"][::2]}
        for complete in (False, True):
            answer = cost._replay(site, cubes, warm, complete=complete)
            actual = probe._scan(site, get, complete=complete, cap=100, warm=warm)
            actual.pop("sha256")
            self.assertEqual(answer, actual)
            self.assertTrue(answer["all_classified"])
            self.assertEqual(answer["decision"], ["varying"] * 25)
        with self.assertRaises(ValueError):
            cost._replay(site, cubes[:, :, :, :0], set(), complete=True)

    def test_identical_field_costs_no_repeated_shared_charge(self):
        site = probe._site("20250511003658", [125, 81])
        cubes = np.full((25, 13, 13, 13), 31, dtype="u1")
        shared = {k: set() for k in cost.MODES}
        pipeline = {k: set() for k in cost.MODES}

        def trial():
            return cost._field(site, cubes, list(range(25)), None, shared, pipeline)

        first = trial()
        second = trial()
        for name, counts in first.items():
            self.assertGreater(counts["cold"], 0)
            self.assertEqual(counts["shared"], counts["cold"])
            self.assertEqual(second[name]["shared"], 0)
            self.assertEqual(second[name]["shared_if_clear"], 0)
            self.assertEqual(second[name]["cold"], counts["cold"])
        self.assertEqual(first["all_cubes"]["cold"], first["complete"]["cold"])
        self.assertEqual(first["first_flat"]["cold"], 1)
        self.assertLess(first["first_flat"]["cold"], first["all_cubes"]["cold"])
        with self.assertRaises(ValueError):
            cost._field(site, cubes, [], None, shared, pipeline)

    def test_published_costs(self):
        summary = cost.verify()
        table = {
            "first_flat": (516, 74, 1534, 274, 26),
            "complete": (1080, 96, 2098, 296, 26),
            "center_only": (117, 51, 3111, 389, 67),
            "all_cubes": (1330, 114, 2278, 302, 26),
            "whole_crop": (3638, 397, 3638, 397, 82),
        }
        self.assertEqual(set(summary), set(table))
        for name, (cold, shared, pipeline, combined, built) in table.items():
            row = summary[name]
            self.assertEqual(row["built_if_clear"], built)
            for key, n in zip(
                ("cold", "shared", "cold_if_clear", "shared_if_clear"),
                (cold, shared, pipeline, combined),
                strict=True,
            ):
                self.assertEqual(row[key]["chunks"], n)
                expected = n * 2**21 + 241 * (82 if key.startswith("cold") else 1)
                self.assertEqual(row[key]["payload_bytes"], expected)
        self.offline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
