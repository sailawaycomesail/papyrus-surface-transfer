# SPDX-License-Identifier: MIT
"""Targeted PHerc0343P selection, support, cold-cache and archive checks."""

import unittest
from itertools import product
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import contrast_enriched as e


class TestGeometry(unittest.TestCase):
    def test_support_corners(self):
        centers = np.array(
            [
                [[z, y, x]] * 25
                for z, y, x in product([121, 122, 127, 128, 133, 134], repeat=3)
            ]
        )
        for key in product(range(2), repeat=3):
            blocked = np.zeros((2, 2, 2), bool)
            blocked[key] = True
            expected = [key in e.h.chunks(row[0] - 6, row[0] + 7) for row in centers]
            np.testing.assert_array_equal(e.collision(centers, blocked), expected)

    def test_separation(self):
        plan = e.read("plan.json")
        excluded = e.prior()
        keys = set()
        controls = set()
        all_points = []
        for row in plan["rows"]:
            s = row["segment"]
            r, c = row["center_rc"]
            # Recompute addresses from the authenticated field geometry.
            _, centers = e.probe.layout(s, [r, c])
            self.assertEqual(centers, row["rounded_zyx"])
            for dr, dc in product(range(-2, 3), repeat=2):
                control = (s, r + dr, c + dc)
                self.assertNotIn(control, controls)
                controls.add(control)
            request = e.h.raw.prepare(e.h.boxes([row]))
            self.assertTrue(set(request["objects"]).isdisjoint(excluded))
            self.assertEqual(row["chunks_zyx"], request["chunks_zyx"])
            keys.update(request["objects"][1:])
            all_points.extend(centers)
        self.assertEqual((len(controls), len(keys)), (225, 116))
        p = np.asarray(all_points)
        gap = np.abs(p[:, None] - p).max(axis=2)
        self.assertGreater(gap[np.triu_indices(len(p), 1)].min(), 12)

    def test_two_sites_on_one_mesh(self):
        plan = {
            "rows": [
                {"id": "1-r0-c1", "segment": "1"},
                {"id": "1-r0-c2", "segment": "1"},
            ]
        }
        arrays = {
            r["id"]: np.full(e.h.SHAPE, i, np.uint8) for i, r in enumerate(plan["rows"])
        }
        # Build a full nine-field fixture so the archive count check is active.
        for i in range(3, 10):
            name = f"1-r0-c{i}"
            plan["rows"].append({"id": name, "segment": "1"})
            arrays[name] = np.full(e.h.SHAPE, i, np.uint8)
        blob = e.archive(plan, arrays)
        reread = e.unpack(plan, blob)
        for key, a in arrays.items():
            np.testing.assert_array_equal(a, reread[key])
        with self.assertRaises(ValueError):
            e.unpack(plan, blob + b"extra")


class TestReplay(unittest.TestCase):
    def test_offline(self):
        with patch(
            "requests.Session.get", side_effect=AssertionError("Unexpected download")
        ):
            result = e.verify()
        self.assertEqual(result["controls"], 225)
        self.assertEqual(result["constant_fields"], 3)
        self.assertEqual(result["constant_controls"], 13)
        self.assertEqual(result["center_misses"], 3)
        self.assertEqual(result["greedy_undetermined_controls"], 39)
        self.assertEqual(result["cold_chunk_sum"]["greedy"], 74)
        self.assertEqual(result["cold_chunk_sum"]["all_cubes"], 123)
        self.assertEqual(result["reference_union"], 116)
        self.assertEqual(result["greedy_wrong_or_unresolved"], 0)
        self.assertEqual(result["greedy_control_errors"], 0)

    def test_no_partial_download_if_over_budget(self):
        with (
            TemporaryDirectory() as folder,
            patch(
                "requests.Session.get",
                side_effect=AssertionError("Unexpected download"),
            ),
            self.assertRaises(ValueError),
        ):
            e.verify(folder, fetch=True, max_mib=232)


if __name__ == "__main__":
    unittest.main()
