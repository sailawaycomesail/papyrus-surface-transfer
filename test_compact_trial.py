# SPDX-License-Identifier: MIT
"""Synthetic crop checks, incomplete inputs, and offline trial replay."""

import copy
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import compact_trial as trial


class TestShift(unittest.TestCase):
    def test_even_search_against_enumeration(self):
        # Sweep each possible slack and origin phase. A centered interval may
        # gain or lose one boundary block when moved in either direction.
        start, slack = np.indices((256, 16)).reshape(2, -1)
        lower = start + slack // 2
        upper = lower + 64 - slack
        a = np.column_stack([start] * 3)
        n = np.full_like(a, 64)
        pts = np.empty((len(a), 25, 3))
        pts[:, :12] = (lower + 24)[:, None, None]
        pts[:, 12:] = (upper - 25)[:, None, None]
        chosen = trial.independent(pts, a, n)
        expected = []
        for h, l, u in zip(start.tolist(), lower.tolist(), upper.tolist(), strict=True):
            scores = [
                ((j + 63) // 128 - j // 128 + 1, abs(j - h), j - h, j)
                for j in range(max(0, u - 64), l + 1)
                if not (j - h) % 2
            ]
            expected.append(min(scores)[-1])
        np.testing.assert_array_equal(chosen, np.column_stack([expected] * 3))
        self.assertTrue(np.all((chosen - a) % 2 == 0))
        self.assertEqual(set(np.unique(chosen - a)), {-8, -6, -4, -2, 0, 2, 4, 6})

    def test_reject_short_guard(self):
        with self.assertRaises(ValueError):
            trial.independent(
                np.full((1, 25, 3), 41.5), np.zeros((1, 3), int), np.full((1, 3), 64)
            )

    def test_crop_intersection_moves_only_edges(self):
        row = {
            "canonical_zyx": [6, 2, 4],
            "compact_zyx": [0, 6, 2],
            "shape_zyx": [17, 23, 26],
        }
        native = np.arange(30**3, dtype=np.int32).reshape(30, 30, 30).astype(np.uint8)
        both = []
        for mode in trial.MODES:
            (z, y, x), _ = trial.boxes([row], mode)[0]
            crop = native[z : z + 17, y : y + 23, x : x + 26]
            both.append(trial.overlap(crop, row, mode))
        for common in both:
            np.testing.assert_array_equal(common, native[6:17, 6:25, 4:28])
        self.assertEqual(trial.difference(*both)["different"], 0)

    def test_manual_sampling(self):
        origin = np.array([100, 220, 300])
        ct = np.random.default_rng(311).integers(
            0, 256, size=(96, 96, 96), dtype=np.uint8
        )
        i, j = np.indices((5, 5))
        xyz = np.stack([34.25 + 6 * j, 35.125 + 6 * i, 43.375 + i + j], axis=-1)
        absolute = xyz + origin[::-1]
        rounded = np.rint(xyz[..., ::-1]).astype(int).reshape(25, 3) + origin
        cubes, zero = trial.direct_samples(ct, origin, absolute, rounded)
        np.testing.assert_array_equal(cubes, trial.paired.cubes(ct, xyz))
        np.testing.assert_array_equal(zero, trial.paired.surface_image(ct, xyz))


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = trial.read("plan.json")
        cls.receipt = trial.read("objects.json")
        cls.payload = (trial.ROOT / "samples.zip").read_bytes()
        cls.arrays = trial.unpack(cls.plan, cls.receipt["unavailable"], cls.payload)

    def test_separation(self):
        history = trial.read("history.json")
        exposed = history["verified_zyx"] + history["failed_zyx"]
        self.assertEqual(len(exposed), 1159)
        for row in self.plan["rows"]:
            before = trial.raw.prepare(trial.boxes([row], "canonical"))["chunks_zyx"]
            after = trial.raw.prepare(trial.boxes([row], "compact"))["chunks_zyx"]
            minimum = cKDTree(exposed).query(before, p=np.inf)[0].min()
            self.assertGreaterEqual(minimum, 2)
            self.assertLess(set(map(tuple, after)), set(map(tuple, before)))
            exposed.extend(before)
        self.assertEqual(len(exposed), 1327)

    def test_partial_pair(self):
        first = self.plan["rows"][0]
        s = first["segment"]
        canonical = trial.addresses(first, "canonical")
        compact = trial.addresses(first, "compact")
        missed = next(iter(set(canonical) - set(compact)))
        evidence = trial.read("checks.json")
        evidence[s]["inputs"]["canonical"] = {"unavailable": [missed]}
        evidence[s].pop("shared")
        only = {k: v for k, v in self.arrays.items() if k[:2] == (s, "compact")}
        report = trial.compare(first, evidence, only, {missed})
        self.assertFalse(report["paired"])
        self.assertNotIn("overlap", report)
        self.assertEqual(report["views"]["canonical"], {"unavailable": [missed]})
        self.assertIn("zero", report["views"]["compact"])

    def test_both_unavailable(self):
        row = self.plan["rows"][0]
        missing = {trial.addresses(row, "compact")[0]}
        evidence, arrays = trial.extract({"rows": [row]}, None, missing)
        self.assertFalse(arrays)
        result = trial.compare(row, evidence, arrays, missing)
        self.assertFalse(result["paired"])

    def test_tampered_archive_and_receipt(self):
        with self.assertRaises(ValueError):
            trial.unpack(self.plan, {}, self.payload + b"extra")
        bad = copy.deepcopy(self.receipt)
        bad["attempts"][0]["status"] = 404
        with self.assertRaises(ValueError):
            trial.check_receipt(self.plan, bad)

    def test_offline(self):
        with patch(
            "requests.Session.get", side_effect=AssertionError("Unexpected GET")
        ):
            result = trial.verify()
        self.assertEqual(result["complete_pairs"], 8)
        self.assertEqual(result["controls"], 200)
        self.assertEqual(result["planned_chunks"], {"canonical": 168, "compact": 114})
        self.assertEqual(result["changed_controls"], 0)
        for key, n in (("overlap", 137343488), ("cubes", 439400), ("zero", 778752)):
            self.assertEqual(result["totals"][key], {"bytes": n, "different": 0})

    def test_header_counts_toward_budget(self):
        with (
            TemporaryDirectory() as empty,
            patch("requests.Session.get", side_effect=AssertionError("Unexpected GET")),
            self.assertRaises(ValueError),
        ):
            trial.verify(empty, fetch=True, max_mib=336)

    def test_post_hoc_first_field(self):
        for mode in trial.MODES:
            data = self.arrays["20250511003658", mode, "cubes"].reshape(25, -1)
            self.assertEqual((data[12].min(), data[12].max()), (44, 61))
            flat = np.flatnonzero(np.ptp(data, axis=1) == 0)
            self.assertEqual(flat.tolist(), [15, 16, 20, 21, 22, 23, 24])
            self.assertTrue(np.all(data[flat] == 31))


if __name__ == "__main__":
    unittest.main()
