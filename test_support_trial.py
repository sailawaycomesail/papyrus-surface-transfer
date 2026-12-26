# SPDX-License-Identifier: MIT
"""Geometry-only selection, synthetic boundary samples and offline receipt replay."""

import copy
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import support_trial as trial
from scipy.spatial import cKDTree


def patch_grid(y):
    r, c = np.indices((5, 5))
    return np.stack(
        [140 + 8 * c, 160 + np.full_like(c, y, dtype=float), 144 + 6 * r], -1
    )


def synthetic_bytes(start, stop):
    z, y, x = np.ogrid[tuple(slice(a, b) for a, b in zip(start, stop, strict=True))]
    return ((41 * z + 11 * y + 17 * x) % 251).astype("u1")


class SyntheticReader:
    def _load(self, key):
        index = np.array(list(map(int, key.split("/")[-3:])))
        block = synthetic_bytes(index * 128, (index + 1) * 128)
        return block.tobytes(), None


class TestSynthetic(unittest.TestCase):
    def test_motion_points_outward(self):
        for y, sign in ((25, -1), (38, 1)):
            row = trial.assess(
                patch_grid(y), np.array([128, 160, 128]), np.array([64] * 3), True
            )
            self.assertEqual(row["motion_y"], 3 * sign)
            self.assertEqual(row["reference_zyx"], [128, 160 + 4 * sign, 128])
            self.assertEqual(row["expanded_zyx"], [128] * 3)
            self.assertEqual(row["expanded_shape_zyx"], [64, 128, 64])
            self.assertEqual(row["outside"], 312**2)

    def test_selection_control_ignores_outside_count(self):
        shape = np.array([64] * 3)
        start = np.array([128, 160, 128])
        self.assertIsNone(trial.assess(patch_grid(31.5), start, shape, True))
        self.assertEqual(
            trial.assess(patch_grid(31.5), start, shape, False)["outside"], 0
        )
        self.assertEqual(
            trial.assess(patch_grid(25), start, shape, False)["outside"], 312**2
        )

    def test_no_room(self):
        start = np.array([128, 128, 128])
        shape = np.array([64] * 3)
        self.assertIsNone(trial.assess(patch_grid(25) - [0, 32, 0], start, shape, True))
        self.assertIsNone(
            trial.assess(patch_grid(21), start + [0, 32, 0], shape, False)
        )

    def test_exact_float32_only(self):
        origin = np.array([128, 160, 128])
        grid = patch_grid(25)
        np.testing.assert_array_equal(trial.rebased(grid, origin) + origin[::-1], grid)
        with self.assertRaises(ValueError):
            trial.rebased(grid + 1e-9, origin)

    def test_native_axes_multiple_boundaries(self):
        lo = [127, 111, 255]
        hi = [130, 137, 268]
        data = trial.reconstruct(SyntheticReader(), lo, hi)
        np.testing.assert_array_equal(data, synthetic_bytes(lo, hi))

    def test_no_padding_or_invalid_boxes(self):
        for lo, hi in (
            ([-1, 1, 1], [2, 2, 2]),
            ([1, 1, 1], [2, 2, 1]),
            ([1.0, 1.0, 1.0], [2, 2, 2]),
            ([0, 0, 0], [512] * 3),
            ([20713, 0, 0], [20715, 2, 2]),
        ):
            with self.assertRaises(ValueError):
                trial.reconstruct(None, lo, hi)


class TestTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = trial.read("plan.json")
        cls.objects = trial.read("objects.json")
        cls.lock = trial.read("lock.json")
        cls.checks = trial.read("checks.json")

    def test_separation_and_keys(self):
        exposed = list(trial.prior())
        self.assertEqual(len(exposed), 1327)
        self.assertIn((103, 46, 57), exposed)
        for row in self.plan["rows"]:
            old = trial.raw.prepare([trial.box(row)])["chunks_zyx"]
            self.assertGreaterEqual(cKDTree(exposed).query(old, p=np.inf)[0].min(), 2)
            self.assertEqual(
                set(trial.addresses(row, "expanded")), set(trial.addresses(row))
            )
            self.assertLessEqual(
                set(trial.addresses(row, "reference")), set(trial.addresses(row))
            )
            self.assertEqual(row["origin_zyx"][1] % 2, 0)
            self.assertEqual(len({tuple(trial.box(row, m)[0]) for m in trial.MODES}), 3)
            exposed.extend(map(tuple, old))
        self.assertEqual(len(set(exposed)), 1475)

    def test_malformed_receipts(self):
        for key in ("order", "timestamp", "pin", "header", "duplicate", "unavailable"):
            obj = copy.deepcopy(self.objects)
            attempts = obj["attempts"]
            if key == "order":
                attempts[0], attempts[1] = attempts[1], attempts[0]
            if key == "timestamp":
                attempts[0]["utc"] = self.lock["local_utc"]
            if key == "pin":
                obj["sha256"][attempts[-1]["key"]] = "bogus"
            if key == "header":
                obj["sha256"].pop(trial.raw.HEADER)
            if key == "duplicate":
                attempts.append(dict(attempts[-1]))
            if key == "unavailable":
                obj["unavailable"][attempts[0]["key"]] = {"status": 404}
            with self.subTest(key=key), self.assertRaises(ValueError):
                trial.check_receipt(self.plan, obj, self.lock)

    def test_incomplete_not_zero_filled(self):
        row = self.plan["rows"][0]
        missing = set(trial.addresses(row))
        checks = trial.reconstruct_case(None, row, missing)
        for mode in trial.MODES:
            self.assertEqual(
                set(checks["views"][mode]["unavailable"]),
                set(trial.addresses(row, mode)),
            )
            self.assertNotIn("sha256", checks["views"][mode])

    def test_false_equality(self):
        checks = copy.deepcopy(self.checks)
        checks["rows"][0]["views"]["expanded"]["direct_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            trial.summarize(self.plan, self.objects, checks)

    def test_explicit_cold_budget(self):
        with (
            patch.object(trial, "replay", return_value=self.plan),
            TemporaryDirectory() as cache,
            patch("requests.Session.get", side_effect=AssertionError("Unexpected GET")),
        ):
            for where, fetch, limit in (
                (None, True, 297),
                (cache, False, 297),
                (cache, True, None),
                (cache, True, 481),
                (cache, True, 296),
            ):
                with (
                    self.subTest(fetch=fetch, limit=limit),
                    self.assertRaises((OSError, ValueError)),
                ):
                    trial.verify(where, fetch=fetch, max_mib=limit)

    def test_original_plan_and_receipts_offline(self):
        with patch(
            "requests.Session.get", side_effect=AssertionError("Unexpected GET")
        ):
            result = trial.verify()
        self.assertFalse(result["reconstructed"])
        self.assertEqual(result["requested_keys"], 148)
        self.assertEqual(result["verified_payload_bytes"], 310378496)
        self.assertEqual(result["modeled_outside"], 6136)
        self.assertEqual(result["unavailable"], 0)
        for mode, total in (
            ("original", 143441920),
            ("expanded", 207781888),
            ("reference", 143441920),
        ):
            self.assertEqual(
                result["views"][mode], {"complete": 8, "different": 0, "voxels": total}
            )


if __name__ == "__main__":
    unittest.main()
