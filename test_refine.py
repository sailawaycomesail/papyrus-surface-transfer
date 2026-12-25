"""Check separation, errors and the sensitivity of the optional smooth model offline."""

import unittest
import json
from copy import deepcopy

import numpy as np
from coarse import PAIRS
from mesh import read_registration, project, RESULTS
from refine import fit


class Refinement(unittest.TestCase):
    def test_archived_distances(self):
        for sample in PAIRS:
            with self.subTest(sample=sample):
                reg = read_registration(sample)
                trial = json.loads((RESULTS / f"refinement-{sample}.json").read_text())
                pts = trial["points"]
                self.assertEqual(len(pts), 72)
                self.assertTrue(
                    all(p["reliable"] and p["split"] == "unseen" for p in pts)
                )
                x = np.array([p["old_xyz"] for p in pts])
                y = np.array([p["new_xyz"] for p in pts])
                self.assertEqual(np.unique(x, axis=0).shape[0], 72)
                self.assertEqual(
                    np.unique(x[:, 2], return_counts=True)[1].tolist(), [6] * 12
                )
                prev_z = np.array([p["old_xyz"][2] for p in reg["points"]])
                self.assertGreaterEqual(np.min(np.abs(x[:, 2, None] - prev_z)), 128.0)
                for name, pred in (
                    ("identity", x),
                    ("affine", project(x, reg["matrix"])),
                    ("smooth", fit(reg)(x)),
                ):
                    error = np.linalg.norm(pred - y, axis=1)
                    np.testing.assert_allclose(
                        error, [p[name + "_error"] for p in pts], atol=1e-8
                    )
                    stats = trial["distances_in_native_voxels"][name]
                    for percentile, key in (
                        (50, "median"),
                        (95, "p95"),
                        (100, "maximum"),
                    ):
                        self.assertAlmostEqual(
                            stats[key], np.percentile(error, percentile), places=7
                        )
                wins = sum(p["smooth_error"] < p["affine_error"] for p in pts)
                self.assertEqual(trial["smooth_beats_affine"], wins)

    def test_excluded_landmarks_cannot_move_predictions(self):
        for sample in PAIRS:
            reg = read_registration(sample)
            changed = deepcopy(reg)
            for point in changed["points"]:
                if not point["used_for_fit"]:
                    point["new_xyz"] = [1e5, -1e5, 0]
            x = np.array([p["old_xyz"] for p in reg["points"]]).reshape(7, 12, 3)
            np.testing.assert_allclose(fit(reg)(x), fit(changed)(x), rtol=0, atol=1e-9)
