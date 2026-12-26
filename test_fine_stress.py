# SPDX-License-Identifier: MIT
"""Fast numerical checks for the separate inverse audit. No kit or CT required."""

import unittest

import fine_back
import fine_projection as fine
import fine_stress as stress
import numpy as np
from local_source import grid
from shift_measure import transfer


def spline():
    return {
        "transformation_matrix": [
            [2.0, 0.07, 0.0, 50.0],
            [0.0, 2.1, 0.01, 100.0],
            [0.01, 0.0, 2.05, 200.0],
        ],
        "deformation": {
            "centre": [1.0, 2.0, 3.0],
            "scale": 2.5,
            "control_points": [[5.0, 1.0, -1.0], [2.0, 2.0, 1.0], [2.0, 3.0, 4.0]],
            "weights": [[0.1, -0.05, 0.12], [0.0, 0.09, 0.02], [-0.04, 0.08, -0.05]],
            "affine": [
                [1.0, 2.0, -3.0],
                [0.02, 0.01, 0.0],
                [0.0, 0.01, 0.01],
                [0.01, -0.03, 0.02],
            ],
        },
    }


def check_jacobian(model, x):
    _, jac = model(x)
    for axis in range(3):
        step = np.eye(3)[axis] * 1e-3
        fd = (model(x + step)[0] - model(x - step)[0]) / 0.002
        np.testing.assert_allclose(jac[:, :, axis], fd, rtol=0, atol=2e-8)


class TestFineStress(unittest.TestCase):
    def test_all_controls_and_directions(self):
        roster = stress.directions()
        self.assertEqual(roster.shape, (26, 25, 3))
        self.assertEqual(len(stress.MAGNITUDES) * 26 * 25, 5850)
        np.testing.assert_allclose(np.linalg.norm(roster, axis=-1), 1, atol=1e-15)
        for site in range(25):
            self.assertEqual(
                set(map(tuple, roster[:, site])), set(map(tuple, stress.UNIT))
            )
        for batch in roster:
            self.assertEqual(len(set(map(tuple, batch))), 25)

    def test_nonlinear_geometry(self):
        t = spline()
        model = stress.radial_model(t)
        x = np.array([[15.0, -5.0, 31.0], [2.0, 6.0, 15.0]])
        target = x + np.array([[0.15, 0.004, -0.02], [-0.25, 0.17, 0.1]])
        check_jacobian(model, x)
        np.testing.assert_allclose(model(x)[0], fine.forward(x, t), rtol=0, atol=1e-12)
        delta = model(target)[0] - model(x)[0]
        solved = stress.newton(model, x, delta)
        np.testing.assert_allclose(solved, target, rtol=0, atol=1e-10)
        other, _ = fine_back.solve(x, delta, t)
        self.assertLessEqual(stress.peak(other - solved), stress.INVERSE_LIMIT)

    def test_unavailable_jacobian(self):
        with self.assertRaisesRegex(ValueError, "knot"):
            stress.radial_model(spline())(np.array([[2.0, 2.0, 1.0]]))

    def test_two_december_models(self):
        old = grid(fine.SAMPLE, fine.SEG)[stress.PATCH].reshape(-1, 3).astype(float)
        delta = np.array([0.15, -0.02, 0.27])
        for method in stress.METHODS:
            with self.subTest(placement=method):
                model = stress.december_model(method)
                check_jacobian(model, old)
                np.testing.assert_allclose(
                    model(old)[0], transfer(fine.SAMPLE, method, old), rtol=0, atol=1e-8
                )
                movement = model(old + delta)[0] - model(old)[0]
                solution = stress.newton(model, old, movement)
                np.testing.assert_allclose(solution, old + delta, rtol=0, atol=1e-9)

    def test_do_not_credit_partial_fields(self):
        first = stress.refusal(
            (
                ("local", "large", np.array([False, True, False])),
                ("stored", "lost", np.array([True, False, True])),
            )
        )
        self.assertEqual(first, {"stage": "local", "status": "large", "points": 1})
        self.assertIsNone(stress.refusal((("check", "ok", np.zeros(3, bool)),)))
        summary = stress.summarize([first, first])
        self.assertEqual(summary["accepted"], 0)
        self.assertEqual(summary["points_at_first_failure"], {"local": 2})
        self.assertNotIn("max_cycle_fine_error", summary)

    def test_published_totals_reconcile(self):
        report = stress.field.read_doc(stress.RESULT)
        self.assertEqual(
            [r["requested_fine_voxels"] for r in report["synthetic"]],
            list(stress.MAGNITUDES),
        )
        for method in stress.METHODS:
            total = report["synthetic_totals"][method]
            levels = [r[method] for r in report["synthetic"]]
            self.assertEqual(total["groups"], len(levels) * 26)
            self.assertEqual(
                total["accepted"], sum(len(x["accepted_offsets"]) for x in levels)
            )
            self.assertEqual(
                total["accepted"] + sum(total["refusals"].values()), total["groups"]
            )
            self.assertLessEqual(total["max_cycle_fine_error"], fine_back.TOLERANCE)
            self.assertEqual(total["cycle_rounding_differences"], 0)
            for row in levels:
                self.assertEqual(len(set(row["accepted_offsets"])), row["accepted"])
                self.assertEqual(
                    row["groups"], row["accepted"] + sum(row["refusals"].values())
                )
            self.assertEqual(report["recorded_stroke"][method]["accepted"], 1)


if __name__ == "__main__":
    unittest.main()
