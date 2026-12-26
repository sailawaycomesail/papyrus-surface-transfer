# SPDX-License-Identifier: MIT
"""Synthetic derivative, displacement, rounding, refusal and paired-count tests."""

import unittest

import fieldmap_compare as bench
import fine_projection as fine
import numpy as np


def example():
    return {
        "transformation_matrix": [
            [2.0, 0.3, 0.1, 59.0],
            [0.1, 2.2, -0.2, 17.0],
            [0.3, -0.1, 2.4, 13.0],
        ],
        "deformation": {
            "kernel": "-r",
            "centre": [1.0, -2.0, 0.5],
            "scale": 3.1,
            "control_points": [[8.0, 4.0, 5.0], [3.0, 6.0, 9.0]],
            "affine": [
                [0.5, 0.6, -0.7],
                [0.02, -0.06, 0.01],
                [0.04, -0.13, 0.01],
                [0.04, 0.1, -0.12],
            ],
            "weights": [[0.13, -0.02, 0.21], [0.05, 0.2, -0.11]],
        },
    }


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[20.0, 10.0, 11.0], [33.0, 27.0, 34.0]])
        self.t = example()
        self.delta = np.array([[0.41, -0.05, -0.22], [0.03, -0.01, -0.02]])

    def test_derivative(self):
        eps = 1e-4
        diff = np.stack(
            [
                (fine.forward(self.x + e, self.t) - fine.forward(self.x - e, self.t))
                / (2 * eps)
                for e in np.eye(3) * eps
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            bench.jacobian(self.x, self.t), diff, atol=2e-9, rtol=0
        )

    def test_knot_is_ambiguous(self):
        p = np.array([self.t["deformation"]["control_points"][0]], float)
        proposals = bench.proposals(p, self.delta[:1], self.t)
        self.assertTrue(np.isnan(proposals["jacobian"]).all())
        self.assertTrue(np.isfinite(proposals["nonlinear"]).all())
        with self.assertRaisesRegex(ValueError, "negative radial"):
            self.t["deformation"]["kernel"] = "other"
            bench.jacobian(p, self.t)

    def test_displacement_not_absolute(self):
        trial = bench.proposals(self.x, self.delta, self.t)
        self.assertEqual(list(trial), list(bench.METHODS))
        linear = np.asarray(self.t["transformation_matrix"])[:, :3]
        np.testing.assert_allclose(
            (trial["linear"] - self.x) @ linear.T, self.delta, atol=1e-12
        )
        d = trial["jacobian"] - self.x
        np.testing.assert_allclose(
            np.einsum("nij,nj->ni", bench.jacobian(self.x, self.t), d),
            self.delta,
            atol=1e-12,
        )
        a = fine.forward(trial["nonlinear"], self.t)
        b = fine.forward(self.x, self.t)
        np.testing.assert_allclose(a - b, self.delta, atol=1.1e-9, rtol=0)
        np.testing.assert_allclose(
            trial["pitch"] - self.x, self.delta * (2.215 / 8.64), atol=1e-12
        )

    def test_storage_loss_and_unavailable(self):
        tiny = self.x + np.array([1e-10, 0, 0])
        pred = tiny.copy()
        pred[1] = np.nan
        target = fine.forward(self.x, self.t).astype("<f4")
        scores, lost = bench.errors(self.x, self.delta, target, pred, self.t)
        np.testing.assert_array_equal(lost, [True, False])
        self.assertTrue(np.isnan(scores[1]).all())
        self.assertEqual(scores[0, 2], 0)
        self.assertAlmostEqual(scores[0, 0], np.linalg.norm(self.delta[0]))

    def test_counts_include_losses_and_failed_proposals(self):
        errors = np.ones((5, 4, 3))
        errors[:, 0, 0] = [0.5, 1 + bench.TIE / 2, 1.01, 1, np.nan]
        errors[:, 1, 2] = [0, 0, 0.003, 0.004, 0.008]
        errors[:, 2, :] = np.nan
        gone = np.zeros((5, 4), bool)
        gone[2, 1] = True
        out = bench.metrics(errors, gone, np.zeros_like(gone))
        self.assertEqual(out["pitch"]["stored"]["wins_ties_losses"], [1, 2, 1])
        self.assertEqual(out["pitch"]["invalid"], 1)
        self.assertEqual(out["linear"]["lost"], 1)
        self.assertEqual(out["linear"]["cycles_over_limit"], 2)
        self.assertEqual(out["jacobian"]["invalid"], 5)
        self.assertIsNone(out["jacobian"]["raw"])

    def test_replay_discrepancies(self):
        expected = {"a": [1, 0.5]}
        bench.compare({"a": [1, 0.5 + 1e-12]}, expected)
        for bad in (
            {"a": [2, 0.5]},
            {"a": [True, 0.5]},
            {"a": [1, float("nan")]},
            {"a": [1, 0.51]},
            {"a": []},
            {},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.compare(bad, expected)


if __name__ == "__main__":
    unittest.main()
