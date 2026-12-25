"""Tests for the independent pitch audit. No CT cache or network needed."""

from itertools import product
from unittest import TestCase, main
from unittest.mock import Mock

import numpy as np

import pitch_check as pc
import pitch_study


class NumericTests(TestCase):
    def test_four_layer_integer_pooling(self):
        a = np.broadcast_to(
            np.arange(109, dtype="u1")[:, None, None], (109, 128, 128)
        ).copy()
        a[13:17, 0, 0] = [11, 11, 12, 12]
        a[13:17, 0, 1] = [254, 255, 255, 255]
        out = pc.pool(a.tobytes())
        np.testing.assert_array_equal(out[:, 2, 3], np.arange(14, 97, 4))
        np.testing.assert_array_equal(out[0, 0, :3], [12, 255, 14])

    def test_half_pixel_and_native_zero_phase(self):
        recipe = {
            "level": 0,
            "aligned_step": 0.05,
            "native_step_rc": [0.2, 0.2],
            "measured_step_rc": [0.05, 0.05],
        }
        a = pc.coordinates(recipe, [128, 256])
        np.testing.assert_allclose([v[0] for v in a["aligned"]], [6.425, 12.825])
        np.testing.assert_allclose([v[0] for v in a["native"]], [6.2, 12.6])
        np.testing.assert_allclose(a["native"][0], np.arange(31, 66) * 0.2)

    def test_analytic_xyz_sign_one_sided_edges_and_hole(self):
        r, c = np.indices((7, 8))
        g = np.stack([8 + 2 * c, 4 + 3 * r, 20 + 4 * c + 5 * r], axis=-1)
        axes = np.array([1.25, 1.75, 2.25]), np.array([2.5, 3.5, 4.5, 5.5])
        x, n = pc.frame(g, axes)
        np.testing.assert_allclose(x[0, 0], [13, 7.75, 36.25])
        normal = np.array([12, 10, -6]) / np.sqrt(280)
        np.testing.assert_allclose(n, np.broadcast_to(normal, n.shape))
        g[1, 2] = -1
        with self.assertRaisesRegex(ValueError, "Hole"):
            pc.frame(g, axes)

    def test_sample_at_eight_chunk_corner_and_missing_digest(self):
        vol = Mock(shape=(128, 128, 128))
        # Near this corner every sample equals x+y+z.
        ramp = np.indices((64, 64, 64), dtype="i2").sum(0)
        blocks = {
            k: (ramp + 64 * sum(k)).astype("u1") for k in product((0, 1), repeat=3)
        }
        vol.chunk.side_effect = blocks.__getitem__
        p = np.array([[63.25, 63.5, 63.25]])
        with self.assertRaisesRegex(ValueError, "Unrecorded"):
            pc.sample(vol, p, {}, set())
        vol.chunk.assert_not_called()
        allowed = {k: pc.sha(v) for k, v in blocks.items()}
        seen = set()
        np.testing.assert_array_equal(pc.sample(vol, p, allowed, seen), [190])
        self.assertEqual(seen, set(blocks))
        allowed[0, 0, 0] = "changed"
        with self.assertRaisesRegex(ValueError, "Changed raw CT"):
            pc.sample(vol, p, allowed, set())

    def test_bilinear_half_up_and_absent_halo(self):
        source = (np.arange(6), np.arange(10))
        target = (np.array([2.5]), np.array([4.5, 5.5]))
        stack = np.arange(60, dtype="u1").reshape(1, 6, 10)
        np.testing.assert_array_equal(pc.restore(stack, source, target), [[[30, 31]]])
        with self.assertRaisesRegex(ValueError, "halo"):
            pc.weights(source[0], np.array([0.5]), True)

    def test_integer_correlation_nulls_ties_and_exposures(self):
        a = np.arange(256, dtype="u1")
        self.assertEqual(pc.pearson(a, 255 - a), -1)
        self.assertIsNone(pc.pearson(a, np.zeros_like(a)))

        def site(score, prior):
            return {
                "prior": prior,
                "correlations": dict.fromkeys(pc.METHODS, score) | {"native": 0.5},
            }

        groups = pc.aggregation(
            {
                "a": site(0.5, 0),
                "b": site(0.75, 2),
                "c": site(None, 0),
                pc.CONTROL + "-1": site(0.25, 0),
            }
        )
        self.assertEqual(groups["six"]["aligned"]["median_change"], 0.125)
        self.assertEqual(groups["clean"]["aligned"]["tied"], 1)
        self.assertEqual(groups["clean"]["aligned"]["count"], 1)
        self.assertEqual(groups["control"]["aligned"]["higher"], 0)


class ArchivedRestorations(TestCase):
    def test_all_bilinear_and_cubic_arrays_against_the_study(self):
        # The checker uses its own interpolation matrices. Compare the saved
        # digests with the study's SciPy implementation, one site at a time.
        plan = pc.read(pc.ROOT / "plan.json")["segments"]
        report = pc.read(pc.ROOT / "check.json")
        study = pc.read(pc.ROOT / "study.json")
        self.assertEqual(pc.digest(pc.ROOT / "study.json"), report["study_sha256"])
        self.assertEqual(report["summary"], study["summary"])
        self.assertEqual(len(report["sites"]), 21)
        self.assertEqual(set(study["sites"]), set(report["sites"]))
        for name, row in report["sites"].items():
            with self.subTest(site=name):
                rec = study["sites"][name]
                a = pitch_study.load_case(name, rec)
                restored = pitch_study.maps(
                    a, plan[rec["segment"]]["recipe"], rec["origin_rc"]
                )
                self.assertEqual(
                    {k: pc.sha(restored[k]) for k in ("cubic", "native", "measured")},
                    row["restored_sha256"],
                )


if __name__ == "__main__":
    main()
