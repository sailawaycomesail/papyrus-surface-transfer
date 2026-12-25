"""Offline validation of expanded fits, the height split and both export directions."""

from __future__ import annotations

import json
import unittest

import ct
import numpy as np
from expand_measure import EXCLUSION, OUTPUT, SOURCES, extra_catalog
from expand_models import apply_transform, fit_and_select, make_doc
from expand_texture import ncc
from expand_validate import aggregate, distance_bounds


class ExpansionNumerics(unittest.TestCase):
    def test_linear_and_inverse(self):
        rng = np.random.default_rng(235)
        x = rng.normal(size=(60, 3)) * 50
        matrix = np.array(
            [[1.05, 0.02, 0, 17], [0.01, 1.02, 0.04, 6], [0.03, 0, 0.94, -13]]
        )
        y = x @ matrix[:, :3].T + matrix[:, 3]
        doc = make_doc(x, y, matrix, 0.03, with_inverse=True)
        query = x.reshape(3, 20, 3)
        answer = apply_transform(doc, query)
        np.testing.assert_allclose(answer, y.reshape(query.shape), atol=1e-11)
        np.testing.assert_allclose(
            apply_transform(doc, answer, reverse=True), query, atol=1e-11
        )
        with self.assertRaises(ValueError):
            apply_transform(doc, np.ones(4))
        doc["deformation"]["kernel"] = "+r"
        with self.assertRaises(ValueError):
            apply_transform(doc, x)

    def test_fit_without_training_curvature(self):
        rng = np.random.default_rng(39484)
        x = rng.uniform(0, 100, (36, 3))
        x[:, 2] = np.repeat(np.arange(6) * 30.0, 6)
        y = x.copy()
        y[:, 0] += 0.2 * np.sin(x[:, 2] / 50)
        _, _, affine, warp, _ = fit_and_select(x, y)
        self.assertLess(
            np.linalg.norm(apply_transform(warp, x) - y),
            np.linalg.norm(apply_transform(affine, x) - y),
        )
        self.assertLess(warp["deformation"]["inverse"]["round_trip_max"], 1.0e-3)

    def test_constant_and_scaled_texture(self):
        x = np.arange(27).reshape(3, 3, 3)
        self.assertAlmostEqual(ncc(x, x * 2 + 30), 1.0)
        self.assertIsNone(ncc(x, np.zeros_like(x)))

    def test_noninjective_example_does_not_pass_bound(self):
        # A tent deformation collapses distinct points on a ray, so this
        # sufficient criterion cannot provide a positive lower bound.
        doc = {
            "transformation_matrix": np.eye(3, 4).tolist(),
            "deformation": {
                "weights": [[1, 0, 0]],
                "affine": np.zeros((4, 3)).tolist(),
                "scale": 1.0,
            },
        }
        self.assertEqual(distance_bounds(doc)["distance_ratio_lower"], 0.0)

    def test_catalog_scope(self):
        before = set(ct.catalog())
        with extra_catalog():
            self.assertLessEqual(set(SOURCES), set(ct.catalog()))
        self.assertEqual(before, set(ct.catalog()))


class ArchivedExpansion(unittest.TestCase):
    def test_archived_fits_and_splits(self):
        self.assertEqual(len(SOURCES), 10)
        for sample, src in SOURCES.items():
            with self.subTest(sample=sample):
                report = json.loads((OUTPUT / f"{sample}.json").read_text())
                self.assertEqual(report["comparison_sha256"], src["comparison_sha256"])
                a, b = [src["volumes"][src[field]] for field in ("old_id", "new_id")]
                self.assertEqual(
                    (a["scan_id"], a["pixel_size_um"]),
                    (b["scan_id"], b["pixel_size_um"]),
                )
                pts = report["points"]
                self.assertEqual(len(pts), 168)
                self.assertGreater(
                    min(p["distance_to_published_landmark"] for p in pts), EXCLUSION
                )
                train = np.array([p["split"] == "train" and p["reliable"] for p in pts])
                used = np.array([p["used_for_fit"] for p in pts])
                test = np.array([p["split"] == "test" for p in pts])
                good = np.array([p["reliable"] for p in pts])
                x = np.array([p["old_xyz"] for p in pts])
                y = np.array([p["new_xyz"] for p in pts])
                self.assertEqual(len(np.unique(x[test, 2])), 9)
                self.assertEqual(len(np.unique(x[~test, 2])), 19)
                self.assertGreaterEqual(
                    np.abs(x[test, 2, None] - x[~test, 2]).min(), 192
                )
                self.assertFalse((used & test).any())
                cv, keep, affine, smooth, kind = fit_and_select(x[train], y[train])
                self.assertEqual(kind, report["selected_model"])
                np.testing.assert_array_equal(used[train], keep)
                np.testing.assert_allclose(
                    [r["score"] for r in cv],
                    [r["score"] for r in report["training_height_cv"]],
                    atol=1.0e-8,
                )
                for which, doc in [
                    ("affine", affine),
                    ("selected", smooth if kind == "smooth" else affine),
                ]:
                    exported = json.loads(
                        (OUTPUT / "transforms" / f"{sample}-{which}.json").read_text()
                    )
                    self.assertEqual(exported["fixed_volume"], report["new_id"])
                    np.testing.assert_allclose(exported["moving_landmarks"], x[used])
                    np.testing.assert_allclose(exported["fixed_landmarks"], y[used])
                    observed = apply_transform(exported, x)
                    np.testing.assert_allclose(
                        observed, apply_transform(doc, x), atol=1.0e-8, rtol=1.0e-11
                    )
                    errors = np.linalg.norm(observed - y, axis=1)
                    np.testing.assert_allclose(
                        errors, [p["errors"][which] for p in pts], atol=1.0e-8
                    )
                    self.assertAlmostEqual(
                        np.median(errors[test & good]),
                        report["test"][which]["median"],
                        places=7,
                    )
                    self.assertAlmostEqual(
                        np.percentile(errors[test & good], 95),
                        report["test"][which]["p95"],
                        places=7,
                    )
                    self.assertLess(
                        np.linalg.norm(
                            apply_transform(exported, observed, reverse=True) - x,
                            axis=1,
                        ).max(),
                        0.1,
                    )
                texture = json.loads(
                    (OUTPUT / "texture" / f"{sample}.json").read_text()
                )
                self.assertEqual(
                    [s["index_in_report"] for s in texture["sites"]],
                    list(np.flatnonzero(test)),
                )

    def test_pooled_statistics(self):
        saved = json.loads((OUTPUT / "summary.json").read_text())
        result = aggregate()
        self.assertEqual(saved["texture"], result["texture"])
        self.assertEqual(result["n_heights"], 90)
        for sample, row in result["scans"].items():
            for key in ("forward_bounds", "reverse_bounds"):
                bound = row[key]
                self.assertGreater(bound["distance_ratio_lower"], 0.90)
                self.assertGreater(bound["affine_determinant"], 0.0)
                self.assertAlmostEqual(
                    saved["scans"][sample][key]["distance_ratio_lower"],
                    bound["distance_ratio_lower"],
                )
        for field in ("published", "affine", "selected"):
            self.assertAlmostEqual(
                saved["pooled"][field]["median"], result["pooled"][field]["median"]
            )


if __name__ == "__main__":
    unittest.main()
