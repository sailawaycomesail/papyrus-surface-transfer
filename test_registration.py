"""Offline numerical checks and an audit of the archived 252 correspondences."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
from coarse import PAIRS
from ct import Volume, catalog
from export import to_villa
from register import OUT, fit_affine, match, ncc, subvoxel


class Numerics(unittest.TestCase):
    def test_ncc_matches_pearson(self):
        rng = np.random.default_rng(607)
        search = rng.normal(size=(12, 10, 9))
        for w in (3, 4):
            template = rng.normal(size=(w, w, w))
            scores = ncc(search, template)
            self.assertEqual(scores.shape, tuple(size - w + 1 for size in search.shape))
            for index in [(0, 0, 0), (1, 2, 3), tuple(np.array(scores.shape) - 1)]:
                block = search[tuple(slice(i, i + w) for i in index)]
                expected = np.corrcoef(template.ravel(), block.ravel())[0, 1]
                self.assertAlmostEqual(scores[index], expected, places=10)

    def test_xyz_direction_and_contrast(self):
        # Old coordinates [x,y,z] should move by [+3,-5,+19] in the new volume.
        rng = np.random.default_rng(2001)
        a = rng.integers(20, 110, (64, 64, 64), dtype=np.uint8)
        b = np.zeros((192, 64, 64), dtype=np.uint8)
        b[83:147, :59, 3:] = 2 * a[:, 5:, :61] + 5
        old, new = Mock(), Mock()
        old.chunk.return_value = a
        new.box.return_value = b
        p = match(old, new, 0, ("test", (5, 6, 7)))
        self.assertTrue(p["reliable"])
        np.testing.assert_allclose(p["old_xyz"], [479.5, 415.5, 351.5])
        np.testing.assert_allclose(
            np.subtract(p["new_xyz"], p["old_xyz"]), [3, -5, 19], atol=0.03
        )
        old.chunk.return_value = np.zeros_like(a)
        self.assertFalse(match(old, new, 0, ("test", (5, 6, 7)))["reliable"])

    def test_quadratic(self):
        d = np.array([0.16, -0.31, 0.09])
        u = np.indices((3, 3, 3)).reshape(3, -1) - 1 - d[:, None]
        h = np.array([[3, 0.2, 0.1], [0.2, 1, 0.2], [0.1, 0.2, 1.4]])
        scores = (-np.sum(u * (h @ u), axis=0)).reshape(3, 3, 3)
        np.testing.assert_allclose(
            subvoxel(scores, np.ones(3, dtype=int)), d, atol=1e-12
        )

    def test_box_assembly(self):
        # No HTTP requests. Use an artificial 2x2x2 chunk volume.
        volume = Volume.__new__(Volume)
        volume.shape = (128, 128, 128)
        block = np.random.default_rng(42).integers(
            0, 255, size=volume.shape, dtype=np.uint8
        )
        volume.chunk = lambda idx: block[tuple(slice(j * 64, j * 64 + 64) for j in idx)]
        np.testing.assert_array_equal(
            volume.box([17, 40, 59], [56, 56, 52]), block[17:73, 40:96, 59:111]
        )
        with self.assertRaises(ValueError):
            volume.box([100, 98, 86], [40, 20, 18])


class Audit(unittest.TestCase):
    def test_three_archived_fits(self):
        for sample, (old, new) in PAIRS.items():
            with self.subTest(sample=sample):
                manifest = catalog()[sample]
                for field in ["scan_id", "pixel_size_um"]:
                    self.assertEqual(manifest[old][field], manifest[new][field])
                report = json.loads((OUT / f"{sample}.json").read_text())
                self.assertEqual((old, new), (report["old_id"], report["new_id"]))
                pts = report["points"]
                train = np.array([p["split"] == "train" and p["reliable"] for p in pts])
                test = np.array([p["split"] == "test" for p in pts])
                self.assertEqual(len(pts), 84)
                self.assertEqual(test.sum(), 20)
                self.assertTrue(all(p["reliable"] for p in pts if p["split"] == "test"))
                x = np.column_stack(([p["old_xyz"] for p in pts], np.ones(len(pts))))
                y = np.array([p["new_xyz"] for p in pts])
                # Held-out full-resolution search boxes do not overlap training boxes.
                self.assertGreaterEqual(
                    np.abs(x[test, 2, None] - x[train, 2]).min(), 192.0
                )
                self.assertEqual(len(np.unique(x[test, 2])), 5)
                matrix, used = fit_affine(x, y, train)
                np.testing.assert_allclose(matrix.T, report["matrix"], atol=1e-9)
                self.assertTrue((used == [p["used_for_fit"] for p in pts]).all())
                z = y.copy()
                z[test] = 1e7
                np.testing.assert_allclose(
                    matrix, fit_affine(x, z, train)[0], atol=1e-10
                )
                err = np.linalg.norm(y - x @ matrix, axis=1)
                np.testing.assert_allclose(
                    err, [p["residual_voxels"] for p in pts], atol=1e-9
                )
                self.assertAlmostEqual(
                    np.median(err[test]), report["test_affine"]["median"]
                )
                self.assertAlmostEqual(
                    np.percentile(err[test], 95), report["test_affine"]["p95"]
                )
                self.assertLess(err[test].max(), 2.0)
                self.assertTrue(
                    (err[test] < np.linalg.norm(y[test] - x[test, :3], axis=1)).all()
                )
                fwd, rev = [to_villa(report, inverse=d) for d in [False, True]]
                for filename, data in (fwd, rev):
                    saved = json.loads((OUT / "transforms" / filename).read_text())
                    self.assertEqual(data["fixed_volume"], saved["fixed_volume"])
                    self.assertEqual(len(saved["fixed_landmarks"]), used.sum())
                    np.testing.assert_allclose(
                        data["transformation_matrix"],
                        saved["transformation_matrix"],
                        atol=1e-9,
                    )
                a, b = [
                    np.vstack([entry["transformation_matrix"], [0, 0, 0, 1]])
                    for _, entry in (fwd, rev)
                ]
                np.testing.assert_allclose(b @ a, np.eye(4), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
