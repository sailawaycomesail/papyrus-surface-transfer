# SPDX-License-Identifier: MIT
"""Independent topology and coordinate tests. No scan reads."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import local_source
import local_v2
import numpy as np
import region_grids as g
from scipy.ndimage import binary_opening, minimum_filter
from scipy.spatial import Delaunay


class GridTests(unittest.TestCase):
    def test_orphans_holes_and_hull_boundary(self):
        a = np.array([[2, 2, 1, 2], [2, 2, 5, 2], [0, 2, 6, 0], [2, 2, 2, 2]], np.uint8)
        clip, bits = g.topology(a)
        want = np.zeros_like(clip)
        want[:2, :2] = True
        np.testing.assert_array_equal(clip, want)
        np.testing.assert_array_equal((bits & 2) != 0, (a == 2) & ~want)
        self.assertEqual(bits[0, 0], 1 + 4 + 8 + 16 + 32)
        self.assertEqual(bits[2, 0], 0)
        self.assertFalse((bits & 128).any())
        self.assertEqual(g.incidents(clip).sum(), 4)
        a[0, 0] = 3
        with self.assertRaises(ValueError):
            g.topology(a)

    def test_topology_against_cell_enumeration(self):
        rng = np.random.default_rng(43)
        a = np.full((22, 24), 2, np.uint8)
        a[:10] = rng.choice([0, 1, 2, 2, 2, 5, 6], size=(10, 24))
        clip, bits = g.topology(a)
        for values, shift in [(a != 0, 0), (a == 2, 1)]:
            faces, counts = np.zeros_like(values), np.zeros_like(a)
            for r, c in np.ndindex(a.shape[0] - 1, a.shape[1] - 1):
                if values[r : r + 2, c : c + 2].all():
                    counts[r : r + 2, c : c + 2] += 1
                    faces[r, c] = True
            retained = counts > 0 if shift else values
            if shift:
                np.testing.assert_array_equal(clip, retained)
            np.testing.assert_array_equal(
                (bits & (4 << shift)) != 0, retained & (counts < 4)
            )
            np.testing.assert_array_equal((bits & (16 << shift)) != 0, faces)
            np.testing.assert_array_equal(
                (bits & (64 << shift)) != 0,
                minimum_filter(retained, size=9, mode="constant"),
            )

    def test_even_center_and_unlisted_zyx(self):
        self.assertEqual(g.nearest(np.ones((4, 6), bool)), [1, 2])
        self.assertIsNone(g.nearest(np.zeros((4, 6), bool)))
        xyz = np.array(
            [
                [[0, 0, 0], [128, 0, 0], [0, 0, 128]],
                [[127, 5, 1], [128, 0, 128], [-1, -1, -1]],
            ],
            np.float32,
        )
        sizes = np.full((2, 1, 2), 128**3)
        sizes[1, :, :] = 0
        # A single plane at X=127 separates inside and outside.
        limits = np.array([[1.0, 0.0, 0.0, -127.0]])
        np.testing.assert_array_equal(
            g.classify(xyz, limits, sizes), [[2, 1, 6], [2, 5, 0]]
        )
        sizes[1, 0, 0] = 8 * 128**3
        with self.assertRaisesRegex(ValueError, "Malformed"):
            g.classify(xyz, limits, sizes)

    def test_refuse_overwrite_and_partial_products(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "original"
            before.write_bytes(b"original")
            with self.assertRaises(ValueError):
                g.fresh(before, lambda _: None)
            with self.assertRaises(ValueError):
                g.write_geometry("PHerc0343", root)

            def incomplete(folder):
                (folder / "partial").write_bytes(b"bad")
                raise ValueError("refuse")

            with self.assertRaisesRegex(ValueError, "refuse"):
                g.fresh(root / "new", incomplete)
            self.assertEqual(list(root.iterdir()), [before])
            self.assertEqual(before.read_bytes(), b"original")

    def test_all_transfers_against_original_controls(self):
        expected = {
            "PHerc0343": (1, 26890, 12854, 12794, 5757),
            "PHerc0343P": (8, 111650, 84547, 84480, 63406),
        }
        for sample, counts in expected.items():
            training = local_source.load("training")[sample]
            rows = [training["rows"][i] for i in training["fit"]["kept_indices"]]
            old = np.asarray([r["old_xyz"] for r in rows])
            hull = Delaunay(old)
            delta = np.median([r["new_xyz"][2] - r["old_xyz"][2] for r in rows])
            sizes = local_v2.sizes() if sample == "PHerc0343P" else None
            totals = np.zeros(5, int)
            for seg, _, src, variants, (
                flags,
                clip,
                bits,
            ), _, matrices in g.grids_for_sample(sample):
                with self.subTest(segment=seg):
                    valid = (src >= 0).all(-1)
                    q = src[valid].astype(float)
                    test = np.zeros_like(flags)
                    test[valid] = np.where(hull.find_simplex(q) >= 0, 2, 1)
                    if sizes is not None:
                        listed = sizes[tuple((q[:, ::-1] // 128).astype(int).T)]
                        test[valid] += np.where(listed == 0, 4, 0).astype(np.uint8)
                    np.testing.assert_array_equal(flags, test)
                    np.testing.assert_array_equal(
                        clip, binary_opening(test == 2, structure=np.ones((2, 2), bool))
                    )
                    totals += [
                        1,
                        valid.sum(),
                        (test == 2).sum(),
                        clip.sum(),
                        ((bits & 128) != 0).sum(),
                    ]
                    np.testing.assert_array_equal(
                        variants["axial", "full"][valid],
                        (q + [0, 0, delta]).astype("f4"),
                    )
                    independent = (
                        np.c_[q, np.ones(len(q))] @ np.asarray(matrices["affine"]).T
                    )[:, :3]
                    np.testing.assert_array_equal(
                        variants["affine", "full"][valid], independent.astype("f4")
                    )
                    for model in ("axial", "affine", "profile"):
                        full = variants[model, "full"]
                        subset = variants[model, "clipped"]
                        self.assertTrue((full[~valid] == -1).all())
                        self.assertTrue((subset[~clip] == -1).all())
                        self.assertEqual(full[clip].tobytes(), subset[clip].tobytes())
                    self.assertTrue((bits[tuple(g.nearest(bits & 128))] & 128) != 0)
            self.assertEqual(tuple(totals), counts)


if __name__ == "__main__":
    unittest.main()
