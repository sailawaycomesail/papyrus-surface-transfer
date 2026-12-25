"""Offline checks for supported rays, exclusions and published PHerc0814 arrays."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cross_predict import VIEWS
from cross_surface import DEPTH, positions
from ink import separate
from ink_split import read
from pooled_grid import cells, crop, lattice, patch, points, read_surface, tangent
from replica_bundle import ZIP, unpack
from replica_measure import stats
from replica_plan import ROOT
from replica_score import load, panel


def plane():
    y, x = np.mgrid[:40, :60]
    return np.stack([5 * x + 80, 5 * y + 100, 0.15 * x + y * 0.01 + 70], axis=-1)


class TestPooledCoordinates(unittest.TestCase):
    def test_matches_complete_w016_geometry(self):
        q, off = patch(plane(), (6, 13), (128, 128))
        center, normal, ok = lattice(q, off)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(
            points(center, normal, ok), positions(q, off).reshape(21, -1, 3)
        )

    def test_rectangle_has_no_internal_normal_seam(self):
        class Depth:
            def box(self, first, shape):
                return np.broadcast_to(
                    (np.arange(shape[0]) + first[0])[:, None, None], shape
                )

        grid = plane()
        a, ok = crop(grid, Depth(), (3, 2), (140, 175))
        self.assertTrue(ok.all())
        centers, normals, _ = lattice(*patch(grid, (3, 2), (140, 175)), (140, 175))
        expected = centers[..., 2] + normals[..., 2] * DEPTH[:, None, None]
        np.testing.assert_array_equal(a, np.rint(expected.astype("f4")).astype("u1"))

    def test_support_excludes_holes_long_edges_and_degeneracy(self):
        g = plane()
        g[1, 1] = -1
        g[5, 5, 2] += 10
        self.assertFalse(cells(g)[:2, :2].any())
        self.assertFalse(cells(g)[4:6, 4:6].any())
        center, n, ok = lattice(g, (0, 0), (32, 32))
        self.assertFalse(ok[:10, :10].any())
        self.assertFalse(ok[20:30, 20:30].any())
        self.assertTrue(ok[12:18, 12:18].all())
        self.assertTrue((center[~ok] == 0).all() and (n[~ok] == 0).all())
        g[:] = [8, 8, 8]
        with self.assertRaisesRegex(ValueError, "entirely"):
            crop(g, None, (2, 2), (45, 45))

    def test_one_sided_at_gap_does_not_wrap(self):
        a = np.arange(7.0)[:, None, None] ** 2
        mask = np.array([1, 1, 0, 1, 1, 0, 1], bool)[:, None]
        d, ok = tangent(a, mask, 0)
        np.testing.assert_array_equal(d[[0, 1, 3, 4], 0, 0], [1, 1, 7, 7])
        self.assertFalse(ok[-1, 0])

    def test_end_of_canvas_and_bounds(self):
        g = plane()
        _, _, ok = lattice(*patch(g, (190, 290), (10, 10)), (10, 10))
        self.assertEqual(ok.sum(), 25)
        for p, s in [
            ((-1, 0), (5, 5)),
            ((0, 0), (1, 20)),
            ((9, 290), (20, 11)),
            ((0, 0), (3.5, 5)),
        ]:
            with self.assertRaises(ValueError):
                patch(g, p, s)


class TestReplicaReceipts(unittest.TestCase):
    def test_pre_measurement_inputs(self):
        repo = ROOT.parents[1]
        for k, h in read(ROOT / "freeze.json").items():
            self.assertEqual(hashlib.sha256((repo / k).read_bytes()).hexdigest(), h, k)

    def test_survey_exclusions(self):
        v = read(ROOT / "plan.json")["validation"]
        s = read(ROOT / "survey.json")["sites"]
        with np.load(ROOT / "history.npz", allow_pickle=False) as f:
            a, b, blocked = [f[k] for k in ("confirmed", "possible_sparse", "blocked")]
        np.testing.assert_array_equal(a | b, blocked)
        self.assertFalse((a & b).any())
        self.assertEqual((a.sum(), b.sum()), (4543, 232676))
        used = {tuple(x) for row in v for x in row["footprint_zyx"]}
        self.assertEqual((len(used), sum(a[z] for z in used)), (363, 85))
        self.assertTrue(all(any(a[tuple(z)] for z in r["footprint_zyx"]) for r in v))
        actual = set()
        for j, (row, boxes) in enumerate(
            zip(s, read(ROOT / "survey-ct.json")["positions"], strict=True)
        ):
            pos = set(map(tuple, row["footprint_zyx"]))
            self.assertFalse(pos & used)
            self.assertFalse(any(blocked[x] for x in pos))
            self.assertTrue(all(separate(row, q) for q in v + s[:j]))
            self.assertLessEqual(set(map(tuple, boxes)), pos)
            actual.update(map(tuple, boxes))
            used.update(pos)
        self.assertEqual((len(s), len(used) - 363, len(actual)), (24, 191, 150))

    def test_all_ct_stacks_and_independent_correlations(self):
        for name, size, n in [("survey", 48, 24), ("validation", 128, 17)]:
            rpt = read(
                ROOT / ("survey-ct.json" if name == "survey" else "validation.json")
            )
            a = load(ROOT / (name + ".npz"), rpt["arrays"])
            self.assertEqual(stats(a)["summary"], rpt["summary"])
            ok = a["support"]
            self.assertEqual(ok.shape, (n, size, size))
            self.assertEqual(int((~ok).sum()), 0 if n == 24 else 22618)
            self.assertEqual(int(ok.all((1, 2)).sum()), 24 if n == 24 else 12)
            for m in VIEWS:
                self.assertEqual(a[m].shape, (n, 21, size, size))
                self.assertEqual(a[m].dtype, np.uint8)
                for j, row in enumerate(rpt["sites"]):
                    self.assertFalse(a[m][j][:, ~ok[j]].any())
                    x = a[m][j][:, ok[j]].ravel()
                    for ref in ("previous", "pooled"):
                        y = a[ref][j][:, ok[j]].ravel()
                        self.assertAlmostEqual(
                            np.corrcoef(x, y)[0, 1], row["ncc"][ref][m], delta=6e-9
                        )

    def test_grid_recreates_support_at_every_origin(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "sample.tifxyz"
            unpack(ZIP, folder)
            grid, _, _ = read_surface("46527", folder)
            with self.assertRaises(ValueError):
                read_surface("w016", folder)
            for group, size in [("validation", 128), ("survey", 48)]:
                with np.load(ROOT / (group + ".npz"), allow_pickle=False) as f:
                    for origin, mask in zip(f["origin_rc"], f["support"], strict=True):
                        _, _, ok = lattice(
                            *patch(grid, origin, (size, size)), (size, size)
                        )
                        np.testing.assert_array_equal(ok, mask)

    def test_no_truth_in_scores_and_complete_finite_output(self):
        a = load(ROOT / "scores.npz", read(ROOT / "scores.json"))
        self.assertEqual(set(a), {*VIEWS, "origin_rc"})
        self.assertEqual(a["origin_rc"].tolist(), read(ROOT / "origins.json"))
        for m in VIEWS:
            self.assertEqual(a[m].shape, (17, 128, 128))
            self.assertEqual(a[m].dtype, np.float32)
            self.assertTrue(np.isfinite(a[m]).all())

    def test_synthetic_ties_and_single_class_tiles(self):
        rng = np.random.default_rng(12)
        y = rng.integers(0, 2, (4, 128, 128), dtype=np.int8)
        y[0] = -1
        y[1] = 0
        scores = {m: np.zeros_like(y, dtype=np.float32) for m in VIEWS}
        out = panel(y, scores)
        t = out["original"]["smooth"]
        self.assertEqual(t["two_class_tiles"], 2)
        self.assertAlmostEqual(t["ap"], t["prevalence"])
        self.assertEqual(t["auroc"], 0.5)
        self.assertEqual(out["original"], out["shifted"])


if __name__ == "__main__":
    unittest.main()
