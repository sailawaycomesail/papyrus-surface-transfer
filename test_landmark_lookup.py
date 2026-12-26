"""Offline address, geometry, failure and input checks for the PHerc0343 tool."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

import landmark_fetch as fetch
from landmark_query import Inverse, Lookup, ROOT, coordinates, invert
from landmark_sections import choose


def mesh(h, w):
    return np.moveaxis(np.indices((h, w), dtype=float), 0, -1)


class SyntheticCharts(unittest.TestCase):
    def test_reflected_chart_and_both_halves(self):
        truth = mesh(7, 9)
        transform = np.array([[0.83, -0.13], [0.22, -1.08]])
        projected = truth @ transform + [51, 23]
        screen = Inverse(projected)
        rng = np.random.default_rng(987321)
        probes = rng.uniform([0, 0], [6, 8], size=(100, 2))
        for rc in probes:
            measured, cells = screen.hits(rc @ transform + [51, 23])
            np.testing.assert_allclose(measured, rc, atol=1e-11, rtol=0)
            self.assertIn(tuple(np.floor(rc).astype(int)), cells)

    def test_same_edge_and_shared_corner(self):
        screen = Inverse(mesh(4, 4))
        for pt in ([1.0, 1.0], [1.0, 0.75], [1.2, 1.2], [0.0, 0.0]):
            value, cells = screen.hits(np.array(pt))
            self.assertTrue(cells)
            np.testing.assert_allclose(value, pt, atol=1e-11, rtol=0)

    def test_coincident_branches_refused(self):
        q = mesh(2, 5)
        q[:, 2] = np.nan
        q[:, 3:] = q[:, :2]
        pair = [Inverse(q)] * 2
        self.assertEqual(invert(pair, {(0, 0)}, np.array([0.4, 0.3]))[0], "ambiguous")

    def test_reversals_and_jumps(self):
        q = mesh(2, 2)
        for t in [np.zeros_like(q), q * 4, np.full_like(q, np.nan)]:
            self.assertEqual(Inverse(t).hits(np.array([0.2, 0.2])), (None, set()))
        status = invert(
            [Inverse(q), Inverse(q + [0.2, 0])], {(0, 0)}, np.array([0.6, 0.4])
        )[0]
        self.assertEqual(status, "diagonals_disagree")
        self.assertEqual(
            invert([Inverse(q)] * 2, set(), np.array([0.2, 0.3]))[0],
            "no_shared_accepted_cell",
        )

    def test_height_flip_and_missing(self):
        q = np.full((2, 2, 3), 2.0)
        q[1, 1, 2] = 6
        self.assertEqual(coordinates(q, [0.5, 0.5])[2], 4)
        self.assertEqual(coordinates(q, [0.5, 0.5], far_diagonal=True)[2], 2)
        self.assertIsNone(coordinates(q, [-0.01, 0.1]))
        q[1, 0, :] = -1
        self.assertIsNone(coordinates(q, [0.5, 0.1]))


class PinnedFiles(unittest.TestCase):
    def test_nothing_written_on_corrupt_data(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(fetch, "obtain", return_value=b"broken"),
        ):
            out = Path(tmp) / "new"
            with self.assertRaises(ValueError):
                fetch.fetch(out)
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_no_existing_path(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(fetch, "obtain", side_effect=AssertionError),
            self.assertRaises(FileExistsError),
        ):
            fetch.fetch(Path(tmp))


class RealLocations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = Lookup()

    def test_example_and_raw_xy_order(self):
        ans = self.lookup.locate(5, 3912.85, 971.75, strict=True)
        self.assertEqual(ans["cell"], [56, 143])
        np.testing.assert_allclose(
            ans["catalog_rc"], [56.4922535932, 143.9708451169], rtol=0, atol=1e-8
        )
        self.assertEqual(set(ans["december_xyz"]), {"axial", "affine", "profile"})
        self.assertEqual(
            self.lookup.locate(5, 971.75, 3912.85)["status"], "outside_box"
        )

    def test_strict_hides_coordinates(self):
        ans = self.lookup.locate(1, 5416.7444444444, 787.0, strict=True)
        self.assertEqual(set(ans), {"status", "dense"})
        self.assertEqual(ans["status"], "failed_dense_check")
        self.assertFalse(ans["dense"]["passes"])

    def test_no_support_and_bad_coordinates(self):
        for b in self.lookup.doc["boxes"][-3:]:
            x, y = np.array(b["raw_xyxy"]).reshape(2, 2).mean(0)
            self.assertEqual(
                self.lookup.locate(b["id"], x, y), {"status": "no_supported_cells"}
            )
        for args in [(0, 1, 2), (False, 2, 3), (3, np.inf, 0), (3, 0, np.nan)]:
            with self.assertRaises(ValueError):
                self.lookup.locate(*args)

    def test_complete_probe_table(self):
        rows = json.loads((ROOT / "probes.json").read_bytes())["addresses"]
        passes = []
        for row in rows:
            args = (row["box"], *row["raw_xy"])
            match = self.lookup.locate(*args)
            self.assertEqual(match["status"], row["status"])
            if match["status"] == "ok":
                self.assertEqual(row["cell"], match["cell"])
                np.testing.assert_allclose(
                    row["rc"], match["catalog_rc"], atol=1e-8, rtol=0
                )
                passes.append(match["dense"]["passes"])
        self.assertEqual((len(rows), len(passes), sum(passes)), (1458, 385, 318))

    def test_all_boxes_and_sections(self):
        choices = choose(self.lookup)
        sections = json.loads((ROOT / "sections.json").read_bytes())
        self.assertEqual(
            choices, [(s["rc"][0], s["rc"][1], s["title"]) for s in sections]
        )
        self.assertEqual(len(choices), 15)
        for r, c, title in choices:
            box = int(title.split()[1])
            self.assertIn((r, c), self.lookup.cells[box])
            xy = (self.lookup.uv[r, c] + self.lookup.uv[r + 1, c + 1]).mean(axis=0)[
                ::-1
            ] * 10
            self.assertEqual(self.lookup.locate(box, *xy)["cell"], [r, c])


if __name__ == "__main__":
    unittest.main()
