# SPDX-License-Identifier: MIT
"""Synthetic checks and an independent integer proof for the 12 flagged controls."""

import json
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fieldmap_index
import numpy as np
import paired_gap as gap
from field_return import require


def _normals(v):
    """Integer directions from vertices, edges and faces of a convex hull."""

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    def delta(a, b):
        return [x - y for x, y in zip(a, b, strict=True)]

    yield from v
    for a, b in combinations(v, 2):
        e = delta(b, a)
        yield [dot(e, e) * a[j] - dot(e, a) * e[j] for j in range(3)]
    for a, b, c in combinations(v, 3):
        x, y = delta(b, a), delta(c, a)
        yield [
            x[(j + 1) % 3] * y[(j + 2) % 3] - x[(j + 2) % 3] * y[(j + 1) % 3]
            for j in range(3)
        ]


def _separated(v, scale):
    """All four corners must lie strictly beyond 20.93 µm in one direction."""
    for n in _normals(v):
        projections = [sum(i * j for i, j in zip(n, x, strict=True)) for x in v]
        nearest = max(min(projections), -max(projections))
        if nearest > 0 and (864 * nearest) ** 2 > (2093 * scale) ** 2 * sum(
            j * j for j in n
        ):
            return True
    return False


def _integer_guard(source, other, loc):
    # Exactly encode the checked float32 vertices. Explicitly check int64 bounds before scaling.
    scale = 1 << 26
    require(np.isfinite(other).all() and np.isfinite(source).all(), "Only finite grids")
    require(
        max(np.abs(other).max(), np.abs(source).max()) < 8192, "Risk of int64 overflow"
    )
    valid = (other >= 0).all(-1)
    i, j = np.where(valid[1:, 1:] & valid[:-1, 1:] & valid[1:, :-1] & valid[:-1, :-1])
    corners = np.stack(
        [other[i, j], other[i + 1, j], other[i, j + 1], other[i + 1, j + 1]], axis=1
    ).astype(float)
    control = source[tuple(np.asarray(loc).T)].astype(float)
    cells = (corners * scale).astype(np.int64)
    positions = (control * scale).astype(np.int64)
    require(
        np.array_equal(cells / scale, corners)
        and np.array_equal(positions / scale, control),
        "Inexact conversion to integer units",
    )
    lo = cells.min(1)
    hi = cells.max(1)
    near = 0
    for p in positions:
        # An exactly computed separating direction along one coordinate suffices.
        candidate = (864 * np.maximum(lo - p, p - hi) <= 2093 * scale).all(1)
        for v in (cells[candidate] - p).tolist():
            require(_separated(v, scale), "No integer separator for a reported gap")
            near += 1
    return len(loc) * len(cells), near


def _plane():
    r, c = np.indices((11, 13), dtype=float)
    return np.stack((c, r, 0.5 * c - 0.25 * r), axis=-1) + 30


class DistanceTests(unittest.TestCase):
    def test_tilt_slide_and_separation(self):
        a = _plane()
        select = np.zeros(a.shape[:2], bool)
        select[3:8, 4:9] = True
        n = np.array([-0.5, 0.25, 1.0])
        for vector in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.25, 0.25, -0.25]):
            b = a + vector
            expect = abs(np.dot(vector, n)) / np.linalg.norm(n)
            with self.subTest(vector=vector):
                got = gap.project(a, b, select)
                self.assertTrue((got[:, 0] <= expect).all())
                self.assertTrue((got[:, 1] >= expect).all())
                np.testing.assert_allclose(got[:, 2:], expect, rtol=0, atol=1e-10)
                pair = gap._pair(a, b, select)
                np.testing.assert_allclose(
                    pair[:, 0], np.linalg.norm(vector) * gap.D, atol=1e-10, rtol=0
                )
                np.testing.assert_array_equal(
                    pair[:, :3], gap._pair(b, a, select)[:, :3]
                )

    def test_saddle_covers_both_splits_and_bilinear(self):
        q = np.array(
            [[[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]], [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]]
        )
        p = q.copy()
        p[0, 0] = q.mean(axis=(0, 1))
        val = gap.project(p, q, np.array([[True, False], [False, False]]))[0]
        self.assertEqual(val[0], 0)
        self.assertGreaterEqual(val[1], 1 / np.sqrt(12))
        np.testing.assert_allclose(val[2:4], 1 / np.sqrt(12), atol=1e-12, rtol=0)
        self.assertLess(val[4], 1e-5)

    def test_whole_mesh_and_holes(self):
        # A second disconnected square is much nearer than the same-index patch.
        a = np.full((2, 8, 3), -1.0)
        a[:, :2] = _plane()[:2, :2]
        a[:, -2:] = a[:, :2] + 3
        b = a.copy()
        b[:, :2] += 50
        b[:, -2:] = a[:, :2]
        select = np.zeros((2, 8), bool)
        select[0, 0] = True
        self.assertLess(gap.project(a, b, select)[0, 1], 1e-6)
        b[-1, -1] = -1
        self.assertGreater(gap.project(a, b, select)[0, 0], 80)
        b[1, 1] = -1
        with self.assertRaisesRegex(ValueError, "off the complete surface"):
            gap.project(a, b, select)

    def test_projection_rejects_degenerate_or_invalid_input(self):
        a = _plane()
        mask = np.zeros(a.shape[:2], bool)
        with self.assertRaises(ValueError):
            gap.project(a, a, mask)
        mask[0, 0] = True
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            gap.project(a, np.ones_like(a), mask)
        a[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            gap.project(a, a, mask)

    def test_integer_certificate_is_strict(self):
        for length in (2092, 2093, 2094):
            vertices = [[length, x, y] for x in (-100, 100) for y in (-100, 100)]
            self.assertEqual(_separated(vertices, 864), length > 2093)
        self.assertFalse(
            _separated([[50, 0, 0], [-50, 0, 0], [0, 50, 0], [0, -50, 0]], 1)
        )


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = patch(
            "socket.socket.connect", side_effect=AssertionError("Offline test")
        )
        cls.guard.start()
        cls.addClassCleanup(cls.guard.stop)
        cls.reference = json.loads(gap.REFERENCE.read_bytes())

    def test_exact_global_separation(self):
        # This check uses no spatial index or floating point geometry solver.
        locations = self.reference["extreme_controls"]
        self.assertEqual(len(set(map(tuple, locations))), 12)
        sizes = []
        for name in sorted({s for s, _, _ in locations}):
            cells = [(r, c) for s, r, c in locations if s == name]
            g = fieldmap_index.grids(name)
            for u, v in (("axial", "profile"), ("profile", "axial")):
                sizes.append(_integer_guard(g[u], g[v], cells))
        self.assertEqual(np.sum(sizes, axis=0).tolist(), [188612, 66])

    def test_all_affected_fields_including_neighbors(self):
        controls = self.reference["extreme_controls"]
        flags = fieldmap_index.load()
        owners = sorted(
            {
                (s, i, j)
                for s, r, c in controls
                for i in range(r - 2, r + 3)
                for j in range(c - 2, c + 3)
                if flags["flags_" + s][i, j] == 0
            }
        )
        self.assertEqual(len(owners), 82)
        self.assertEqual(list(map(list, owners)), self.reference["extremes"])
        for s, r, c in owners:
            result = gap.review(s, [r, c])
            expected = [
                [y, x]
                for t, y, x in controls
                if s == t and max(abs(r - y), abs(c - x)) <= 2
            ]
            self.assertEqual(result["extreme_rc"], expected)
            self.assertEqual(result["above_both"], len(expected))
            self.assertEqual(result["caution"], 0)
            self.assertEqual(
                result["points"][12],
                [result[k] for k in ("paired_um", "lower_um", "upper_um")],
            )
            self.assertEqual(
                result["above_one"], sum(p[1] > 11.31 for p in result["points"])
            )

    def test_second_cluster_and_readonly_output(self):
        a = gap.review("20250904233748", [21, 70])
        self.assertEqual((a["above_one"], a["above_both"]), (25, 2))
        self.assertAlmostEqual(a["lower_um"], 21.393608403588246, places=7)
        self.assertEqual(a["extreme_rc"], [[21, 70], [21, 71]])
        a["points"][12][1] = -1.0
        b = gap.review("20250904233748", [21, 70])
        self.assertEqual(b["points"][12][1], a["lower_um"])

    def test_mandatory_planner_gate(self):
        for s, rc in [
            ("unknown", [127, 78]),
            ("20250511003658", [0, 0]),
            ("20250511003658", [-1, 78]),
            ("20250511003658", [127, 999]),
            ("20250511003658", [True, 78]),
        ]:
            with self.subTest(segment=s, rc=rc), self.assertRaises(ValueError):
                gap.review(s, rc)

    def test_refuse_overwrite_and_modified_report(self):
        with TemporaryDirectory() as d:
            dest = Path(d) / "one.json"
            args = [
                "paired_gap.py",
                "20250511003658",
                "128",
                "78",
                "--output",
                str(dest),
            ]
            with patch("sys.argv", args):
                gap.main()
                saved = dest.read_bytes()
                self.assertEqual(json.loads(saved)["above_both"], 7)
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    gap.main()
                self.assertEqual(dest.read_bytes(), saved)
        with self.assertRaises(ValueError):
            gap._check({"centers": 82}, {"centers": 81})
        with self.assertRaises(ValueError):
            gap._check({"value": float("nan")}, {"value": 0.0})


if __name__ == "__main__":
    unittest.main()
