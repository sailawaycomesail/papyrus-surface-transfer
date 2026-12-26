# SPDX-License-Identifier: MIT
"""Offline projection, failure-mode and archive checks. No reference download required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import landmark_map as m
import numpy as np
from landmark_mesh import Mesh, closest, complete, valid_vertices


def plane(h=4, w=5):
    r, c = np.indices((h, w), dtype=float)
    return np.stack((10 * c + 8, 10 * r + 6, 21 + r * 0), axis=-1)


def box(i=1, xyxy=(-3, -3, 200, 180)):
    return {"id": i, "row": 1, "raw_xyxy": xyxy}


def simple_map(old, winner=None, new=None, boxes=None):
    return m.compute(
        old,
        {"profile": old if new is None else new},
        old if winner is None else winner,
        [box()] if boxes is None else boxes,
    )


def point_oracle(p, tri):
    """Slow orthogonal projection by least squares, then independently check all line segments."""
    points = []
    a, b, c = tri
    mat = np.column_stack((b - a, c - a))
    w = np.linalg.lstsq(mat, p - a, rcond=None)[0]
    if w.min() >= 0 and w.sum() <= 1:
        points.append(a + mat @ w)
    for u, v in ((a, b), (b, c), (c, a)):
        frac = (p - u) @ (v - u) / ((v - u) @ (v - u))
        points.append(u + min(1, max(0, frac)) * (v - u))
    return min(points, key=lambda q: np.linalg.norm(p - q))


class MeshTests(unittest.TestCase):
    def test_nearest_point_against_independent_solver(self):
        rng = np.random.default_rng(343)
        p = rng.normal(size=(80, 3))
        triangles = rng.normal(size=(80, 3, 3))
        d, w = closest(p, triangles)
        witness = np.array(
            [point_oracle(q, t) for q, t in zip(p, triangles, strict=True)]
        )
        np.testing.assert_allclose(
            np.einsum("ij,ijk->ik", w, triangles), witness, atol=1e-12
        )
        np.testing.assert_allclose(d, np.linalg.norm(witness - p, axis=1), atol=1e-12)
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertGreaterEqual(w.min(), 0)

    def test_broad_phase_keeps_irregular_cells(self):
        grid = plane(4, 5)
        grid[..., 0] = np.array([1, 4, 5, 270, 280])
        grid[..., 2] += np.arange(4)[:, None] * 3
        grid[2, 1] = -1
        queries = np.array(
            [[5, 12, 21], [200, 25, 8], [4, 75, 17], [280, 5, 50], [2, 10, 8]], float
        )
        projected = Mesh(grid).project(queries, batch=2)
        for k, split in enumerate((((0, 1, 3), (0, 2, 3)), ((0, 1, 2), (1, 2, 3)))):
            for i, q in enumerate(queries):
                points = []
                for r, c in np.ndindex(3, 4):
                    corners = grid[r : r + 2, c : c + 2].reshape(4, 3)
                    if corners.min() < 0:
                        continue
                    for face in split:
                        points.append(point_oracle(q, corners[list(face)]))
                want = min(np.linalg.norm(q - v) for v in points)
                self.assertAlmostEqual(projected.distance[i, k], want, places=10)

    def test_ties_and_near_branches_are_distinct_from_edges(self):
        a = plane(2, 2)
        candidates = np.concatenate((a, np.full_like(a[:, :1], -1), a), axis=1)
        p = a.mean((0, 1))[None]
        for dz, want in ((0, True), (1, True), (1.0001, False)):
            candidates[:, 3:, 2] = 21 + dz
            result = Mesh(candidates).project(p)
            np.testing.assert_allclose(result.rc, 0.5)
            np.testing.assert_array_equal(result.ambiguous, want)
        # The two triangles of a single square meet along a diagonal.
        self.assertFalse(Mesh(a).project(p).ambiguous.any())

    def test_invalid_support_and_degeneracy_fail_closed(self):
        for bad in ((-1, 0, -1), (np.inf, 4, 5), (np.nan, 0, 1)):
            a = plane()
            a[2, 2] = bad
            with self.assertRaises(ValueError):
                Mesh(a)
        for grid in (np.full((3, 3, 3), -1), np.ones((2, 2, 3))):
            with self.assertRaises(ValueError):
                Mesh(grid)
        with self.assertRaises(ValueError):
            Mesh(plane()).project([[1, np.nan, 2]])


class MapTests(unittest.TestCase):
    def test_identity_holes_center_and_overlap(self):
        a = plane(5, 6)
        a[2, 2] = -1
        newer = a.copy()
        newer[0, 0] = -1
        result = simple_map(a, new=newer, boxes=[box(), box(2)])
        live = complete(valid_vertices(a))
        kept = complete(valid_vertices(newer))
        np.testing.assert_array_equal(
            result["codes"][~live], m.FLAGS["source_incomplete"]
        )
        np.testing.assert_array_equal(
            result["codes"][live & ~kept], m.FLAGS["clipped_incomplete"]
        )
        np.testing.assert_array_equal(result["codes"][kept], 0)
        self.assertTrue(np.isnan(result["winner_rc"][2, 2]).all())
        self.assertTrue(np.isnan(result["centers"][~live]).all())
        for k in range(2):
            np.testing.assert_allclose(
                result["centers"][live, k], np.argwhere(live) + 0.5
            )
        self.assertEqual(len(result["accepted"]), 2 * kept.sum())
        self.assertFalse(result["ambiguous"].any())

    def test_inset_is_strict_and_measured_in_raw_xy(self):
        a = plane(2, 3)
        result = simple_map(
            a, boxes=[box(1, (19, -3, 42, 24)), box(2, (18.999, -3, 42, 24))]
        )
        self.assertEqual(result["codes"][0, 1, 0], m.FLAGS["outside_inset"])
        np.testing.assert_array_equal(result["accepted"], [[0, 1, 2]])

    def test_threshold_and_orientation(self):
        a = plane()
        at = simple_map(a, a + [0, 0, 1])
        self.assertFalse(at["codes"].any())
        beyond = simple_map(a, a + [0, 0, 1.00001])
        np.testing.assert_array_equal(beyond["codes"], m.FLAGS["distance"])
        mirrored = simple_map(a, a[:, ::-1])
        np.testing.assert_array_equal(mirrored["codes"], m.FLAGS["fold"])
        reflected = simple_map(a, new=a[:, ::-1])
        np.testing.assert_array_equal(reflected["codes"], m.FLAGS["physical"])

    def test_center_off_face_and_stretch(self):
        quad = np.array([[[0, 0], [0, 1], [1, 1], [1, 0]]], float)
        quad = np.repeat(quad[:, :, None, :], 2, axis=2)
        center = quad.mean(axis=1)
        center[0, 1] = [1, 0.5]
        fold, stretch = m.projected_quality(quad, center)
        self.assertTrue(fold[0])
        self.assertFalse(stretch[0])
        quad *= 2.0001
        fold, stretch = m.projected_quality(quad, quad.mean(1))
        self.assertFalse(fold[0])
        self.assertTrue(stretch[0])

    def test_inverse_rejects_second_catalog_copy(self):
        a = plane(2, 2)
        stacked = np.concatenate((a, np.full_like(a[:, :1], -1), a), axis=1)
        result = simple_map(stacked, a)
        self.assertEqual(result["codes"][0, 0, 0], m.FLAGS["inverse_branch"])
        self.assertEqual(
            result["codes"][0, 3, 0], m.FLAGS["inverse_branch"] | m.FLAGS["roundtrip"]
        )
        self.assertEqual(len(result["accepted"]), 0)


class ReplayTests(unittest.TestCase):
    def test_validate_all_external_pins_before_parsing(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins = {}
            for name in m.PINS:
                file = folder / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"x")
                pins[name] = m.local_source.digest(b"x")
            (folder / (m.WINNER + "z.tif")).write_bytes(b"y")
            with patch.object(m, "PINS", pins), patch.object(m, "planes") as read:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    m.read_winner(folder)
                read.assert_not_called()

    def test_no_overwrite_or_changed_support(self):
        docs = {"cells.json": {"example": 1}}
        tables = {"codes": np.array([0, 4], np.uint16), "rc": np.array([1, np.nan])}
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            m.save(out, tables, docs)
            m.verify(out, tables, docs)
            with self.assertRaises(ValueError):
                m.save(out, tables, docs)
            for key, wrong in (
                ("rc", np.array([1.0, 0])),
                ("codes", np.array([0, 0], np.uint16)),
            ):
                with self.assertRaises(ValueError):
                    m.verify(out, {**tables, key: wrong}, docs)

    def test_decoded_published_map(self):
        data = json.loads((m.RESULTS / "cells.json").read_text(encoding="utf-8"))
        with np.load(m.RESULTS / "map.npz", allow_pickle=False) as z:
            codes = z["codes"]
            self.assertEqual(codes.shape, (132, 338, 18))
            selected = np.argwhere(codes == 0) + [0, 0, 1]
            np.testing.assert_array_equal(selected, data["accepted"])
            np.testing.assert_array_equal(selected, z["accepted"])
            self.assertEqual(np.unique(selected[:, :2], axis=0).shape[0], 1332)
            np.testing.assert_array_equal(codes[50:56, 146:152, 4], 0)


if __name__ == "__main__":
    unittest.main()
