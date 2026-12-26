# SPDX-License-Identifier: MIT
"""Synthetic numerical checks and offline checks of the bundled comparison."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import atlas_render as atlas
import fine_compare as replay
import fine_review as review
import fine_scores as scores
import fine_select as selection


class Geometry(unittest.TestCase):
    def test_depth_and_lower_on_diagonal(self):
        # A folded square. The lower face is horizontal while the upper face has slope.
        p = np.array(
            [[[30, 40, 50], [50, 40, 90]], [[30, 60, 50], [50, 60, 50]]], dtype=float
        )
        basis = atlas.triangles(p, np.ones((1, 1), bool))
        for size in [20, 80]:
            xyz = replay.points(basis, 0, size, replay.RATIO)[..., ::-1]
            r, c = (np.indices((size, size)) + 0.5) * 20 / size
            flat = np.stack((30 + c, 40 + r, 50 + np.maximum(2 * (c - r), 0)), -1)
            normal = np.where((r >= c)[..., None], [0, 0, 1], [-2 / 3, 2 / 3, 1 / 3])
            for i, d in enumerate([-6, -3, 0, 3, 6]):
                np.testing.assert_allclose(
                    xyz[i], flat + normal * d * 8.64 / 2.215, rtol=0, atol=1.0e-12
                )

    def test_half_byte_and_bounds(self):
        a = np.array([102.50000000001, 103.49999999999, 255 + 6e-14])
        np.testing.assert_array_equal(replay.displayed("detail", a), [102, 104, 255])
        np.testing.assert_array_equal(replay.displayed("raw", a), [103, 103, 255])
        for value in (np.nan, -1, 256):
            with self.assertRaises(ValueError):
                replay.displayed("detail", np.array([value]))
        q = np.array([[4.75, 15.0, 21.1], [6.0, 17.1, 23.2]])
        self.assertEqual(replay.bounds(q, 4), [[0, 11, 17], [12, 23, 29]])
        z, y, x = np.indices((5, 6, 7))
        v = replay.sample(z + 2 * y + 3 * x, q, [4, 15, 21], float)
        np.testing.assert_allclose(v, [1.05, 12.8])
        with self.assertRaises(ValueError):
            replay.sample(z + 2 * y + 3 * x, q, [5, 15, 21], float)

    def test_public_patch_rule_and_row_major_tie(self):
        rows = [
            {
                "id": "A",
                "accepted": True,
                "origin_zyx": [0, 0, 0],
                "centre_zyx": [64, 64, 64],
            }
        ]
        centers = np.array([[65, 64, 64], [63, 64, 64], [64, 64, 64]])
        corners = np.broadcast_to(centers[:, None], (3, 4, 3)).copy()
        corners[2, 1, 0] = 128
        self.assertEqual(
            list(selection.choose_pilot(rows, corners, centers)), [("A", 0, 2, 1.0)]
        )

    def test_direct_weighted_filter(self):
        grid = (
            np.array(
                [[[10, 10, 20], [30, 10, 20]], [[10, 30, 20], [30, 30, 20]]], float
            )
            + 50
        )
        basis = atlas.triangles(grid, np.ones((1, 1), bool))
        rng = np.random.default_rng(32)

        class Fixture:
            def read(self, lo, hi):
                self.lo = lo
                self.block = rng.integers(
                    1, 255, size=tuple(np.subtract(hi, lo)), dtype="u1"
                )
                return self.block

        reader = Fixture()
        out = replay.fine(reader, basis, {"zero_stencils": [0] * 5}, 0)
        sigma = (8.64 / 2.215) / np.sqrt(12)
        h = np.exp(-0.5 * (np.arange(-4, 5) / sigma) ** 2)
        h /= sum(h)
        for layer, depth in enumerate([-6, -3, 0, 3, 6]):
            pos = np.array([70 + depth * replay.RATIO, 62.5, 77.5]) - reader.lo
            p = pos.astype(int)
            z, y, x = p - 4
            frac = (pos - p)[:, None]
            w = (1 - frac) * np.r_[h, 0] + frac * np.r_[0, h]
            cube = reader.block[z : z + 10, y : y + 10, x : x + 10]
            expected = np.einsum("i,j,k,ijk->", *w, cube)
            self.assertAlmostEqual(out["blurred"][layer, 2, 17], expected, places=10)
            self.assertFalse(out["zero_stencil"].any())


class Scores(unittest.TestCase):
    def test_matched_and_displaced(self):
        rng = np.random.default_rng(286)
        a, b = rng.normal(size=(2, 5, 20, 20))
        b[2, 8:20, 4:16] = a[2, 4:16, 4:16]
        b[4] = a[2]
        b[0] = 1.0
        row = scores.metric(a, b)
        self.assertIsNone(row["depth_-6"])
        self.assertIsNone(scores.corr(np.full((20, 20), 0.1), a[0]))
        self.assertIsNone(row["mean_five"])
        self.assertAlmostEqual(row["wrong_+6"], 1)
        self.assertAlmostEqual(row["center12_r+4_c+0"], 1)
        self.assertLess(abs(row["center12_r+0_c+4"]), 0.5)
        with self.assertRaises(ValueError):
            scores.metric(a, b[:3])
        with self.assertRaises(ValueError):
            scores.corr(a[0] * np.nan, b[0])

    def test_pair_before_aggregation(self):
        rows = []
        for a, p in ((0, 0.5), (0.4, 0.4), (0.9, 0.6), (0.5, None)):
            arms = {k: {"example": a} for k in scores.PLACEMENTS}
            arms["profile"] = {"example": p}
            rows.append({"arms": arms})
        out = scores.compare(rows)["example"]["profile_minus_affine"]
        self.assertEqual(
            [out[k] for k in ("n", "wins", "ties", "losses", "median")], [3, 1, 1, 1, 0]
        )
        self.assertIsNone(out["differences"][-1])
        x = scores.spatial_bands([-0.1, -0.01, 0, 0.01, 0.1, None] * 16)
        self.assertEqual(
            [x[k] for k in ("under", "within", "over", "missing")], [16, 48, 16, 16]
        )
        self.assertEqual(x["by_band"], [0] * 8)
        self.assertEqual(x["omit_one_range"], [0, 0])
        with self.assertRaises(ValueError):
            scores.spatial_bands([0] * 9)


class Released(unittest.TestCase):
    def setUp(self):
        guard = patch(
            "requests.Session.request", side_effect=AssertionError("Unexpected network")
        )
        guard.start()
        self.addCleanup(guard.stop)

    def test_cells(self):
        counts = selection.verify()
        self.assertEqual(
            (
                counts["spatial_chunks"],
                counts["pilot_chunks"],
                counts["spatial_overlap"],
            ),
            (523, 40, 0),
        )
        self.assertEqual(counts["census"]["eligible"], 8976)
        spec = replay.load()
        self.assertEqual(len(spec["sources"]), 564)
        ledger = scores.tables(spec)["spatial"]["blurred"]
        self.assertEqual(
            (ledger["over"], ledger["within"], ledger["under"]), (32, 45, 19)
        )

    def test_original_metadata_projection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = selection.metadata()
            # Only synthetic wrappers. Extra source fields must not pass into the reduced record.
            holdout = {
                "patches": [
                    {
                        "id": r["id"],
                        "centre_zyx": r["centre_zyx"],
                        "origin_zyx": r["origin_zyx"],
                        "answer": {"answer": "lines-up" if r["accepted"] else "other"},
                        "unused": 42,
                    }
                    for r in data["review"]
                ]
            }
            transform = {"deformation": {"control_points": data["control_points"]}}
            for name, content in [
                ("r2-holdout.json", holdout),
                ("r2-transform.json", transform),
            ]:
                body = json.dumps(content).encode()
                (root / name).write_bytes(body)
                data["sources"][name][1:] = [
                    len(body),
                    hashlib.sha256(body).hexdigest(),
                ]
            record = json.dumps(data).encode()
            (root / "selection.json").write_bytes(record)
            with (
                patch.object(selection, "ROOT", root),
                patch.object(selection, "PIN", hashlib.sha256(record).hexdigest()),
            ):
                self.assertEqual(selection.metadata(root), data)
                (root / "r2-holdout.json").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    selection.metadata(root)

    def test_page_and_corruption(self):
        self.assertEqual(review.build(), review.REVIEW.read_bytes())
        with TemporaryDirectory() as root:
            path = Path(root) / "copy.html"
            path.write_bytes(
                review.REVIEW.read_bytes().replace(b'"pixels":"', b'"pixels":"AAAA', 1)
            )
            with patch.object(review, "REVIEW", path), self.assertRaises(ValueError):
                review.build()

    def test_missing_or_invalid_case(self):
        with TemporaryDirectory() as folder:
            location = Path(folder) / "empty"
            with self.assertRaises(ValueError):
                replay.replay(location, "missing", fetch=True)
            with self.assertRaises(FileNotFoundError):
                replay.replay(location, "p0336")
            self.assertFalse(location.exists())
            old = replay.load()
            old["segment"] = "x"
            temp = Path(folder) / "bad.json"
            temp.write_text(json.dumps(old))
            with patch.object(replay, "SPEC", temp), self.assertRaises(ValueError):
                replay.load()

    def test_expected_scores_cannot_be_substituted(self):
        key = "raw"
        allzero = np.zeros((5, 20, 20), dtype=np.float64)
        rec = {
            "id": "demo",
            "display_u8": {key: hashlib.sha256(bytes(2000)).hexdigest()},
            "zeros": {key: [400] * 5},
        }
        replay.check_display(rec, {key: allzero})
        with self.assertRaises(ValueError):
            replay.check_display(rec, {key: allzero + 1})
        with self.assertRaises(ValueError):
            replay.compare_scores(
                replay.load()["samples"]["pilot"][0],
                {"source": allzero},
                {"blurred": allzero, "raw": allzero},
            )


if __name__ == "__main__":
    unittest.main()
