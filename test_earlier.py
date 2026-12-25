"""Offline GP checks using synthetic geometry, artificial labels and public receipts."""

import hashlib
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

import earlier_grid as grid
import earlier_score as score
import ink_patch
from earlier_grid import CASES, ROOT, VIEWS
from earlier_plan import separated
from earlier_predict import digest, prepare
from ink_metrics import binary_metrics
from ink_split import read


def surface():
    r, c = np.indices((42, 42), dtype=np.float32)
    return np.stack((200 + 2 * c, 100 + 3 * r, 300 + (r * r + c * c) / 16), -1)


class Geometry(unittest.TestCase):
    def test_normals_across_both_seams(self):
        # Direct reference over one continuous 128-square, with a one-pixel halo.
        r, c = (np.indices((130, 130)) + 63.5) * (7910 / (5 * 9596))

        def squared(u):
            k = np.floor(u)
            return k * k + (u - k) * (2 * k + 1)

        ref = np.stack(
            (200 + 2 * c, 100 + 3 * r, 300 + (squared(r) + squared(c)) / 16), -1
        )
        n = np.cross(ref[2:, 1:-1] - ref[:-2, 1:-1], ref[1:-1, 2:] - ref[1:-1, :-2])
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        frames = [
            grid.local(surface(), (r + 1, c + 1), "w016", "previous")
            for r, c in np.ndindex(2, 2)
        ]
        for k, expected in enumerate((ref[1:-1, 1:-1], n)):
            tiles = np.stack([frame[k].transpose(2, 0, 1) for frame in frames])
            joined = ink_patch.assemble(tiles, (2, 2)).transpose(1, 2, 0)
            np.testing.assert_allclose(joined, expected, rtol=0, atol=2e-11)

    def test_unsupported_and_out_of_bounds(self):
        for bad in ((-1, -1, -1), (900, 900, 900)):
            g = surface()
            g[15, 15] = bad
            self.assertIsNone(grid.local(g, (1, 1), "46527", "previous"))
            self.assertIsNotNone(grid.local(g, (2, 2), "46527", "previous"))
            self.assertEqual(grid.footprint("46527", g, (1, 1)), ("unsupported", []))
            with self.assertRaisesRegex(ValueError, "support"):
                grid.render("46527", g, (1, 1), "previous")
        g = surface()
        g[..., 2] = 1
        self.assertEqual(grid.footprint("46527", g, (1, 1)), ("outside", []))
        self.assertIsNone(grid.local(np.ones_like(g), (1, 1), "w016", "previous"))
        with self.assertRaisesRegex(ValueError, "extent"):
            grid.render("w016", surface(), (1, 1), "previous", allowed=set())

    def test_signed_physical_depth(self):
        g = surface()
        g[..., 2] = 300
        frame = grid.local(g, (1, 1), "46527", "previous")
        center = frame[0].reshape(-1, 3)
        for name, sign in [("smooth", 1), ("opposite", -1)]:
            rays = grid.rays(frame, name)
            self.assertEqual(rays.shape, (26, 4096, 3))
            np.testing.assert_array_equal(rays[15], center)
            np.testing.assert_array_equal(grid.rays(frame, name, True), rays[[0, 25]])
            # Row points along +Y, column along +X. Their cross product is -Z.
            expected = 300 - sign * np.arange(-15, 11) * 7910 / 9362
            np.testing.assert_allclose(
                rays[:, :, 2],
                np.broadcast_to(expected[:, None], (26, 4096)),
                atol=1e-10,
                rtol=0,
            )

    def test_registration_and_scan_identity(self):
        for case, sample, old, new in (
            ("w016", "PHerc0139", "20250728140407", "20261223220525"),
            ("46527", "PHerc0814", "20250804134230", "20261223201937"),
        ):
            reg = grid.registration(case)
            self.assertEqual(reg["sample"], sample)
            with patch.object(grid, "volume") as volume:
                for view in VIEWS:
                    grid.scan(case, view)
                    volume.assert_called_with(
                        sample, old if view == "previous" else new
                    )
            g = surface()
            base = grid.local(g, (1, 1), case, "previous")[0]
            np.testing.assert_array_equal(
                base, grid.local(g, (1, 1), case, "unchanged")[0]
            )
            a = np.array(reg["matrix"])
            moved = grid.local(g, (1, 1), case, "affine")[0]
            # Registration rounds control vertices to float32 before interpolation.
            np.testing.assert_allclose(
                moved, base @ a[:, :3].T + a[:, 3], atol=4e-5, rtol=0
            )
            z = read(ROOT.parent / "baselines.json")[sample]["axial_model"]
            axial = base * [1, 1, z["z_scale"]] + [*z["xy_shift"], z["z_shift"]]
            np.testing.assert_allclose(
                grid.local(g, (1, 1), case, "axial")[0], axial, atol=4e-5, rtol=0
            )
            smooth = grid.local(g, (1, 1), case, "smooth")
            opposite = grid.local(g, (1, 1), case, "opposite")
            np.testing.assert_array_equal(smooth, opposite)

    def test_halo_only_overlap(self):
        # The first window ends at 52.76 pooled pixels. Its halo reaches 53.58.
        for axis in (0, 1):
            origin = np.zeros((1, 2), dtype=int)
            origin[0, axis] = 53
            self.assertFalse(separated((0, 0), origin))
            origin[0, axis] = 54
            self.assertTrue(separated((0, 0), origin))

    def test_integer_centers_and_half_open_edges(self):
        for case, point, shape, origin, pixel, cell in (
            ("w016", (5004, 2271), (3, 2), (94, 43), (55, 3), (3, 0)),
            ("46527", (1112, 1098), (2, 3), (21, 20), (5, 52), (0, 3)),
        ):
            first, blocks = ink_patch.request(case, point, shape)
            self.assertEqual(tuple(first), origin)
            self.assertEqual(
                blocks, [(origin[0] + i, origin[1] + j) for i, j in np.ndindex(*shape)]
            )
            np.testing.assert_array_equal(
                grid.block_index(point, 1) - first * 64, pixel
            )
            np.testing.assert_array_equal(grid.block_index(point, 16) - first * 4, cell)
            np.testing.assert_allclose(
                grid.pooled_edges(first), first * 64 * 7910 / 9596
            )
        # At an exact input-pixel boundary, the upper interval owns the point.
        np.testing.assert_array_equal(grid.block_index([1976, 1977], 1), [2397, 2399])
        for rc in ((-1, 0), (1.5, 1), (0, 0, 0)):
            with self.assertRaises(ValueError):
                grid.block_index(rc)
        for rc, shape in [
            ((2130, 0), (1, 1)),
            ((0, 3454), (1, 1)),
            ((1, 1), (1, 13)),
            ((1, 1), (0, 1)),
        ]:
            with self.assertRaises(ValueError):
                ink_patch.request("46527", rc, shape)

    def test_rectangular_assembly_and_bad_predictions(self):
        a = np.arange(6 * 2 * 3 * 4).reshape(6, 2, 3, 4)
        for tiles in (a, a[:, 0]):
            expected = np.concatenate(
                [np.concatenate(tiles[i : i + 3], axis=-1) for i in (0, 3)], axis=-2
            )
            np.testing.assert_array_equal(ink_patch.assemble(tiles, (2, 3)), expected)
        with self.assertRaises(ValueError):
            ink_patch.assemble(a[:-1], (2, 3))
        with self.assertRaisesRegex(ValueError, "No saved scores"):
            ink_patch.prediction_indices("w016", [(0, 0)])
        with self.assertRaisesRegex(ValueError, "CT does not match"):
            ink_patch.published(
                "46527", "smooth", [(21, 20)], np.zeros((1, 26, 64, 64), "u1")
            )

    def test_detector_input(self):
        x = np.zeros((1, 26, 64, 64), np.uint8)
        x[0, 0, 0, :5] = [0, 1, 199, 200, 255]
        y = prepare(x)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(
            y[0, 0, 0, :5],
            np.array([0, 1, 199, 200, 200], np.float32) * np.float32(1 / 255),
        )
        self.assertEqual(x[0, 0, 0, 4], 255)
        for bad in (x[:, 1:], x[0], x.astype(np.float32)):
            with self.assertRaises(ValueError):
                prepare(bad)


class Ranking(unittest.TestCase):
    def test_weighted_ties_and_inactive_cells(self):
        pairs = np.array([[1, 3], [4, 0], [2, 2], [0, 1], [0, 0]])
        s = np.array([2.0, 0.0, -0.0, 2.0, 99.0], np.float32)
        y = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1], np.int8)
        for values in (s, np.zeros_like(s), -s):
            expanded = np.repeat(values, [4, 4, 4, 1, 0])
            ref = binary_metrics(y, expanded)
            got = score.ranked(pairs, values)
            self.assertEqual((got["pixels"], got["ink"], got["cells"]), (13, 6, 4))
            for key in ("ap", "auroc"):
                self.assertAlmostEqual(got[key], ref[key], places=14)
                self.assertEqual(got[key], score.ranked(pairs[::-1], values[::-1])[key])
        tied = score.ranked(pairs, np.zeros_like(s))
        self.assertAlmostEqual(tied["ap"], 6 / 13)
        self.assertEqual(tied["auroc"], 0.5)

    def test_strict_majority_and_shift(self):
        y = np.zeros((2, 4, 4, 2), dtype=np.int64)
        y[0, 0] = [[45, 43], [43, 45], [44, 44], [0, 87]]
        y[1, 0, 0] = [0, 120]
        s = np.zeros((2, 4, 4), np.float32)
        s[0, 0] = [0, 1, 8, -8]
        s[1, 0, 0] = 2
        out = score.summarize(y, s)
        self.assertEqual(
            out["majority"],
            {"cells": 3, "pixels": 3, "ink": 2, "ap": 1.0, "auroc": 1.0},
        )
        self.assertEqual(out["mixed_blocks"], 1)
        self.assertAlmostEqual(out["mean_block_auc"], score.ranked(y[0], s[0])["auroc"])
        self.assertEqual(out["shifted"]["auroc"], 0.5)
        self.assertEqual(out["shifted"]["pixels"], out["original"]["pixels"])
        delta = score.compare(y, s, s)
        self.assertEqual(delta["pooled"], 0)
        self.assertEqual(delta["per_block"]["undefined"], 1)
        self.assertEqual(delta["omit_one"]["undefined"], 1)
        self.assertEqual(delta["omit_one"]["ties"], 1)

    def test_invalid_and_single_class(self):
        for pairs, values in (
            ([[0, 1]], [np.nan]),
            ([[0, 1]], [np.inf]),
            ([[-1, 0]], [1.0]),
            ([[0.0, 1.0]], [1.0]),
            ([[0, 1], [1, 0]], [1.0]),
        ):
            with self.assertRaises(ValueError):
                score.ranked(pairs, values)
        for counts in ([0, 0], [4, 0], [0, 1]):
            r = score.ranked([counts], [1.0])
            self.assertIsNone(r["ap"])
            self.assertIsNone(r["auroc"])

    def test_synthetic_sparse_centers(self):
        # Two points in one output cell, a second mask in another tile,
        # and an ignored point that lies outside the selected blocks.
        val = np.array([[1, 1], [2, 1], [80, 80]])
        sep = np.array([[132, 135], [132, 136]])
        tile = np.zeros((128, 128), np.uint8)
        tile[2, 1] = 1
        plan = {
            "eligible": [
                {"group": "validation", "block": [0, 0]},
                {"group": "separate", "block": [2, 2]},
            ],
            "counts": {"validation": {"ok_pixels": 2}, "separate": {"ok_pixels": 2}},
        }
        with (
            patch.object(score, "masks", return_value=(val, sep)),
            patch.object(score, "layer", return_value={(0, 0): tile}),
        ):
            out = score.counts("w016", None, plan)
            np.testing.assert_array_equal(out[0, 0, 0], [1, 1])
            np.testing.assert_array_equal(out[1, 2, 2], [2, 0])
            self.assertEqual(out.sum(), 4)
            plan["counts"]["validation"]["ok_pixels"] = 3
            with self.assertRaisesRegex(ValueError, "denominator"):
                score.counts("w016", None, plan)


class Receipts(unittest.TestCase):
    def test_frozen_artifacts(self):
        frozen = ROOT / "freeze.json"
        self.assertEqual(
            hashlib.sha256(frozen.read_bytes()).hexdigest(),
            "555601a8287edc6b206567a4644f5cfbd240124bbf7a4f94856bc6ea1d0d3133",
        )
        for name, pin in read(frozen).items():
            with self.subTest(file=name):
                raw = (ROOT.parents[1] / name).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), pin)

    def test_support_conservation_and_separation(self):
        for case, n_val, n_sep, val_pixels, sep_pixels in (
            ("w016", 91, 160, 178146, 500381),
            ("46527", 70, 107, 161051, 428993),
        ):
            plan = read(ROOT / (case + "-plan.json"))
            rows = plan["eligible"]
            self.assertEqual(len({tuple(r["block"]) for r in rows}), n_val + n_sep)
            self.assertEqual(
                [r["group"] for r in rows],
                ["validation"] * n_val + ["separate"] * n_sep,
            )
            old = ROOT.parent / CASES[case]
            origins = np.array(read(old / "origins.json"))
            previous = read(old / "plan.json")
            if isinstance(previous, dict):
                previous = previous["validation"]
            forbidden = {
                tuple(z)
                for row in previous + read(old / "survey.json")["sites"]
                for z in row["footprint_zyx"]
            }
            forbidden.update(tuple(z) for row in rows[:n_val] for z in row["chunks"])
            val = np.array([r["block"] for r in rows[:n_val]])
            for row in rows[n_val:]:
                block = row["block"]
                self.assertTrue(separated(block, origins))
                self.assertTrue((np.abs(val - block).max(axis=1) > 1).all())
                self.assertTrue(forbidden.isdisjoint(map(tuple, row["chunks"])))
            self.assertTrue(all(row["chunks"] for row in rows))
            metrics = read(ROOT / (case + "-metrics.json"))
            inputs = read(ROOT / (case + "-inputs.json"))
            for group, n, pixels in (
                ("validation", n_val, val_pixels),
                ("separate", n_sep, sep_pixels),
            ):
                tally = plan["counts"][group]
                self.assertEqual(
                    sum(v for k, v in tally.items() if k.endswith("_pixels")), pixels
                )
                dropped = Counter(
                    why + "_blocks" for g, _, why in plan["excluded"] if g == group
                )
                self.assertEqual(
                    dict(dropped, ok_blocks=n),
                    {k: v for k, v in tally.items() if k.endswith("_blocks")},
                )
                self.assertEqual(metrics[group]["blocks"], n)
                for m in VIEWS:
                    table = metrics[group]["views"][m]
                    for key in ("original", "shifted"):
                        self.assertEqual(table[key]["pixels"], tally["ok_pixels"])
                    self.assertEqual(inputs["zero_blocks"][m], [])
                    corr = inputs["correlations"][group][m]
                    self.assertEqual(len(corr), n)
                    self.assertTrue(np.all(np.abs(corr) <= 1))

    def test_all_score_vectors_and_window_order(self):
        for case in CASES:
            rows = read(ROOT / (case + "-plan.json"))["eligible"]
            pins = read(ROOT / (case + "-scores.json"))
            hashes = read(ROOT / (case + "-blocks.json"))
            with np.load(ROOT / (case + "-scores.npz"), allow_pickle=False) as z:
                self.assertEqual(set(z), {"block", *VIEWS})
                self.assertEqual(z["block"].tolist(), [r["block"] for r in rows])
                self.assertEqual({k: digest(z[k]) for k in z}, pins)
                for m in VIEWS:
                    self.assertEqual(len(hashes[m]), len(rows))
                    self.assertEqual(z[m].shape, (len(rows), 4, 4))
                    self.assertEqual(z[m].dtype, np.float32)
                    self.assertTrue(np.isfinite(z[m]).all())


if __name__ == "__main__":
    unittest.main()
