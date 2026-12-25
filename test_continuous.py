"""Offline tests for continuous sampling, probability combination and study design.

All intensities, scores and annotations used here are synthetic. The release
checks read only the frozen manifests, history index and packaged geometry.
"""

import hashlib
import json
import unittest
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import continuous_blend as blend
import continuous_metrics as metrics
import continuous_region as region
import continuous_study as study

ROOT = region.ROOT
FLAT = np.ones((128, 128), dtype="f4")


def read(p):
    return json.loads(p.read_bytes())


def taper():
    a = np.hanning(128)
    return np.maximum(np.outer(a, a) / a.max() ** 2, 0.001).astype("f4")


def surface():
    i, j = np.indices((52, 59))
    return np.stack((150 + 2 * j, 200 + 3 * i, 70 + 0.5 * (i + j)), axis=-1).astype(
        "f4"
    )


class Placement(unittest.TestCase):
    def test_native_order_and_half_open_edges(self):
        canvas = (413, 349)
        for stride, phase in product((64, 128), (0, 32)):
            for top, size in [
                ((128, 128), (128, 128)),
                ((32, 32), (1, 1)),
                ((271, 186), (142, 163)),
                ((412, 348), (1, 1)),
            ]:
                axes = []
                for n, lo, extent in zip(canvas, top, size, strict=True):
                    axes.append(
                        [
                            p
                            for p in range(n - 127)
                            if (p == n - 128 or p % stride == phase)
                            and max(p, lo) < min(p + 128, lo + extent)
                        ]
                    )
                want = list(product(*axes))
                self.assertEqual(blend.windows(canvas, top, size, stride, phase), want)
        self.assertEqual(
            blend.windows((384, 384), (128, 128), (128, 128), 128), [(128, 128)]
        )

    def test_invalid_windows(self):
        for args in [
            ((127, 200), (0, 0), (2, 2)),
            ((200, 200), (-1, 0), (2, 2)),
            ((200, 200), (1, 1), (0, 1)),
            ((200, 200), (1, 1), (200, 1)),
            ((200, 200), (1, 1), (1, 1), 96, 0),
            ((200, 200), (32, 31), (1, 1), 64, 32),
        ]:
            with self.assertRaises(ValueError):
                blend.windows(*args)
        with self.assertRaises(ValueError):
            blend.rectangle([])
        with self.assertRaises(ValueError):
            blend.region((1, 1), (0, 1), (4, 4))

    def test_isolated_right_and_bottom_suffix(self):
        for canvas, phase in product([(313, 363), (321, 257), (155, 128)], (0, 32)):
            origin = (phase, phase)
            shape = tuple(n - phase for n in canvas)
            coords = blend.windows(canvas, origin, shape, 128, phase)
            levels = {point: (i + 1) / 16 for i, point in enumerate(coords)}
            tiles = np.stack([FLAT * x for x in levels.values()])
            out = blend.merge(
                origin, np.ones(shape, bool), coords, tiles, FLAT, isolated_phase=phase
            )
            r, c = np.indices(shape)
            # Every coordinate uses its native non-overlap tile, clamped to
            # the last whole tile only in the trailing incomplete strip.
            y = np.minimum(phase + (r // 128) * 128, canvas[0] - 128)
            x = np.minimum(phase + (c // 128) * 128, canvas[1] - 128)
            expected = np.full(shape, np.nan)
            for (i, j), value in levels.items():
                expected[(i == y) & (j == x)] = value
            np.testing.assert_array_equal(out["score"], expected)
            np.testing.assert_array_equal(out["count"], 1)
            np.testing.assert_array_equal(out["spread"], 0)

    def test_shifted_subcrop_matches_whole_map(self):
        rng = np.random.default_rng(702)
        canvas = (317, 379)
        phase = 32
        whole = (32, 32)
        size = (285, 347)
        valid = rng.random(size) > 0.16
        anchors = blend.windows(canvas, whole, size, 64, phase)
        p = rng.random((len(anchors), 128, 128), dtype=np.float32)
        p[2] = np.nan
        full = blend.merge(whole, valid, anchors, p, taper())
        for origin, shape in [
            ((89, 127), (101, 129)),
            ((190, 240), (127, 139)),
            ((316, 378), (1, 1)),
        ]:
            sl = blend.region(whole, origin, shape)
            subset = blend.windows(canvas, origin, shape, 64, phase)
            data = p[[anchors.index(point) for point in subset]]
            crop = blend.merge(origin, valid[sl], subset, data, taper())
            for key in full:
                np.testing.assert_array_equal(crop[key], full[key][sl], err_msg=key)

    def test_weighted_population_spread_and_holes(self):
        anchors = [(0, 0), (0, 64), (64, 0), (64, 64)]
        levels = np.array([0.125, 0.875, np.nan, 0.375], dtype="f4")
        valid = np.ones((5, 7), bool)
        valid[1, 3] = False
        t = taper()
        out = blend.merge((80, 98), valid, anchors, levels[:, None, None] * FLAT, t)
        for i, j in np.ndindex(*valid.shape):
            if not valid[i, j]:
                for k in ("score", "spread"):
                    self.assertTrue(np.isnan(out[k][i, j]))
                for k in ("weight", "numerator", "count", "uint8"):
                    self.assertEqual(out[k][i, j], 0)
                continue
            weights = np.array([t[80 + i - y, 98 + j - x] for y, x in anchors], float)
            idx = np.isfinite(levels)
            z = levels[idx].astype(float)
            w = weights[idx] / weights[idx].sum()
            avg = z @ w
            sd = np.sqrt((z - avg) ** 2 @ w)
            self.assertAlmostEqual(out["weight"][i, j], weights[idx].sum(), places=6)
            self.assertAlmostEqual(out["score"][i, j], avg, places=6)
            self.assertAlmostEqual(out["spread"][i, j], sd, places=7)
            self.assertEqual(out["count"][i, j], 3)
        self.assertGreater(float(t.min()), 0)
        self.assertTrue(np.all(valid == np.isfinite(out["score"])))

    def test_zero_score_versus_missing_prediction(self):
        p = np.zeros((2, 128, 128), "f4")
        p[1] = np.nan
        out = blend.merge(
            (0, 0), np.ones((128, 192), bool), [(0, 0), (0, 64)], p, taper()
        )
        np.testing.assert_array_equal(out["uint8"], 0)
        np.testing.assert_array_equal(out["count"][:, :128], 1)
        self.assertTrue(np.isnan(out["score"][:, 128:]).all())
        self.assertTrue(np.isnan(out["spread"][:, 128:]).all())
        np.testing.assert_array_equal(
            blend.encode(np.array([np.nan, -1, 0.5, 1, 1.01], "f4")),
            [0, 0, 127, 255, 255],
        )

    def test_reject_corrupt_tile_or_taper(self):
        mask = np.ones((3, 4), bool)
        for bad in [-0.1, 1.1, np.inf, np.nan]:
            p = FLAT.copy()[None]
            p[0, 1, 1] = bad
            with self.assertRaises(ValueError):
                blend.merge((0, 0), mask, [(0, 0)], p, FLAT)
        for coords in [[(0, 0), (0, 0)], [(0, 1), (0, 0)], [(50, 50)]]:
            with self.assertRaises(ValueError):
                blend.merge((0, 0), mask, coords, np.stack([FLAT] * len(coords)), FLAT)
        with self.assertRaises(ValueError):
            blend.merge((0, 0), mask, [(0, 0)], FLAT[None], FLAT * 0)


class Geometry(unittest.TestCase):
    def test_asymmetric_grid_with_hole_and_jump(self):
        g = surface()
        g[16, 23] = -1
        g[38, 41, 2] += 80
        xyz, normal, good = region.geometry(g, (0, 0), (260, 295))
        self.assertFalse(good[79, 115])
        self.assertFalse(good[190, 205])
        self.assertFalse(good[-5:].any())
        self.assertFalse(good[:, -5:].any())
        self.assertTrue(good[0, 0] and good[64, 128])
        np.testing.assert_array_equal(xyz[~good], 0)
        np.testing.assert_array_equal(normal[~good], 0)
        i, j = (np.argwhere(good).T + 0.5) / 5
        expected = np.column_stack((150 + 2 * j, 200 + 3 * i, 70 + 0.5 * (i + j)))
        np.testing.assert_allclose(xyz[good], expected, rtol=0, atol=1e-11)
        n = np.array([1.5, 1, -6])
        np.testing.assert_allclose(
            normal[good],
            np.broadcast_to(n / np.linalg.norm(n), expected.shape),
            rtol=0,
            atol=1e-11,
        )
        for origin, shape in [
            ((51, 47), (183, 211)),
            ((63, 127), (1, 1)),
            ((218, 257), (42, 38)),
        ]:
            sl = blend.region((0, 0), origin, shape)
            for whole, sub in zip(
                (xyz, normal, good), region.geometry(g, origin, shape), strict=True
            ):
                np.testing.assert_array_equal(whole[sl], sub)

    def test_physical_depth_bounds(self):
        xyz = np.zeros((5, 7, 3))
        xyz[:] = [63.25, 125, 64]
        n = np.zeros_like(xyz)
        n[..., 2] = 1
        mask = np.ones((5, 7), bool)
        chunks = region.footprint(xyz, n, mask, (256, 256, 256))
        self.assertEqual(chunks, list(product((0, 1), [1], (0, 1))))
        with self.assertRaises(ValueError):
            region.footprint(xyz, n, mask, (66, 256, 256))
        self.assertEqual(region.footprint(xyz, n, ~mask, (256, 256, 256)), [])

    def test_abort_before_any_voxel_request(self):
        with (
            patch.object(region, "released", return_value=surface()),
            patch.object(region, "volume") as volume,
        ):
            volume.return_value.shape = (500, 500, 500)
            with self.assertRaisesRegex(ValueError, "frozen area"):
                region.sample("w016", (15, 24), (110, 82), allowed=[])
            volume.return_value.chunk.assert_not_called()
            volume.return_value.box.assert_not_called()
        with self.assertRaises(ValueError):
            region.geometry(surface(), (200, 20), (61, 10))
        with patch.object(region, "sample") as sample:
            with self.assertRaisesRegex(ValueError, "do not fit"):
                region.prepare(
                    "w016",
                    (512, 512),
                    (128, 128),
                    None,
                    shift=True,
                    context=(512, 512, 128, 128),
                )
            sample.assert_not_called()


class ImageMetrics(unittest.TestCase):
    def test_absolute_edges_weighted_by_profile_count(self):
        i, j = np.indices((192, 230))
        # A drop in rows, a rise in columns and different smooth slopes.
        a = 2 * i + 3 * j - 12 * (i >= 64) + 18 * (j >= 128)
        d = metrics.transitions(a, (64, 0))
        self.assertEqual(
            [(x["position"], x["profiles"]) for x in d["lines"]],
            [(128, 230), (128, 192)],
        )
        want = (10 * 230 + 21 * 192) / (230 + 192)
        near = (2 * 230 + 3 * 192) / (230 + 192)
        self.assertAlmostEqual(d["jump"], want)
        self.assertAlmostEqual(d["nearby"], near)
        self.assertAlmostEqual(d["ratio"], want / near)
        self.assertEqual(metrics.transitions(a, (64, 0), 128, 64)["ratio"], 1)
        self.assertIsNone(metrics.transitions(np.zeros((128, 128)), (0, 0)))
        self.assertIsNone(metrics.transitions(np.zeros((128, 128)), (64, 64))["ratio"])
        with self.assertRaises(ValueError):
            metrics.transitions(np.full((128, 128), np.nan), (64, 64))

    def test_contrast_excludes_tile_borders(self):
        i, j = np.indices((256, 256))
        a = (2 * i - 3 * j).astype(float)
        edge = (i % 128 < 16) | (i % 128 >= 112) | (j % 128 < 16) | (j % 128 >= 112)
        a[edge] = 1e6
        self.assertEqual(metrics.contrast(a, (0, 0)), 20)
        # Cropping half a tile off each end preserves the global exclusion.
        self.assertEqual(metrics.contrast(a[64:-64, 64:-64], (64, 64)), 20)

    def test_gaussian_hole_and_phase_controls(self):
        a = np.full((128, 128), 0.25, "f4")
        a[47:57, 30:55] = np.nan
        np.testing.assert_array_equal(metrics.filtered(a), a)
        i, j = np.indices(a.shape)
        x = ((i + 2 * j) % 32).astype("f4") / 64
        data = {"support": np.ones_like(a, bool), "ct": i + j}
        for key in ("isolated", "uniform", "blended"):
            data[key] = x
            data[key + "_offset"] = x + 0.125
        d = metrics.engineering(data, (64, 64))
        for key in ("isolated", "uniform", "blended", "blur"):
            self.assertAlmostEqual(d[key]["shift_mean_absolute"], 0.125)
            self.assertAlmostEqual(d[key]["shift_p95_absolute"], 0.125)
            self.assertIsNone(d[key]["at_64_only"])
        self.assertLess(d["blur"]["contrast_8px"], d["isolated"]["contrast_8px"])
        data["support"][0, 0] = False
        with self.assertRaises(ValueError):
            metrics.engineering(data, (64, 64))

    def test_border_labels_and_tied_probabilities(self):
        y = np.full((2, 128, 128), -1, dtype=np.int8)
        # Four border points and two interior points, with one mixed tile.
        y[0, 7, 8] = 0
        y[0, 8, 7] = 1
        y[0, 8, 8] = 1
        y[0, 119, 119] = 0
        y[1, 120, 119] = 0
        y[1, 119, 120] = 0
        scores = np.full(y.shape, 0.5, "f4")
        d = metrics.annotated(y, {"synthetic": scores})
        for part, n, p in [("all", 6, 2), ("border", 4, 1), ("interior", 2, 1)]:
            summary = d[part]["synthetic"]
            self.assertEqual(summary["pooled"]["n_supervised"], n)
            self.assertEqual(summary["pooled"]["ap"], p / n)
            self.assertEqual(summary["mean_tile_auroc"], 0.5)
            self.assertEqual(summary["mixed_tiles"], 1)
        scores[0, 7, 8] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing annotated"):
            metrics.annotated(y, {"synthetic": scores})


class Study(unittest.TestCase):
    def test_all_frozen_inputs(self):
        pins = read(ROOT / "freeze.json")
        self.assertEqual(len(pins), 36)
        for key, value in pins.items():
            with self.subTest(source=key):
                self.assertEqual(
                    hashlib.sha256((region.HERE / key).read_bytes()).hexdigest(), value
                )

    def test_disjoint_contexts_and_windows(self):
        rows = read(ROOT / "plan.json")["rows"]
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(v["group"] == "fresh" for v in rows), 2)
        with np.load(ROOT / "history.npz", allow_pickle=False) as archive:
            masks = dict(archive)
        for row in rows:
            top, left, h, w = row["context_rc"]
            schedules = region.schedules(*study.inputs(row), shift=True)
            for r, c in region.union(schedules):
                self.assertTrue(
                    top <= r <= top + h - 128 and left <= c <= left + w - 128
                )
            points = np.array(row["chunks_zyx"])
            flags = masks[row["case"]][tuple(points.T)]
            self.assertFalse((flags & 224).any())
            if row["group"] == "fresh":
                self.assertFalse(flags.any())
            self.assertEqual(
                int(np.count_nonzero(flags)), row["overlap"]["any_history"]
            )
        for x, y in combinations(rows, 2):
            if x["case"] != y["case"]:
                continue
            self.assertTrue(
                set(map(tuple, x["chunks_zyx"])).isdisjoint(map(tuple, y["chunks_zyx"]))
            )
            r, c, h, w = x["context_rc"]
            i, j, m, n = y["context_rc"]
            self.assertTrue(
                r + h + 2 <= i or i + m + 2 <= r or c + w + 2 <= j or j + n + 2 <= c
            )

    def test_monitored_rectangles_cover_each_known_tile_once(self):
        for case, name, total in [("w016", "cross", 23), ("46527", "replica", 17)]:
            sites = read(ROOT.parent / name / "origins.json")
            self.assertEqual(len(sites), total)
            for origin in sites:
                hits = 0
                for row in study.MONITORED:
                    if row["case"] == case:
                        delta = np.subtract(origin, row["origin_rc"])
                        hits += int(
                            (delta >= 0).all()
                            and (delta + 128 <= row["shape_rc"]).all()
                        )
                self.assertEqual(hits, 1)

    def test_synthetic_study_from_render_to_display(self):
        row = {
            "case": "w016",
            "id": "synthetic",
            "group": "fresh",
            "origin_rc": [320, 320],
            "shape_rc": [128, 128],
            "context_rc": [224, 224, 320, 320],
            "chunks_zyx": [[1, 2, 3]],
        }

        def fake(case, top, extent, workers, allowed):
            self.assertEqual((top, extent), ((224, 224), (320, 320)))
            self.assertEqual(allowed, [[1, 2, 3]])
            stack = np.broadcast_to(
                np.arange(21, dtype="u1")[:, None, None], (21, *extent)
            )
            return (
                stack,
                np.ones(extent, bool),
                np.zeros((3, *extent), "f4"),
                [(1, 2, 3)],
            )

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "test"
            with patch.object(region, "sample", side_effect=fake):
                receipt = study.render(row, folder, 1)
            coords = np.load(folder / "origins.npy", allow_pickle=False)
            self.assertEqual(len(coords), receipt["windows"])
            rng = np.random.default_rng(2718)
            p = rng.random((len(coords), 128, 128), dtype=np.float32)
            np.savez(folder / "predictions.npz", probabilities=p, taper=taper())
            report = study.combine(row, folder)
            self.assertEqual(read(folder / "report.json"), report)
            self.assertEqual(report["engineering"]["pixels"], 128**2)
            with np.load(folder / "maps.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["count"], 4)
                np.testing.assert_array_equal(z["ct"], 10)
                self.assertTrue(z["support"].all())
                with np.load(folder / "display.npz", allow_pickle=False) as view:
                    self.assertEqual(set(view.files), set(study.DEMO))
                    for k in study.DEMO:
                        np.testing.assert_array_equal(z[k], view[k])
            np.save(folder / "origins.npy", coords[::-1])
            with self.assertRaisesRegex(ValueError, "order changed"):
                region.maps(*study.inputs(row), folder, shift=True)


if __name__ == "__main__":
    unittest.main()
