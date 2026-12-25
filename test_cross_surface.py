"""Offline geometry, reader, paired-rendering and frozen-receipt checks."""

import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import cross_native
from cross_bundle import ZIP, pack, unpack
from cross_predict import load, validate
from cross_render import pooled, read_grid
from cross_surface import DEPTH, GRID_NAME, ROOT, controls, move, positions
from cross_survey import candidates, mapped, summarize
from cross_view import score_data, section, survey_data
from ink import separate
from ink_split import HERE, read, sha


def plane():
    y, x = np.mgrid[:34, :34]
    return np.stack([5 * x + 100, 5 * y + 200, x * 0 + 50], axis=-1).astype(np.float32)


class PooledSurface(unittest.TestCase):
    def test_pixel_centers_depth_and_orientation(self):
        origin = (9, 12)
        q, off = controls(plane(), origin)
        a = positions(q, off)
        self.assertEqual(a.shape, (21, 128, 128, 3))
        np.testing.assert_allclose(a[0, 0, 0, :2], [112.5, 209.5], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            a[-1, -1, -1, :2], [239.5, 336.5], atol=1e-10, rtol=0
        )
        centers = np.arange(13, 97).reshape(21, 4).mean(1)
        np.testing.assert_allclose(a[:, 71, 9, 2], 50 - (centers - 54) * 2.399 / 9.362)
        self.assertAlmostEqual(float(DEPTH[10]), 0.5 * 2.399 / 9.362)

    def test_planning_and_camera(self):
        q, off = controls(plane(), (9, 12))
        xyz, xy, _ = mapped(q, off, "previous")
        edges, cam, _ = mapped(q, off, "previous", geometry_only=True)
        np.testing.assert_array_equal(xyz[[0, 10, 11, -1]], edges)
        np.testing.assert_array_equal(cam, xy)
        np.testing.assert_allclose(xy[40, 40], [176.5, 273.5, 50])
        np.testing.assert_allclose(xy[80, 0], [136.5, 313.5, 50])

    def test_holes_jumps_and_missing_boundary(self):
        for value in [-1, np.nan, 500]:
            a = plane()
            a[10, 12, 1] = value
            with self.assertRaises(ValueError):
                controls(a, (0, 0))
        for p in [(39, 54), (-1, 3), (0.0, 20.0)]:
            with self.assertRaises(ValueError):
                controls(plane(), p)
        with self.assertRaises(ValueError):
            positions(np.zeros((28, 28, 3)), np.array([0, 0]))

    def test_holes_do_not_enter_calibration(self):
        a = np.array([[[-1, -1, -1], [13.0, 1, 12], [1, 3, 4]]])
        seen = []

        def f(v):
            seen.extend(v.tolist())
            return v + 1

        np.testing.assert_array_equal(
            move(a, f, [15, 15, 14]), [[[-1] * 3, [-1] * 3, [2, 4, 5]]]
        )
        self.assertEqual(len(seen), 2)

    def test_pool(self):
        planes = np.broadcast_to(
            np.arange(109, dtype="u1")[:, None, None], (109, 128, 128)
        )
        actual = pooled(planes.tobytes())
        np.testing.assert_equal(actual[:, 0, 0], np.arange(14, 95, 4))
        with self.assertRaises(ValueError):
            pooled(planes.tobytes()[:-1])

    def test_xy_intersection(self):
        q = plane()
        q[:, :, 2] = q[:, :, 1]
        lines = section(q, np.array([151, 251, 251]))
        self.assertGreater(len(lines), 10)
        np.testing.assert_allclose(lines[:, :, 1], 40)
        self.assertEqual(len(section(q, np.zeros(3))), 0)
        q[:] = -1
        self.assertEqual(len(section(q, np.ones(3))), 0)

    def test_complete_lattice(self):
        origins = [tuple(p) for i, j in np.ndindex(8, 8) for p in candidates(i, j)]
        self.assertEqual(len(origins), 54 * 56)
        self.assertEqual(len(set(origins)), len(origins))

    def test_absent_correlation_has_a_denominator(self):
        row = read(ROOT / "survey-results.json")["sites"][0]
        row["ncc"]["previous"]["smooth"] = None
        stats = summarize([row])["previous"]["smooth"]
        self.assertEqual((stats["n"], stats["missing"], stats["comparable"]), (0, 1, 0))
        self.assertIsNone(stats["p10_median_p90"])


class PublishedStudy(unittest.TestCase):
    def test_frozen_material(self):
        for f, h in read(ROOT / "freeze.json").items():
            self.assertEqual(sha(HERE / f), h, f)

    def test_disjoint_survey(self):
        val = read(ROOT / "plan.json")
        rows = read(ROOT / "survey.json")["sites"]
        self.assertEqual(
            [len(val), sum(r["fresh"] for r in val), len(rows)], [23, 10, 54]
        )
        used = {tuple(p) for r in val for p in r["footprint_zyx"]}
        seen = val.copy()
        for r in rows:
            q = set(map(tuple, r["footprint_zyx"]))
            self.assertFalse(used & q)
            self.assertTrue(all(separate(r, x) for x in seen))
            seen.append(r)
            used.update(q)
        self.assertEqual(len(used), 1619)

    def test_distribution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = unpack(ZIP, root / GRID_NAME)
            g = read_grid(folder)
            self.assertEqual(g.shape, (1404, 1444, 3))
            self.assertEqual(int((g[..., 0] >= 0).sum()), 1713552)
            with self.assertRaises(FileExistsError):
                unpack(ZIP, folder)
            pack(folder, root / "copy.zip")
            self.assertEqual(sha(root / "copy.zip"), sha(ZIP))
            (root / "wrong.zip").write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                unpack(root / "wrong.zip", root / "other")

    @unittest.skipUnless(os.environ.get("VILLA_DEMO_BINARY"), "optional native reader")
    def test_native_reader(self):
        with TemporaryDirectory() as tmp:
            folder = unpack(ZIP, Path(tmp) / GRID_NAME)
            with patch.object(cross_native, "GRID_NAME", str(folder)):
                self.assertEqual(
                    cross_native.check(Path(os.environ["VILLA_DEMO_BINARY"])),
                    read(ROOT / "native.json"),
                )

    def test_no_annotation_arrays_in_downloads(self):
        for name, pins in [
            ("stacks", read(ROOT / "stacks.json")["arrays"]),
            ("scores", read(ROOT / "scores.json")),
        ]:
            validate(load(ROOT / (name + ".npz")), pins, name == "scores")
        with np.load(ROOT / "survey-views.npz", allow_pickle=False) as z:
            self.assertFalse(
                {"truth", "strict_truth", "validation", "supervision"} & set(z.files)
            )
        self.assertEqual(
            read(ROOT / "counts.json")["array_sha256"], read(ROOT / "mask-hashes.json")
        )

    def test_viewer_and_tables(self):
        records, _, report = survey_data()
        self.assertEqual(len(records), 54)
        self.assertEqual(len(score_data()), 23)
        self.assertEqual(summarize(report["sites"]), report["summary"])
        self.assertEqual(
            [r["origin"] for r in records if r["ct"]["smooth"] < r["ct"]["unchanged"]],
            [[640, 2944]],
        )
        for row in records:
            for r in row["xy"].values():
                self.assertTrue(r["lines"])

    def test_archive_digest(self):
        self.assertEqual(
            hashlib.sha256(ZIP.read_bytes()).hexdigest(),
            read(ROOT / "bundle.json")["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
