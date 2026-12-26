# SPDX-License-Identifier: MIT
"""Small offline checks for parent CT, restartable inference, and Field C."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

import numpy as np
import tifffile

import check_fragment as sample
import fragment_source as source
import fragment_score as score
import fragment_maps as maps


class Source(TestCase):
    def test_ledger(self):
        d = source.ledger()
        self.assertEqual(49 * 28, len(d["stored"]) + d["zero_fill"])
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                source.ledger(bad)

    def test_pool_ties_even(self):
        x = np.zeros((118, 128, 128), dtype="u1")
        x[:17] = 255
        x[101:] = 255
        x[17:21] = np.arange(4, dtype="u1")[:, None, None]
        x[97:101] = np.arange(1, 5, dtype="u1")[:, None, None]
        expected = np.zeros((21, 128, 128), dtype="u1")
        expected[[0, -1]] = 2
        entry = {"sha256": source.sha(x), "pooled": source.sha(expected)}
        np.testing.assert_array_equal(source.tile(x.tobytes(), entry), expected)
        with self.assertRaises(ValueError):
            source.tile(x[1:].tobytes(), entry)
        x[0] = 4
        with self.assertRaises(ValueError):
            source.tile(x.tobytes(), entry)

    def test_clip_both_axes(self):
        out = np.zeros((21, 174, 142), "u1")
        v = np.arange(21 * 128 * 128).astype("u1").reshape(21, 128, 128)
        source.place(out, 1, 1, v)
        self.assertFalse(out[:, :128].any())
        self.assertFalse(out[:, :, :128].any())
        np.testing.assert_array_equal(out[:, 128:, 128:], v[:, :46, :14])
        with self.assertRaises(ValueError):
            source.place(out, 2, 0, v)


class Scoring(TestCase):
    def test_all_eight_and_mirrors(self):
        a = np.broadcast_to(
            np.array([0, 0.1, 0.3, 0.9, 0.6, 0.8, 0.2, 0.4], dtype="f4")[
                None, :, None, None
            ],
            (2, 8, 128, 128),
        )
        mirrored, full = score.average(a)[0]
        np.testing.assert_allclose(mirrored, (0 + 0.8 + 0.6 + 0.1) / 4, atol=1e-7)
        np.testing.assert_allclose(full, 3.3 / 8, atol=1e-7)
        with self.assertRaises(ValueError):
            score.average(a[:, :4])
        b = a.copy()
        b[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score.average(b)

    def test_anchors_signal_and_coverage(self):
        v = np.ones((257, 256), bool)
        v[:128, :128] = False
        coords, count = maps.grid(v)
        self.assertEqual(coords, score.active(v))
        self.assertNotIn((0, 0), coords)
        self.assertIn((129, 128), coords)
        self.assertEqual(int(count[-1, -1]), 1)
        self.assertEqual(int(count[160, 150]), 6)
        self.assertFalse(count[:128, :128].any())
        values = np.full((len(coords), 2, 128, 128), 0.25, "f4")
        values[:, 1] = 0.75
        result = score.merge(v.shape, v, [(coords, values)], np.ones((128, 128), "f4"))
        for name, expected in (("mirror", 0.25), ("full", 0.75)):
            self.assertTrue(np.isnan(result[name][~v]).all())
            self.assertTrue((result[name][v] == expected).all())
        with self.assertRaises(ValueError):
            score.merge(v.shape, v, [], np.ones((128, 128), "f4"))

    def test_restart_needs_same_geometry_and_content(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            coords = [(0, 0), (64, 0)]
            path = folder / "batch-0000.npz"
            x = np.zeros((2, 21, 128, 128), "u1")
            a = np.zeros((2, 2, 128, 128), "f4")
            score.put(path, coords, x, a)
            self.assertTrue(np.array_equal(score.get(path, coords, x), a))
            with self.assertRaises(FileExistsError):
                score.put(path, coords, x, a)
            with self.assertRaises(ValueError):
                score.get(path, coords[::-1], x)
            x[0, 0, 0, 0] = 1
            with self.assertRaises(ValueError):
                score.get(path, coords, x)
            bad = folder / "batch-0001.npz"
            score.install(
                bad,
                scores=a,
                source=source.sha(x),
                digest="bad",
                coords=np.array(coords),
            )
            with self.assertRaises(ValueError):
                score.get(bad, coords, x)
            d = score.fixed(coords, 2)
            d.update(device="cpu", gpu=None, torch="test", numpy="test")
            (folder / "run.json").write_text(json.dumps(d))
            self.assertEqual(score.header(folder, coords), d)
            with self.assertRaises(ValueError):
                score.header(folder, coords[::-1])
            with self.assertRaises(ValueError):
                score.fixed(coords, 3)

    def test_tiff_and_field(self):
        field = np.full((128, 128), 127, "u1")
        valid = np.ones_like(field)
        values = np.full(field.shape, 0.5, "f4")
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "map.tif"
            maps.write_tif(f, field)
            self.assertEqual(maps.check_map(f, field, True)["different_bytes"], 0)
            with self.assertRaises(ValueError):
                maps.check_map(f, field - 1, True)
            with self.assertRaises(FileExistsError):
                maps.write_tif(f, field)
            self.assertEqual(tifffile.imread(f)[3, 4], 127)
        self.assertEqual(sample.compare(field, values, valid, valid * 4), (0, 0))
        with self.assertRaises(ValueError):
            sample.compare(field, values, valid, valid * 2)

    def test_released_coverage(self):
        valid = tifffile.imread(maps.ROOT / "valid.tif", maxworkers=1)
        self.assertEqual(source.sha(valid == 255), source.MASK)
        self.assertTrue(np.isin(valid, (0, 255)).all())
        coords, count = maps.grid(valid > 0)
        self.assertEqual(len(coords), 3748)
        np.testing.assert_array_equal(
            count, tifffile.imread(maps.ROOT / "coverage.tif", maxworkers=1)
        )
        np.testing.assert_array_equal(
            np.bincount(count.ravel()), [7454429, 0, 16697, 0, 13956210, 0, 51964]
        )
