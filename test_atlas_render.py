# SPDX-License-Identifier: MIT
"""Offline tests for geometry, sampling and the two atlas comparison masks."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import atlas_render as ar
import atlas_sections as sections
import atlas_stats as stats
import atlas_verify as av
import numpy as np
import tifffile
from scipy.ndimage import label


class Ramp:
    shape = (128, 128, 128)

    @staticmethod
    def chunk(pos):
        r = np.indices((64, 64, 64), dtype=int).sum(0) + 64 * sum(pos)
        return r.astype("u1")


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True]])
        self.grid = np.array(
            [[[55, 50, 51], [75, 51, 62]], [[56, 69, 56], [73, 71, 70]]], dtype="f4"
        )

    def test_edge_connected_only(self):
        valid = np.zeros((4, 4), bool)
        valid[:2, :2] = True
        valid[1:, 1:] = True
        both = ar.complete(valid, largest=False)
        self.assertEqual(both.sum(), 5)
        part = ar.complete(valid, largest=True)
        self.assertEqual(part.sum(), 4)
        self.assertFalse(part[0, 0])
        valid[2, 2] = False
        self.assertEqual(ar.complete(valid, largest=True).sum(), 1)
        self.assertFalse(ar.complete(~np.ones_like(valid), largest=True).any())

    def test_triangulation_and_trilinear(self):
        basis = ar.triangles(self.grid, self.mask)
        xyz = ar.points(basis, np.array([0]))[0]
        row, col = np.indices((20, 20)).reshape(2, -1)
        ids = np.zeros_like(row)
        check = av.barycentric(self.grid, ids, ids, col, row)
        np.testing.assert_allclose(
            check, xyz[:, row, col].transpose(1, 0, 2), atol=3e-14, rtol=0
        )
        np.testing.assert_allclose(
            av.trilinear(Ramp(), xyz), xyz.sum(-1), atol=1e-12, rtol=0
        )
        groups = ar.windows(self.grid, self.mask)
        self.assertEqual(len(ar.addresses(groups)), 8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ramp.npy"
            ar._raster(path, self.grid, self.mask, groups, Ramp.chunk, Ramp.shape)
            ramp = np.load(path, allow_pickle=False)
            np.testing.assert_allclose(ramp[0], xyz.sum(-1), atol=1e-5, rtol=0)
        flat = self.grid.copy()
        flat[0, 1] = flat[0, 0]
        with self.assertRaises(ValueError):
            ar.triangles(flat, self.mask)
        with self.assertRaises(ValueError):
            ar.windows(self.grid - 50, self.mask)

    def test_masks_and_rounding(self):
        src = np.tile(np.arange(1, 401, dtype="f4").reshape(20, 20), (4, 1, 1))
        src[0, 0, 0] = 0.1
        tgt = src.copy()
        tgt[1, 0, 0] = 0
        tgt[2] = 42
        src[3] = 0
        corr = stats.local_r(src, tgt)
        self.assertAlmostEqual(corr[0], 1.0)
        self.assertTrue(np.isnan(corr[2:]).all())
        r = np.ones((1, 5, 4), float)
        r[0, 3] = corr
        zeros = np.zeros(r.shape, "u2")
        zeros[0, 3] = (tgt == 0).sum((1, 2))
        self.assertEqual(np.rint(tgt[0, 0, 0]), 0)
        method = stats.support(r, zeros)
        self.assertEqual(method["variable"].tolist(), [[True, True, False, False]])
        self.assertEqual(
            method["strict_nonzero"].tolist(), [[True, False, False, False]]
        )
        rc = np.array([[3, 1], [3, 3], [4, 1], [4, 3]])
        display = stats.canvas(255, rc)
        self.assertEqual(display.shape, (40, 60))
        self.assertFalse(display[:, 20:40].any())

    def test_exact_rank_and_empty(self):
        rc = np.array([[4, 5], [4, 6], [4, 7], [4, 8]])
        r = np.ones((5, 4))
        r[3] = 0.75
        r[4] = [0.75, np.nextafter(0.75, 1), np.nextafter(0.75, 0), np.nan]
        summary = stats.summary(rc, r, np.isfinite(r).all(0))
        item = summary["profile_against"]["affine"]
        self.assertEqual([item[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(item["best_cell"], [4, 6])
        self.assertEqual(item["worst_cell"], [4, 7])
        self.assertEqual(summary["failed"], 1)
        empty = stats.summary(rc, r, np.zeros(4, bool))
        self.assertIsNone(empty["medians"]["affine"])
        self.assertIsNone(empty["profile_against"]["affine"]["best_cell"])
        json.dumps(empty, allow_nan=False)

    def test_native_sections(self):
        values = {m: self.grid for m in ar.METHODS}
        for row in [(-1, 0, "test"), (True, 0, "test"), (0, 1, "test"), (0, 0, "")]:
            with self.assertRaises(ValueError):
                list(sections._locations(values, self.mask, [row]))
        origin = [0, 0]
        traces = sections.traces(self.grid, self.mask, origin, 60, 0, 0)
        self.assertEqual(len(traces), 2)
        for trace in traces:
            for uvxy in trace:
                error = av.endpoint(
                    self.grid.astype(float), uvxy, origin, {"origin": [0, 0], "z": 60}
                )
                self.assertLess(error, 0.003)
        self.assertEqual(sections.traces(self.grid, ~self.mask, origin, 60, 0, 0), [])

    def test_region_selection(self):
        """Recompute the fragment maximum over all eight released clipped meshes."""
        data = ar.manifest()
        self.assertEqual(len(data["ranges"]), 8253)
        for sample in ar.SAMPLES:
            spec = data["samples"][sample]
            sizes = {}
            with ZipFile(ar.LOCAL.parent / "region" / (sample + "-local.zip")) as z:
                for name in sorted(z.namelist()):
                    if "profile-clipped" not in name or not name.endswith("/x.tif"):
                        continue
                    x = tifffile.imread(BytesIO(z.read(name)))
                    valid = x >= 0
                    full = (
                        valid[:-1, :-1]
                        & valid[:-1, 1:]
                        & valid[1:, :-1]
                        & valid[1:, 1:]
                    )
                    labels, count = label(full)
                    sizes[name.split("/")[1][:14]] = np.bincount(labels.ravel())[
                        1:
                    ].max()
            if sample == "PHerc0343":
                self.assertEqual(len(sizes), 1)
                self.assertEqual(count, 20)
                self.assertEqual(full.sum(), 11689)
                self.assertEqual(max(sizes.values()), 5738)
            else:
                self.assertEqual(len(sizes), 8)
                self.assertEqual(max(sizes, key=sizes.get), spec["segment"])
                self.assertEqual(max(sizes.values()), 12893)
            _, mask = ar.geometry(sample)
            self.assertEqual(mask.sum(), spec["cells"])

    def test_retained_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = {"arrays": {}}
            self.assertIsNone(av.retained(root, spec))
            for m in ar.METHODS:
                path = root / (m + ".npy")
                path.write_bytes(m.encode())
                spec["arrays"][m] = ar.filehash(path)
            self.assertEqual(av.retained(root, spec), root)
            (root / "identity.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                av.retained(root, spec)
            (root / "identity.npy").unlink()
            with self.assertRaises(ValueError):
                av.retained(root, spec)

    def test_pins_and_no_overwrite(self):
        pins = ar.manifest()["ranges"]
        first = next(iter(pins))
        with self.assertRaises(ValueError):
            sections.stations("PHerc0343", [], Path("."), pins={first: [1, "wrong"]})
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                ar.build(Path(d), Path(d))
            self.assertEqual(list(Path(d).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
