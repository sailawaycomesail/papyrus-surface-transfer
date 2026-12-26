# SPDX-License-Identifier: MIT
"""Disconnected TIFXYZ columns on two planar patches with known signed depths."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile as tif

import depth_check as d

SPLIT = [[0, 3], [3, 6]]


class Components(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.surface = self.root / "planes.tifxyz"
        self.store = self.root / "blocks.zarr"
        self.surface.mkdir()
        self.store.mkdir()
        y, x = np.indices((4, 6), dtype=np.float32)
        self.grid = np.stack(
            (x + 2 + 13 * (x >= 3), y + 3, 5 + 8 * (x >= 3)), -1
        ).astype(np.float32)
        self.write_grid()
        self.meta(SPLIT)
        spec = {
            "zarr_format": 2,
            "shape": [24, 12, 24],
            "chunks": [24, 12, 8],
            "dtype": "<u2",
            "order": "C",
            "compressor": None,
            "filters": None,
            "fill_value": 0,
        }
        (self.store / ".zarray").write_text(json.dumps(spec))
        z, y, x = np.indices(spec["shape"])
        # Only the two physical pieces have backing blocks. The middle slab is absent.
        data = (100 * z + 10 * y + x).astype("<u2")
        for k in (0, 2):
            (self.store / f"0.0.{k}").write_bytes(
                data[:, :, k * 8 : k * 8 + 8].tobytes()
            )

    def write_grid(self):
        for k, axis in enumerate("xyz"):
            tif.imwrite(self.surface / f"{axis}.tif", self.grid[:, :, k])

    def meta(self, pieces):
        (self.surface / "meta.json").write_text(
            json.dumps({"format": "tifxyz", "components": pieces})
        )

    def run_strip(self, name, **kw):
        root = self.root / name
        info = d.run(
            self.surface, root, store=self.store, subdivide=4, offsets=[-2, 0, 2], **kw
        )
        keys = json.loads((root / "chunks.json").read_bytes())["required_zyx"]
        return info, keys

    def get(self, name, channel="depth"):
        return tif.imread(self.root / name / (channel + ".tif"))

    @staticmethod
    def expected():
        # Evaluate the affine volume at the two exact +Z planes.
        y, x = np.indices((13, 9), dtype=float) * 0.25
        delta = np.array([-2, 0, 2])[:, None, None]
        left = 100 * (5 + delta) + 10 * (3 + y) + 2 + x
        right = 100 * (13 + delta) + 10 * (3 + y) + 18 + x
        return np.concatenate([left, np.full((3, 13, 3), np.nan), right], axis=2)

    def test_no_seam_or_middle_key(self):
        expected = self.expected()
        for plan in (True, False):
            rep, keys = self.run_strip(str(plan), keys_only=plan)
            self.assertEqual(rep["components"], SPLIT)
            self.assertEqual(rep["vertices"]["missing"], 39)
            self.assertEqual(keys, [[0, 0, 0], [0, 0, 2]])
            np.testing.assert_array_equal(
                self.get(str(plan), "status"), np.where(np.isnan(expected), 0, 2)
            )
        np.testing.assert_array_equal(self.get("False"), expected)
        np.testing.assert_array_equal(self.get("False", "valid"), np.isfinite(expected))
        with self.assertRaises(ValueError):
            d.read_grid(self.surface)
        grid, c = d.read_grid(self.surface, with_components=True)
        for step in (1, 4):
            pos, n = d.sample_grid(grid, step, components=c)
            np.testing.assert_array_equal(pos[::step, ::step], self.grid)
            np.testing.assert_array_equal(n[::step, ::step, 2], np.ones((4, 6)))

    def test_windows_and_halo(self):
        # Even a window wholly inside one component can have a halo in another.
        for first, width in ((0, 3), (3, 3), (2, 2), (1, 4)):
            name = f"w{first}"
            self.run_strip(name, window=[1, first, 2, width])
            np.testing.assert_array_equal(
                self.get(name),
                self.expected()[:, 4:9, 4 * first : 4 * (first + width - 1) + 1],
            )

    def test_gap_singleton_and_missing_payload_are_distinct(self):
        self.meta([[3, 6], [0, 1]])
        (self.store / "0.0.2").unlink()
        _, keys = self.run_strip("sparse", allow_missing=True)
        self.assertEqual(keys, [[0, 0, 2]])
        status = self.get("sparse", "status")
        self.assertTrue(
            (status[:, :, 0] == 1).all()
        )  # A singleton cannot define a column tangent.
        self.assertTrue((status[:, :, 1:12] == 0).all())
        self.assertTrue((status[:, :, 12:] == 4).all())
        self.assertTrue(np.isnan(self.get("sparse")).all())

    def test_neighbor_and_mask_do_not_leak(self):
        self.run_strip("first")
        self.grid[:, 3:, 1] = self.grid[::-1, 3:, 1].copy()
        self.write_grid()
        mask = np.ones((8, 12), np.uint8)
        mask[3, 7] = 0
        tif.imwrite(self.surface / "mask.tif", mask)
        self.run_strip("flipped")
        a, b = self.get("first"), self.get("flipped")
        np.testing.assert_array_equal(a[:, :, :9], b[:, :, :9])
        np.testing.assert_array_equal(a[::-1, ::-1, -1], b[:, :, -1])
        self.assertTrue(np.isnan(b[:, 4, 12]).all())
        self.assertTrue(np.isfinite(b[:, 4, 8]).all())

    def test_single_piece_compatibility(self):
        ref = d.sample_grid(self.grid, 3)
        for ranges in ([], [[0, 6]]):
            self.meta(ranges)
            actual = d.sample_grid(d.read_grid(self.surface), 3, components=ranges)
            for a, b in zip(ref, actual, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_invalid_ranges_fail_before_output(self):
        for bad in (
            None,
            {},
            True,
            [1, 2],
            [[0, 0]],
            [[0, 2, 5]],
            [[2, 1]],
            [[0, 7]],
            [[-1, 1]],
            [[0, 2], [1, 6]],
            [[1, 2], [1, 2]],
            [[False, 2]],
            [[0, 3.0]],
            [["1", 3]],
        ):
            with self.subTest(components=bad):
                self.meta(bad)
                with self.assertRaisesRegex(ValueError, "component"):
                    self.run_strip("rejected", keys_only=True)
                self.assertFalse((self.root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
