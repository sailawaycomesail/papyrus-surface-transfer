# SPDX-License-Identifier: MIT
"""Small closed-form CT and surface tests, including unavailable samples."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile as tif

import depth_check as d


class GridTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.folder = self.base / "test-private.tifxyz"
        self.folder.mkdir()
        self.dest = self.base / "result"
        y, x = np.indices((4, 5), np.float32)
        self.g = np.stack([x + 0.5, y + 0.25, 2 + x * 0], -1)
        self.save()
        (self.folder / "meta.json").write_text(
            '{"format":"tifxyz","name":"sensitive-test","scale":[0.5,0.5]}'
        )
        z, y, x = np.indices((5, 6, 7), np.uint16)
        self.ct = 100 * z + 10 * y + x
        self.npy = self.base / "volume.npy"
        np.save(self.npy, self.ct)

    def save(self):
        for i, axis in enumerate("xyz"):
            tif.imwrite(self.folder / (axis + ".tif"), self.g[:, :, i])

    def render(self, **kw):
        return d.run(self.folder, self.dest, **kw)

    def test_zyx_xyz_offsets_and_positions(self):
        r = self.render(ct=self.npy, subdivide=2, offsets=[0, 2, -2, 2.01])
        self.assertEqual([i["outside"] for i in r["layers"]], [0, 0, 0, 63])
        self.assertEqual(r["grow_high_xyz"], [0, 0, 1])
        self.assertEqual(r["required_box_xyz"], [[0, 0, 0], [6, 5, 6]])
        data = tif.imread(self.dest / "depth.tif")
        self.assertEqual(data.shape, (4, 7, 9))
        rows, cols = np.indices((7, 9))
        for i, z in enumerate([2, 4, 0]):
            np.testing.assert_array_equal(
                data[i], z * 100 + 10 * (0.25 + rows / 2) + 0.5 + cols / 2
            )
        self.assertTrue(np.isnan(data[3]).all())
        self.assertEqual(tif.imread(self.dest / "valid.tif").sum(), 189)
        self.assertNotIn("sensitive-test", (self.dest / "report.html").read_text())
        self.assertNotIn("test-private", (self.dest / "report.json").read_text())

    def test_low_origin_translate(self):
        self.g += [10, 20, 30]
        self.save()
        r = self.render(ct=self.npy, origin_xyz=[10, 20, 30], offsets=[-2.1, 0])
        self.assertEqual(r["grow_low_xyz"], [0, 0, 1])
        self.assertEqual(r["layers"][0]["first_rc"], [0, 0])
        self.assertEqual(tif.imread(self.dest / "depth.tif")[1, 0, 0], 203.0)

    def test_max_voxel_is_supported(self):
        self.g[:, :, 0] += 1.5
        self.g[:, :, 1] += 1.75
        self.save()
        r = self.render(ct=self.npy, offsets=[2])
        self.assertEqual(r["vertices"]["outside_any"], 0)
        self.assertEqual(r["required_box_xyz"], [[2, 2, 4], [7, 6, 5]])
        self.assertEqual(tif.imread(self.dest / "depth.tif").reshape(-1)[-1], 456)

    def test_all_outside(self):
        r = self.render(ct=self.npy, offsets=[100])
        self.assertEqual(r["vertices"]["outside_any"], 20)
        self.assertNotIn("preview", r)
        self.assertTrue(np.isnan(tif.imread(self.dest / "depth.tif")).all())

    def test_halo_and_window(self):
        self.g[:, :, 2] += self.g[:, :, 0] ** 2
        xyz, n = d.sample_grid(self.g, 3)
        small, m = d.sample_grid(self.g, 3, [1, 1, 2, 3])
        np.testing.assert_array_equal(xyz[3:7, 3:10], small)
        np.testing.assert_array_equal(n[3:7, 3:10], m)
        with self.assertRaises(ValueError):
            self.render(ct=self.npy, window=[-1, 0, 5, 2])

    def test_invalid_control_and_upscaled_mask(self):
        self.g[0, 0, 2] = -1
        self.g[0, 1, 0] = np.inf
        self.g[0, 2, 0] = np.nan
        self.save()
        mask = np.ones((8, 15), np.uint8)
        mask[3, 5] = 0
        tif.imwrite(self.folder / "mask.tif", mask)
        grid = d.read_grid(self.folder)
        self.assertEqual(int(np.isnan(grid[:, :, 0]).sum()), 4)
        self.assertTrue(np.isnan(grid[1, 1]).all())
        r = self.render(shape_zyx=[5, 6, 7], subdivide=2)
        self.assertGreater(r["vertices"]["missing"], 4)
        self.assertTrue((self.dest / "status.tif").exists())
        self.assertFalse((self.dest / "depth.tif").exists())

    def test_missing_tangent(self):
        self.g[1:3, 2] = -1
        self.save()
        r = self.render(shape_zyx=[5, 6, 7])
        self.assertEqual(r["vertices"]["missing"], 2)
        self.assertEqual(r["vertices"]["no_normal"], 2)

    def test_no_usable_normal(self):
        self.g[:, :, 1] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "No usable normals"):
            self.render(ct=self.npy)
        self.assertFalse(self.dest.exists())

    def test_tiff_stack(self):
        f = self.base / "ct.tif"
        tif.imwrite(f, self.ct, photometric="minisblack")
        np.testing.assert_array_equal(d.read_ct(f), self.ct)
        tif.imwrite(f, self.ct.astype("f4"), photometric="minisblack")
        with self.assertRaises(ValueError):
            d.read_ct(f)

    def test_zarr_headers(self):
        f = self.base / "copy.json"
        spec = {
            "shape": [5, 6, 7],
            "zarr_format": 3,
            "node_type": "array",
            "dimension_names": ["z", "y", "x"],
        }
        f.write_text(json.dumps(spec))
        self.assertEqual(d.plan_shape(f), [5, 6, 7])
        spec["dimension_names"] = ["x", "y", "z"]
        f.write_text(json.dumps(spec))
        with self.assertRaises(ValueError):
            d.plan_shape(f)
        f.write_text(
            '{"shape":[5,6,7],"chunks":[2,2,2],"zarr_format":2,"compressor":{"id":"blosc"}}'
        )
        self.assertEqual(self.render(zarray=f)["shape_zyx"], [5, 6, 7])

    def test_raw_chunk_missing_never_zero_fills(self):
        store = self.base / "store"
        store.mkdir()
        (store / ".zarray").write_text(
            '{"shape":[5,6,7],"chunks":[5,6,7],"zarr_format":2,"compressor":null,"order":"C","dtype":"<u2","dimension_separator":"/"}'
        )
        with self.assertRaises(ValueError):
            self.render(ct=store)
        self.assertFalse(self.dest.exists())
        (store / "0/0").mkdir(parents=True)
        (store / "0/0/0").write_bytes(self.ct.astype("<u2").tobytes())
        np.testing.assert_array_equal(d.read_ct(store), self.ct)

    def test_reject_scale_and_oversize(self):
        for kwargs in (
            {"shape_zyx": [1, 5, 7]},
            {"shape_zyx": [True, 6, 7]},
            {"offsets": [np.nan], "ct": self.npy},
            {"offsets": [0, 0], "ct": self.npy},
            {"subdivide": 129, "ct": self.npy},
        ):
            with self.assertRaises(ValueError):
                self.render(**kwargs)
        (self.folder / "meta.json").write_text(
            '{"format":"tifxyz","coordinates":{"scale_factor":0.5}}'
        )
        with self.assertRaises(ValueError):
            self.render(ct=self.npy)
        self.assertFalse(self.dest.exists())

    def test_no_writes_inside_source_or_over_existing(self):
        with self.assertRaises(ValueError):
            d.run(self.folder, self.folder / "output", ct=self.npy)
        self.dest.mkdir()
        with self.assertRaises(ValueError):
            self.render(ct=self.npy)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_untrusted_zip(self):
        f = self.base / "example.zip"
        f.write_bytes(b"unverified")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            d.demo(f, self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
