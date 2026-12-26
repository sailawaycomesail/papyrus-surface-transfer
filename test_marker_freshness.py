# SPDX-License-Identifier: MIT
"""A source or a review can become stale without changing the apparent markers."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import review_points as points
import tifffile


class ReviewFreshness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.mesh, self.vol, self.dest = root / "surface", root / "ct", root / "result"
        self.mesh.mkdir()
        self.vol.mkdir()
        (self.mesh / "meta.json").write_text(
            json.dumps(
                {
                    "format": "tifxyz",
                    "type": "seg",
                    "uuid": "one-surface",
                    "scale": [1, 1],
                    "tiff_dimensions": [3, 3],
                    "coordinates": {"volume_uuid": "scan", "scale_factor": 1.0},
                }
            )
        )
        (self.vol / "meta.json").write_text(
            json.dumps(
                {
                    "format": "zarr",
                    "type": "vol",
                    "uuid": "scan",
                    "slices": 4,
                    "height": 4,
                    "width": 4,
                }
            )
        )
        (self.vol / ".zarray").write_text(
            json.dumps(
                {
                    "zarr_format": 2,
                    "shape": [4, 4, 4],
                    "chunks": [2, 4, 4],
                    "order": "C",
                    "dtype": "|u1",
                    "compressor": None,
                    "filters": None,
                    "fill_value": 0,
                }
            )
        )
        for z in range(2):
            (self.vol / f"{z}.0.0").write_bytes(bytes(range(z * 32, z * 32 + 32)))
        y, x = np.indices((3, 3), dtype=np.float32)
        for axis, values in zip("xyz", (x, y, np.ones_like(y)), strict=True):
            tifffile.imwrite(
                self.mesh / f"{axis}.tif",
                values,
                metadata=None,
                photometric="minisblack",
            )
        self.inputs = self.mesh, self.vol, self.dest

    def make(self, offsets=(-2, 0, 1)):
        points.generate(*self.inputs, offsets=offsets, subdivide=1, allow_missing=True)
        return points.verify(*self.inputs)

    def test_stale_same_uuid(self):
        self.assertEqual(self.make()["issued"], 1)
        path = self.mesh / "z.tif"
        grid = tifffile.imread(path)
        grid[1, 1] += 0.5
        tifffile.imwrite(path, grid, metadata=None, photometric="minisblack")
        with self.assertRaisesRegex(ValueError, "Geometry"):
            points.verify(*self.inputs)

    def test_same_chunk_size_different_data(self):
        self.make()
        block = self.vol / "0.0.0"
        data = bytearray(block.read_bytes())
        data[16] ^= 1
        block.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "blocks"):
            points.verify(*self.inputs)

    def test_missing_and_restored(self):
        path = self.vol / "1.0.0"
        raw = path.read_bytes()
        path.unlink()
        self.assertEqual(self.make()["issued"], 2)
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "availability"):
            points.verify(*self.inputs)

    def test_changed_review_artifacts(self):
        self.make()
        for name in (
            "markers.json",
            "strip/status.tif",
            "strip/depth.tif",
            "strip/chunks.json",
            "focus.html",
        ):
            with self.subTest(name=name):
                path = self.dest / name
                raw = path.read_bytes()
                path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "differs"):
                    points.verify(*self.inputs)
                self.assertEqual(path.read_bytes()[-1], raw[-1] ^ 1)
                path.write_bytes(raw)
        points.verify(*self.inputs)

    def test_markers_in_clean_review(self):
        self.assertEqual(self.make(offsets=[0])["issued"], 0)
        (self.dest / "markers.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected marker"):
            points.verify(*self.inputs)


if __name__ == "__main__":
    unittest.main()
