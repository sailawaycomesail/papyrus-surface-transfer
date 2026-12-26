# SPDX-License-Identifier: MIT
"""Synthetic guard tests for diagnostic VC3D point exports. No scan assets."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import review_points as m
import tifffile


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def update(path, **kw):
    put(path, {**json.loads(path.read_bytes()), **kw})


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.mesh = self.base / "surface"
        self.ct = self.base / "local.zarr"
        self.mesh.mkdir()
        self.ct.mkdir()
        self.dest = self.base / "warnings"
        put(
            self.mesh / "meta.json",
            {
                "type": "seg",
                "format": "tifxyz",
                "uuid": "surface-A",
                "scale": [1, 1],
                "tiff_dimensions": [4, 3],
                "coordinates": {"volume_uuid": "volume-A", "scale_factor": 1.0},
            },
        )
        put(
            self.ct / "meta.json",
            {
                "type": "vol",
                "format": "zarr",
                "uuid": "volume-A",
                "slices": 8,
                "width": 8,
                "height": 8,
            },
        )
        put(self.ct / ".zattrs", {"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
        put(
            self.ct / ".zarray",
            {
                "zarr_format": 2,
                "chunks": [4, 4, 4],
                "shape": [8, 8, 8],
                "order": "C",
                "dtype": "|u1",
                "compressor": None,
                "filters": None,
                "fill_value": 0,
            },
        )
        for k in itertools.product("01", repeat=3):
            (self.ct / ".".join(k)).write_bytes(bytes(range(64)))
        y, x = np.indices((3, 4), dtype=np.float32)
        for name, a in zip("xyz", (x + 1, y + 1, np.full_like(x, 7)), strict=True):
            tifffile.imwrite(
                self.mesh / (name + ".tif"), a, metadata=None, photometric="minisblack"
            )

    def export(self, **kw):
        return m.generate(
            self.mesh,
            self.ct,
            **{"destination": self.dest, "offsets": [0, 1], "subdivide": 1, **kw},
        )

    def test_upper_face_and_adjacent_components(self):
        # All control Z equal the exact last CT center. The +1 layer is outside.
        update(self.mesh / "meta.json", components=[[0, 2], [2, 4]])
        r = self.export()
        self.assertEqual((r["issued"], r["omitted"]), (2, 0))
        self.assertEqual([x["pixels"] for x in r["issues"]], [6, 6])
        self.assertEqual([list(x["strip_rc"]) for x in r["issues"]], [[1, 0], [1, 2]])
        for site in r["issues"]:
            self.assertEqual(site["stored_xyz"][-1], 7)
            self.assertEqual(site["endpoint_xyz"][-1], 8)
            self.assertEqual(site["grow_high_xyz"], [0, 0, 1])

    def test_split_and_interior_window(self):
        update(self.mesh / "meta.json", components=[[0, 2], [2, 4]])
        r = self.export(window=[1, 1, 2, 3], subdivide=3)
        self.assertEqual(r["missing_geometry"], 8)
        self.assertEqual([x["pixels"] for x in r["issues"]], [4, 16])
        self.assertEqual([list(x["strip_rc"]) for x in r["issues"]], [[1, 0], [1, 4]])
        self.assertEqual([x["control_rc"][1] for x in r["issues"]], [1, 1 + 4 / 3])

    def test_no_zero_depth_anchor(self):
        (self.ct / "1.0.0").unlink()
        (self.ct / "1.0.1").unlink()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.dest.exists())
        r = self.export(allow_missing=True)
        self.assertEqual((r["issued"], r["omitted"]), (0, 2))
        self.assertEqual(r["issues"][0]["missing_zyx"], [[1, 0, 0], [1, 0, 1]])
        for item in r["issues"]:
            self.assertIsNone(item["strip_rc"])
            self.assertNotIn("stored_xyz", item)
        self.assertFalse((self.dest / "markers.json").exists())

    def test_missing_exact_neighbor_only(self):
        # X=3 is the last center before the x=4 chunk and has zero weight there.
        (self.ct / "1.0.1").unlink()
        r = self.export(allow_missing=True, offsets=[0])
        self.assertEqual(r["issues"][0]["pixels"], 3)
        self.assertEqual(r["issues"][0]["missing_zyx"], [[1, 0, 1]])
        self.assertEqual(r["omitted"], 1)
        self.assertEqual(r["issued"], 0)

    def test_disallow_conflicting_axes(self):
        update(self.ct / ".zattrs", _ARRAY_DIMENSIONS=["x", "y", "z"])
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.dest.exists())

    def test_no_writes_inside_either_source(self):
        for source in (self.ct, self.mesh):
            with self.assertRaises(ValueError):
                self.export(destination=source / "result")
            self.assertFalse((source / "result").exists())

    def test_changed_export_mid_run(self):
        original = m.d.run

        def modify(*args, **kwargs):
            report = original(*args, **kwargs)
            update(self.mesh / "meta.json", uuid="another")
            return report

        with (
            patch.object(m.d, "run", side_effect=modify),
            self.assertRaises(ValueError),
        ):
            self.export()
        self.assertFalse(self.dest.exists())

    def test_clean_issues(self):
        r = self.export(offsets=[0, -1])
        self.assertEqual(r["issues"], [])
        self.assertFalse((self.dest / "markers.json").exists())

    def test_existing_directory_and_alias(self):
        self.dest.mkdir()
        (self.dest / "prior").write_bytes(b"prior")
        with self.assertRaises(ValueError):
            self.export()
        self.assertEqual((self.dest / "prior").read_bytes(), b"prior")
        try:
            (self.base / "alias").symlink_to(self.mesh, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("No symlinks on this platform")
        with self.assertRaises(ValueError):
            self.export(destination=self.base / "alias" / "result")
        self.assertFalse((self.mesh / "result").exists())


if __name__ == "__main__":
    unittest.main()
