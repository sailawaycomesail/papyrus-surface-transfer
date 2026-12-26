# SPDX-License-Identifier: MIT
"""Release regressions on a real project. All mutations use temporary copies."""

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
import tifffile

from field_project import roster, source
from field_return import (
    apply,
    check_faces,
    load_field,
    read_grid,
    read_store,
    return_edit,
    volume,
)
from project_check import BASE, members


class Field(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        members(BASE / "PHerc0211-field.zip", cls.root)
        cls.spec, cls.parent, _, cls.ref = load_field(cls.root)
        cls.sample, cls.meta = read_grid(cls.root / "example-edit.tifxyz", [9, 9])

    def run_edit(self, data, **kwargs):
        return apply(self.spec, self.parent, self.ref, data, self.meta, **kwargs)

    def test_published_grid(self):
        s = "PHerc0211"
        seg, center = roster()[s]
        info, grid, local, origin, shape = source(s, seg, center, 4)
        self.assertEqual(info["target"], self.spec["target"])
        self.assertEqual(shape.tolist(), self.spec["shape_zyx"])
        self.assertEqual(origin.tolist(), self.spec["origin_xyz"])
        np.testing.assert_array_equal(grid, self.parent)
        np.testing.assert_array_equal(local, self.ref)

    def test_small_patch_required(self):
        for n in (0, 1, 13, 20):
            with self.assertRaises(ValueError):
                source("PHerc0211", self.spec["segment"], None, n)

    def test_blocked_center(self):
        with self.assertRaises(ValueError):
            source("PHerc0211", self.spec["segment"], [0, 0], 4)

    def test_store_is_current(self):
        points, meta = read_store(self.root / "surfaces.vcobj", self.spec)
        np.testing.assert_array_equal(points, self.ref)
        result, d = apply(self.spec, self.parent, self.ref, points, meta)
        self.assertEqual(d["changed"], 0)
        self.assertEqual(result.tobytes(), self.parent.tobytes())

    def test_single_change(self):
        after, d = self.run_edit(self.sample)
        expected = self.parent.copy()
        expected[42, 149, 2] += 0.5
        self.assertEqual(after.tobytes(), expected.tobytes())
        self.assertEqual(d["edits"][0]["parent_rc"], [42, 149])
        self.assertEqual(d["max_rounding_error_voxels"], 0.0)

    def test_brush_touches_ring(self):
        a, meta = read_grid(self.root / "brush.tifxyz", [9, 9])
        with self.assertRaisesRegex(ValueError, "outer controls"):
            self.run_edit(a)
        after, d = apply(self.spec, self.parent, self.ref, a, meta, include_rim=True)
        self.assertTrue(d["boundary_moved"])
        self.assertEqual(d["changed"], 81)
        self.assertLess(d["max_rounding_error_voxels"], 0.001)
        self.assertTrue(np.array_equal(after[:38], self.parent[:38]))
        self.assertTrue(np.array_equal(after[47:], self.parent[47:]))
        self.assertTrue(np.array_equal(after[:, :145], self.parent[:, :145]))
        self.assertTrue(np.array_equal(after[:, 154:], self.parent[:, 154:]))

    def test_unsupported_neighbor(self):
        a, meta = read_grid(self.root / "brush.tifxyz", [9, 9])
        bad = self.parent.copy()
        bad[37, 144] = -1
        with self.assertRaisesRegex(ValueError, "outer neighbors"):
            apply(self.spec, bad, self.ref, a, meta, include_rim=True)

    def test_resists_unsuitable_export(self):
        for changes in (
            {"scale": [0.025, 0.025]},
            {"uuid": "other"},
            {"name": "rotated"},
            {"coordinates": {"scale_factor": 1.0, "volume_uuid": "full"}},
            {"tiff_dimensions": [12, 19]},
            {"origin": [0, 0]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                apply(
                    self.spec,
                    self.parent,
                    self.ref,
                    self.sample,
                    {**self.meta, **changes},
                )

    def test_bad_control(self):
        for v in (-1, np.nan, np.inf, 50000):
            bad = self.sample.copy()
            bad[2, 2, 0] = v
            with self.subTest(v=v), self.assertRaises(ValueError):
                self.run_edit(bad)

    def test_over_limit(self):
        bad = self.ref.copy()
        bad[4, 4, 2] += 4.125
        with self.assertRaisesRegex(ValueError, "four voxels"):
            self.run_edit(bad)

    def test_invisible_shift(self):
        bad = self.ref.copy()
        bad[4, 4, 2] = np.nextafter(bad[4, 4, 2], np.float32(0))
        with self.assertRaisesRegex(ValueError, "precision"):
            self.run_edit(bad)

    def test_flips_and_collapses(self):
        grid = np.moveaxis(np.indices((2, 2, 1)), 0, -1)[:, :, 0].astype("f4")
        for a in (grid[::-1], grid * 0, grid.transpose(1, 0, 2)):
            with self.assertRaises(ValueError):
                check_faces(grid, a)

    def test_grid_must_match(self):
        for key in ("local", "parent"):
            with TemporaryDirectory() as t:
                path = Path(t)
                shutil.copyfile(self.root / "field.json", path / "field.json")
                for role in ("parent.tifxyz", "local.tifxyz"):
                    shutil.copytree(self.root / role, path / role)
                with (path / (key + ".tifxyz") / "x.tif").open("ab") as f:
                    f.write(b"changed")
                with self.assertRaisesRegex(ValueError, "reference grid"):
                    load_field(path)

    def test_changed_ct(self):
        with TemporaryDirectory() as t:
            path = Path(t)
            z = path / "ct.zarr"
            shutil.copytree(self.root / "ct.zarr", z)
            chunk = z / "0.0.0"
            with chunk.open("rb+") as f:
                b = f.read(1)
                f.seek(0)
                f.write(bytes([b[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "CT differs"):
                volume(path, self.spec)

    def test_store_with_pending_journal(self):
        with TemporaryDirectory() as t:
            path = Path(t) / "test.vcobj"
            shutil.copyfile(self.root / "surfaces.vcobj", path)
            for suffix in ("-wal", "-journal", "-owner"):
                side = Path(str(path) + suffix)
                side.write_bytes(b"open")
                with self.assertRaisesRegex(ValueError, "Close VC3D"):
                    read_store(path, self.spec)
                side.unlink()

    def test_inconsistent_summary(self):
        path = self.root / "surfaces.vcobj"
        for key in ("local_shape_rc", "scale"):
            for axis in (0, 1):
                with self.subTest(key=key, axis=axis):
                    changed = list(self.spec[key])
                    changed[axis] += 1
                    with self.assertRaisesRegex(ValueError, "summary dimensions"):
                        read_store(path, {**self.spec, key: changed})

    def test_wrong_point_tile(self):
        with TemporaryDirectory() as t:
            path = Path(t) / "test.vcobj"
            shutil.copyfile(self.root / "surfaces.vcobj", path)
            db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                data = db.execute("SELECT data FROM geometry_chunks").fetchone()[0]
            finally:
                db.close()
            # Simulate a bad file copy. Only change the temporary file.
            raw = bytearray(path.read_bytes())
            self.assertEqual(raw.count(data), 1)
            raw[raw.index(data) + 24] ^= 1
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_store(path, self.spec)

    def test_bad_export_layout(self):
        with TemporaryDirectory() as t:
            f = Path(t) / "copy.tifxyz"
            shutil.copytree(self.root / "example-edit.tifxyz", f)
            tifffile.imwrite(f / "x.tif", self.sample[:8, :, 0])
            with self.assertRaises(ValueError):
                read_grid(f, [9, 9])

    def test_output_new_directory(self):
        with TemporaryDirectory() as t:
            path = Path(t) / "out"
            original = self.parent.copy()
            return_edit(self.root, self.root / "example-edit.tifxyz", path)
            new, _ = read_grid(next(path.glob("*.tifxyz")), list(original.shape[:2]))
            self.assertEqual(float(new[42, 149, 2] - original[42, 149, 2]), 0.5)
            with self.assertRaises(ValueError):
                return_edit(self.root, self.root / "example-edit.tifxyz", path)
            self.assertTrue(np.array_equal(load_field(self.root)[1], original))


if __name__ == "__main__":
    unittest.main()
