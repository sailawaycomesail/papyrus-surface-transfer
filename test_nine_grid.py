"""Synthetic geometry and shipped archive checks, without scan or layer I/O."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

import nine_grid as ng
from mesh import load_grid, valid_mask

BINARY = os.environ.get("PITCH_VILLA_BINARY")


def source():
    def residual(shift):
        return {
            "centre": [0] * 3,
            "scale": 1.0,
            "control_points": np.eye(4, 3).tolist(),
            "weights": np.zeros((4, 3)).tolist(),
            "affine": [shift, *([[0] * 3] * 3)],
        }

    return {
        "schema_version": "1.3.0",
        "fixed_volume": ng.FIXED,
        "transformation_matrix": [[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 2, 3]],
        "deformation": {
            **residual([2, 1, 0]),
            "model": "thin-plate-spline",
            "kernel": "-r",
            "inverse": residual([-1, -0.5, 0]),
        },
    }


class GridTests(TestCase):
    def test_forward_and_separate_inverse(self):
        transform = ng.NineRevision2(source())
        points = np.array([[[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]])
        expected = points * 2 + 3
        np.testing.assert_array_equal(transform(points), expected)
        np.testing.assert_array_equal(transform.inverse(expected), points)
        with self.assertRaises(ValueError):
            transform(np.full((1, 3), -1))
        raw = source()
        raw["transformation_matrix"][0][0] = -2
        with self.assertRaisesRegex(ValueError, "Reversed"):
            ng.NineRevision2(raw)
        with self.assertRaises(ValueError):
            ng.NineRevision2({**source(), "fixed_volume": ng.MOVING})

    def test_holes_nonfinite_and_rounded_outer_bound(self):
        a = np.array(
            [
                [[1, 2, 3], [-1, -1, -1], [2, 3, 4], [3, 4, 5]],
                [[1, 2, 3], [2, 3, 4], [3, 4, 5], [1, 2, 3]],
            ],
            dtype="f4",
        )
        original = a.copy()
        f = Mock(
            return_value=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [9.99, 7.99, 5.99],
                    [10, 2, 3],
                    [1, np.inf, 2],
                    [-0.01, 0, 0],
                    [10 - 1e-8, 1, 1],
                    [1, 7, 5],
                ]
            )
        )
        q = ng.move(a, f, [6, 8, 10])
        np.testing.assert_array_equal(f.call_args.args[0], a[valid_mask(a)])
        np.testing.assert_array_equal(a, original)
        self.assertEqual(q.dtype, np.float32)
        np.testing.assert_array_equal(valid_mask(q), [[1, 0, 1, 0], [0, 0, 0, 1]])
        self.assertTrue((q[~valid_mask(q)] == -1).all())

    def test_signed_cell_orientation(self):
        i, j = np.indices((8, 11))
        p = np.stack([i, j, i * 0 + 1], axis=-1).astype(float)
        p[0, 0] = -1
        same = ng.orientation(p, p)
        self.assertEqual(same["cells"], 69)
        self.assertEqual(same["nonpositive"], 0)
        self.assertEqual(ng.orientation(p, p[..., [1, 0, 2]])["nonpositive"], 69)

    def test_axial_uses_training_only(self):
        pts = [
            {"old_xyz": [2, 4, z], "new_xyz": [4, 3, 2 * z + 3], "used_for_fit": True}
            for z in [1, 2, 5]
        ]
        pts.append(
            {"old_xyz": [3, 2, 1], "new_xyz": [0, 100, 200], "used_for_fit": False}
        )
        f = ng._axial({"points": pts})
        np.testing.assert_allclose(f(np.array([[4, 3, 6]])), [[6, 2, 15]])

    def test_missing_cache_never_fetches(self):
        with (
            TemporaryDirectory() as path,
            patch.object(ng.ct, "CACHE", Path(path)),
            patch.object(ng.ct, "fetch") as fetch,
        ):
            with self.assertRaises(FileNotFoundError):
                ng.grids()
            fetch.assert_not_called()

    def unpack(self, root):
        data = json.loads((ng.ROOT / "geometry.json").read_bytes())
        path = ng.ROOT / "grid.zip"
        self.assertEqual(
            sha256(path.read_bytes()).hexdigest(), data["archive"]["sha256"]
        )
        dest = Path(root) / ng.GRID_NAME
        dest.mkdir()
        with ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            self.assertEqual(set(z.namelist()), {*manifest["sha256"], "manifest.json"})
            for key, h in manifest["sha256"].items():
                self.assertEqual(sha256(z.read(key)).hexdigest(), h)
            for name in ng.FILES:
                (dest / name).write_bytes(z.read(ng.GRID_NAME + "/" + name))
        grid, m = load_grid(dest)
        self.assertEqual(m["scale"], [0.2, 0.2])
        self.assertEqual(m["uuid"], dest.stem)
        self.assertEqual(m["bbox"], data["bbox"])
        self.assertEqual(ng.digest(grid), data["xyz_sha256"]["smooth"])
        self.assertEqual(grid.shape, (*ng.SHAPE, 3))
        self.assertEqual(int(valid_mask(grid).sum()), data["valid"])
        self.assertTrue((grid[~valid_mask(grid)] == -1).all())
        return dest, grid, data

    def test_shipped_archive(self):
        with TemporaryDirectory() as path:
            self.unpack(path)

    @skipUnless(BINARY, "Set PITCH_VILLA_BINARY to check native interpolation")
    def test_native_read_and_phase(self):
        with TemporaryDirectory() as path:
            dst, grid, data = self.unpack(path)
            self.assertEqual(ng.native(BINARY, dst, grid), data["native"])
