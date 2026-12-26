"""Offline PHerc0500P2 calibration, orientation and TIFXYZ package checks."""

import json
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile

import p2_grid as p

READER = os.environ.get("PITCH_VILLA_BINARY")
ARCHIVE = p.ROOT / "grids.zip"


def setup_transform(directory):
    folder = directory / p.transform_name("mid", "fine")
    (folder / "fit").mkdir(parents=True)
    pair = {
        "pair": f"{p.SAMPLE}-{p.MID}-to-{p.FINE}",
        "moving": {"url": p.VOLUMES["mid"], "voxel_um": p.PITCH["mid"]},
        "fixed": {"url": p.VOLUMES["fine"], "voxel_um": p.PITCH["fine"]},
    }

    def displacement(translation):
        return {
            "centre": [0, 0, 0],
            "scale": 1,
            "control_points": np.eye(4, 3).tolist(),
            "weights": np.zeros((4, 3)).tolist(),
            "affine": [translation, [0] * 3, [0] * 3, [0] * 3],
        }

    transform = {
        "fixed_volume": p.VOLUMES["fine"],
        "schema_version": "1.3.0",
        "transformation_matrix": [[2, 0, 0, 4], [0, 2, 0, 2], [0, 0, 2, 8]],
        "deformation": {
            "kernel": "-r",
            "model": "thin-plate-spline",
            **displacement([1, 2, 3]),
            "inverse": displacement([-0.5, -1, -1.5]),
        },
    }
    (folder / "pair.json").write_text(json.dumps(pair))
    (folder / "fit/transform.json").write_text(json.dumps(transform))
    return folder


def unpack():
    with ZipFile(ARCHIVE) as z:
        return {
            k: np.dstack(
                [
                    tifffile.imread(BytesIO(z.read(f"{p.grid_name(k)}/{axis}.tif")))
                    for axis in "xyz"
                ]
            )
            for k in ("mid", "coarse")
        }


class TransformTests(TestCase):
    def test_forward_inverse_and_sentinel(self):
        with TemporaryDirectory() as d:
            folder = setup_transform(Path(d))
            warp = p.Calibration(Path(d), "mid", "fine")
            raw = np.array([[[1, 2, 3], [-1, -1, -1], [2, 3, 4]]], dtype="f4")
            mapped = p.transfer(raw, warp, (20, 20, 20))
            np.testing.assert_array_equal(
                mapped, [[[7, 8, 17], [-1, -1, -1], [9, 10, 19]]]
            )
            self.assertEqual(mapped.dtype, np.float32)
            np.testing.assert_array_equal(
                p.transfer(mapped, warp.inverse, (20, 20, 20)), raw
            )
            pair = json.loads((folder / "pair.json").read_bytes())
            pair["fixed"], pair["moving"] = pair["moving"], pair["fixed"]
            (folder / "pair.json").write_text(json.dumps(pair))
            with self.assertRaisesRegex(ValueError, "Unexpected volume"):
                p.Calibration(Path(d), "mid", "fine")

    def test_nonfinite_partial_and_edge(self):
        for bad in ((1, -1, 5), (-1, 1, 2), (0, 0, -3), (0, np.inf, 3), (np.nan, 0, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                p.present(np.array([[bad]]))
        g = np.array([[[2, 4, 8]]], dtype="<f4")
        with self.assertRaisesRegex(ValueError, "Outside target"):
            p.transfer(g, lambda x: x, (8, 5, 3))
        with self.assertRaisesRegex(ValueError, "Outside target"):
            p.transfer(g, lambda _: np.array([[3 - 1e-10, 4, 8]]), (9, 5, 3))
        np.testing.assert_array_equal(p.transfer(g, lambda x: x, (9, 5, 3)), g)

    def test_rotation_must_use_target_frame(self):
        g = np.array([[[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]]], dtype="<f4")
        linear = np.diag([-1, 1, -1])
        target = g @ linear.T + 3
        self.assertEqual(p.orientation(g, target, np.eye(3))["nonpositive"], 1)
        self.assertEqual(p.orientation(g, target, linear)["minimum_cosine"], 1)
        with self.assertRaises(ValueError):
            p.orientation(g, target, np.diag([-1, 1, 1]))
        target[0, 1] = -1
        with self.assertRaisesRegex(ValueError, "Different masks"):
            p.orientation(g, target, linear)

    def test_no_implicit_fetch(self):
        with TemporaryDirectory() as d, patch.object(p.requests, "get") as get:
            with self.assertRaises(FileNotFoundError):
                p.inputs(d)
            get.assert_not_called()
            key = next(iter(p.pins()))
            path = Path(d) / key
            path.parent.mkdir(parents=True)
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Changed geometry"):
                p.inputs(d, fetch=True)
            get.assert_not_called()


class ReleaseTests(TestCase):
    def test_source_scope(self):
        names = set()
        for k in ("fine", "mid", "coarse"):
            for t2 in (False, True) if k != "mid" else (False,):
                names.update(
                    p.mesh_name(k, t2) + "/" + m
                    for m in ("meta.json", "x.tif", "y.tif", "z.tif")
                )
        for a, b in [("mid", "fine"), ("fine", "coarse")]:
            names.update(
                p.transform_name(a, b) + "/" + m
                for m in ("pair.json", "fit/transform.json")
            )
        self.assertEqual(set(p.pins()), names)
        self.assertEqual(len(names), 24)

    def test_archive_and_coordinates(self):
        receipt = json.loads((p.ROOT / "grids.json").read_bytes())
        self.assertEqual(
            receipt["archive_sha256"], sha256(ARCHIVE.read_bytes()).hexdigest()
        )
        self.assertEqual(receipt["archive_bytes"], ARCHIVE.stat().st_size)
        grids = unpack()
        self.assertEqual(p.verify_archive(ARCHIVE, grids, receipt["geometry"]), {})
        np.testing.assert_array_equal(
            p.present(grids["mid"]), p.present(grids["coarse"])
        )
        for name, grid in grids.items():
            self.assertEqual(grid.shape, (1238, 694, 3))
            self.assertEqual(grid.dtype, np.float32)
            self.assertEqual(p.digest(grid), p.GRID_HASHES[name])
            ok = p.present(grid)
            self.assertEqual(int(ok.sum()), 572070)
            self.assertEqual(int(p.cells_of(ok).sum()), 570020)
            self.assertTrue(p.inside(grid[ok], p.SHAPES[name]).all())
        with TemporaryDirectory() as d:
            damaged = Path(d) / "extra.zip"
            with ZipFile(damaged, "x") as z:
                z.writestr("../unwanted", b"bad")
            with self.assertRaisesRegex(ValueError, "Unexpected ZIP"):
                p.verify_archive(damaged, grids, receipt["geometry"])

    @skipUnless(READER, "Set PITCH_VILLA_BINARY for native TIFXYZ readback")
    def test_native(self):
        receipt = json.loads((p.ROOT / "grids.json").read_bytes())
        expected = json.loads((p.ROOT / "grid_villa.json").read_bytes())
        self.assertEqual(
            p.verify_archive(ARCHIVE, unpack(), receipt["geometry"], READER), expected
        )
