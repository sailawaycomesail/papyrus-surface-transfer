"""Signed-coordinate PHerc0841 checks using synthetic data and the grid archive."""

import json
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import tifffile

import eight_grid as eg
from mesh import load_grid

BINARY = os.environ.get("PITCH_VILLA_BINARY")


def calibration():
    def residual(offset):
        return {
            "centre": [0] * 3,
            "scale": 1,
            "control_points": np.eye(4, 3).tolist(),
            "weights": np.zeros((4, 3)).tolist(),
            "affine": [offset, *([[0] * 3] * 3)],
        }

    return {
        "schema_version": "1.3.0",
        "fixed_volume": eg.FIXED,
        "transformation_matrix": [[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 2, 33]],
        "deformation": {
            **residual([2, 1, 0]),
            "model": "thin-plate-spline",
            "kernel": "-r",
            "inverse": residual([-1, -0.5, 0]),
        },
    }


class TransferTests(TestCase):
    def test_signed_geometry_and_fine_access_are_separate(self):
        warp = eg.EightRevision2(calibration())
        raw = np.array([[[4, 5, -3], [-1, -1, -1], [5, 7, -1], [4, 5, 9]]], dtype="f4")
        copy = raw.copy()
        safe = eg.source_safe(raw, [10, 10, 10])
        np.testing.assert_array_equal(eg.present(safe), [[0, 0, 0, 1]])
        np.testing.assert_array_equal(safe[~eg.present(safe)], -1)
        q = eg.transfer(raw, warp, [100, 100, 100])
        self.assertEqual(q.dtype, np.float32)
        np.testing.assert_array_equal(raw, copy)
        np.testing.assert_array_equal(
            q, [[[11, 13, 27], [-1, -1, -1], [13, 17, 31], [11, 13, 51]]]
        )
        np.testing.assert_array_equal(eg.present(q), eg.present(raw))
        np.testing.assert_array_equal(
            warp.inverse(q[eg.present(q)]), raw[eg.present(raw)]
        )
        with self.assertRaises(ValueError):
            warp.inverse(raw[eg.present(raw)])
        with self.assertRaises(ValueError):
            warp(np.array([[-1, -1, -1]]))

    def test_fine_extent_excludes_positive_upper_edges_without_clamping(self):
        a = np.array([[[2, 3, 4], [3, 3, 4], [2, 4, 4], [2, 3, 5]]], dtype="f4")
        b = eg.source_safe(a, [5, 4, 3])
        np.testing.assert_array_equal(eg.present(b), [[1, 0, 0, 0]])
        np.testing.assert_array_equal(b[0, 0], a[0, 0])

    def test_wrong_direction_and_corruption(self):
        raw = calibration()
        for changes in [{"fixed_volume": eg.MOVING}, {"schema_version": "1.2.0"}]:
            with self.assertRaises(ValueError):
                eg.EightRevision2({**raw, **changes})
        raw["transformation_matrix"][0][0] = -2
        with self.assertRaisesRegex(ValueError, "Reversed"):
            eg.EightRevision2(raw)
        for point in ([-1, 2, 3], [1, -1, 2], [1, 2, np.nan], [np.inf, 3, 0]):
            with self.assertRaises(ValueError):
                eg.present(np.array([[point]]))

    def test_donor_bounds_include_float32_rounding(self):
        g = np.array([[[-1, -1, -1], [3, 4, -2]]], dtype="f4")
        for p in (
            (0, 0, 7),
            (0, 9, 0),
            (11, 0, 0),
            (11 - 1e-8, 1, 0),
            (-1e-8, 0, 1),
            (np.nan, 0, 1),
        ):
            warp = Mock(return_value=np.array([p]))
            with self.assertRaisesRegex(ValueError, "Outside donor"):
                eg.transfer(g, warp, [7, 9, 11])
            np.testing.assert_array_equal(warp.call_args.args[0], [[3, 4, -2]])

    def test_cell_center_orientation_across_batch_edges_and_negative_z(self):
        y, x = np.indices((70, 11))
        p = np.stack([x, y, x - 8], axis=-1).astype(float)
        p[0, 0] = -1
        same = eg.orientation(p, p)
        self.assertEqual(same["cells"], 689)
        self.assertEqual(same["nonpositive"], 0)
        self.assertEqual(eg.orientation(p, p[..., [1, 0, 2]])["nonpositive"], 689)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            eg.orientation(p, np.ones_like(p))

    def test_fail_closed_without_cache_or_with_changed_file(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(eg.ct, "CACHE", Path(tmp)),
            patch.object(eg.ct, "fetch") as fetch,
        ):
            with self.assertRaises(FileNotFoundError):
                eg.grids()
            path = Path(tmp) / next(iter(eg.pins()))
            path.parent.mkdir(parents=True)
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                eg.fine_grids()
            fetch.assert_not_called()


class ArchiveTests(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.data = json.loads((eg.ROOT / "geometry.json").read_bytes())
        self.z = self.enterContext(ZipFile(eg.ROOT / "grids.zip"))

    def grid(self, s):
        rec = self.data["segments"][s]
        dst = self.base / eg.grid_name(s)
        dst.mkdir()
        for k in eg.FILES:
            (dst / k).write_bytes(self.z.read(dst.name + "/" + k))
        xyz, meta = load_grid(dst)
        self.assertEqual(meta["uuid"], dst.stem)
        self.assertEqual(meta["scale"], [0.2, 0.2])
        self.assertEqual(meta["bbox"], rec["bbox"])
        self.assertEqual(xyz.shape, (*eg.SHAPES[s], 3))
        self.assertEqual(eg.digest(xyz), eg.TARGETS[s])
        return dst, xyz

    def test_members_credits_and_no_private_sources(self):
        data = (eg.ROOT / "grids.zip").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), self.data["archive"]["sha256"])
        self.assertEqual(len(data), self.data["archive"]["bytes"])
        manifest = json.loads(self.z.read("manifest.json"))
        self.assertEqual(manifest["sources"], eg.pins())
        self.assertEqual(
            manifest["geometry"],
            {k: v for k, v in self.data.items() if k not in ("native", "archive")},
        )
        files = {"README.txt", "DATA.md"}
        for s in eg.SEGMENTS:
            files.update(eg.grid_name(s) + "/" + f for f in eg.FILES)
            files.add(f"flags/{s}-outside-fine.tif")
        self.assertEqual(set(manifest["sha256"]), files)
        self.assertFalse(self.z.comment)
        self.assertEqual(self.z.namelist(), sorted([*files, "manifest.json"]))
        self.assertTrue(
            all(
                not x.is_dir() and not x.extra and not x.comment
                for x in self.z.infolist()
            )
        )
        self.assertEqual(self.z.read("DATA.md"), (eg.HERE / "DATA.md").read_bytes())
        for k, v in manifest["sha256"].items():
            self.assertEqual(sha256(self.z.read(k)).hexdigest(), v)

    def test_all_holes_and_extrapolation_flags(self):
        totals = np.zeros(3, dtype=int)
        for s in eg.SEGMENTS:
            rec = self.data["segments"][s]
            _, xyz = self.grid(s)
            ok = eg.present(xyz)
            self.assertTrue(eg.inside(xyz[ok], eg.DONOR_ZYX).all())
            self.assertEqual(
                sha256((~ok).tobytes()).hexdigest(), rec["hole_mask_sha256"]
            )
            flags = tifffile.imread(BytesIO(self.z.read(rec["outside_fine_file"])))
            self.assertEqual(flags.shape, ok.shape)
            self.assertEqual(flags.dtype, np.uint8)
            self.assertTrue(np.isin(flags, [0, 255]).all())
            self.assertFalse(flags[~ok].any())
            totals += [ok.sum(), (~ok).sum(), np.count_nonzero(flags)]
            self.assertEqual(np.count_nonzero(flags), rec["outside_fine"])
        np.testing.assert_array_equal(totals, [1629581, 665858, 14020])

    @skipUnless(BINARY, "Set PITCH_VILLA_BINARY for native readback")
    def test_native_donor_vertices_holes_and_phases(self):
        for s in eg.SEGMENTS:
            dst, xyz = self.grid(s)
            expected = self.data["native"][s].copy()
            expected.pop("fine_excluded_negative_z")
            self.assertEqual(eg.native(BINARY, dst, xyz), expected)
