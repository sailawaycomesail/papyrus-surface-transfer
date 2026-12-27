# SPDX-License-Identifier: MIT
"""Offline checks of the unverified, user-data path and its file boundaries."""

import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bounded_ct as bc
import bounded_edit as be
import bounded_render as br
import numpy as np
import range_recovery as rr

import bounded_local as bl


def plane(origin=(0, 0, 0), z=29.25):
    y, x = np.indices((65, 65), dtype=np.float64)
    return np.stack([3 + x / 2, 9 + y / 2, z + 0 * y], axis=-1) + origin[::-1]


class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        z, y, x = np.indices((64, 64, 64))
        cls.data = ((2 * z + 3 * y + x) % 256).astype(np.uint8)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.ct = self.root / "ct.npy"
        self.xyz = self.root / "xyz.npy"
        self.out = self.root / "result.npz"
        self.viewer = self.root / "view.html"

    def args(self, data, xyz, origin=(0, 0, 0)):
        np.save(self.ct, data, allow_pickle=False)
        np.save(self.xyz, xyz, allow_pickle=False)
        return [
            "--ct",
            str(self.ct),
            "--xyz",
            str(self.xyz),
            "--origin-zyx",
            *map(str, origin),
            "--out",
            str(self.out),
        ]

    def failed(self, args):
        error = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(error):
            bl.main(args)
        return error.getvalue()

    def test_real_round_trip_without_using_trusted_paths(self):
        cube = bc.fixture()
        baseline = br.render(cube)
        expected = be.replay(be.EXAMPLE)
        ct = np.frombuffer(cube.data, dtype=np.uint8).reshape((64,) * 3)
        args = self.args(ct, baseline["xyz"], cube.origin_zyx)
        with (
            patch.object(bc, "cases", side_effect=AssertionError),
            patch.object(br, "surface", side_effect=AssertionError),
            patch.object(rr, "read_range", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            bl.main([*args, "--brush", "32", "32", "1", "12"])
            with np.load(self.out, allow_pickle=False) as got:
                for k in ("xyz", "normals", "image", "valid"):
                    np.testing.assert_array_equal(got["original_" + k], baseline[k])
                    np.testing.assert_array_equal(got[k], expected[k])
                np.testing.assert_array_equal(got["origin_zyx"], cube.origin_zyx)
                np.testing.assert_array_equal(got["offsets"], np.arange(-4, 5))
                self.assertFalse(got["authenticated"])
                self.assertIn("Unverified", got["source"].item())
                self.assertNotIn("key", got.files)
                self.assertEqual(got["input_ct_sha256"].item(), cube.sha256)
                np.save(self.xyz, got["xyz"], allow_pickle=False)
            # A researcher's saved edit can be the next input grid, without a brush.
            out = self.root / "next.npz"
            bl.main([*args[:-1], str(out)])
            with np.load(out, allow_pickle=False) as got:
                self.assertFalse(got["edited"])
                for k in ("image", "valid", "xyz", "normals"):
                    np.testing.assert_array_equal(got["original_" + k], expected[k])
                    np.testing.assert_array_equal(got[k], expected[k])

    def test_translation_and_orientation(self):
        base = bl.render(self.data, plane(), (0, 0, 0))
        self.assertTrue(base["valid"].all())
        np.testing.assert_array_equal(base["normals"][32, 32], [0, 0, 1])
        np.testing.assert_array_equal(
            base["image"][:, 32, 32], 152.5 + 2 * np.arange(-4, 5)
        )
        for origin in [(499, 1031, 2194), (999937,) * 3]:
            original = plane(origin)
            result = bl.render(self.data, original, origin, (32, 32, 1.5, 12))
            np.testing.assert_array_equal(result["original_image"], base["image"])
            np.testing.assert_array_equal(result["original_valid"], base["valid"])
            self.assertEqual(result["image"][4, 32, 32], 155.5)
            np.testing.assert_array_equal(original, plane(origin))

    def test_zeros_are_observations_and_incomplete_footprints_are_not(self):
        for z, active in [(0, [4, 5, 6, 7, 8]), (63, [0, 1, 2, 3])]:
            got = bl.render(np.zeros_like(self.data), plane(z=z), (0, 0, 0))
            keep = got["valid"]
            np.testing.assert_array_equal(np.flatnonzero(keep[:, 32, 32]), active)
            self.assertTrue((got["image"][keep] == 0).all())
            self.assertTrue(np.isnan(got["image"][~keep]).all())

    def test_holes_and_degenerate_geometry(self):
        for sentinel in [-1, np.nan, np.inf]:
            xyz = plane()
            xyz[32, 32, 1] = sentinel
            result = bl.render(self.data, xyz, (0, 0, 0))
            self.assertFalse(result["valid"][:, 32, 31:34].any())
            self.assertFalse(result["valid"][:, 31:34, 32].any())
            self.assertTrue(result["valid"][:, 31, 31].all())
            with self.assertRaises(rr.Refused):
                bl.render(self.data, xyz, (0, 0, 0), (32, 32, 1, 12))
        for xyz in [
            np.zeros_like(plane()),
            plane() + 1000,
            np.full_like(plane(), np.nan),
        ]:
            got = bl.render(self.data, xyz, (0, 0, 0))
            self.assertFalse(got["valid"].any())
            self.assertTrue(np.isnan(got["image"]).all())
            args = self.args(self.data, xyz)
            error = self.failed([*args, "--viewer", str(self.viewer)])
            self.assertIn("No supported samples on the input", error)
            self.assertFalse(self.out.exists() or self.viewer.exists())

    def test_brush_with_no_remaining_support(self):
        xyz = plane(z=66.5)
        grid = np.full_like(xyz, np.nan)
        grid[31:34, 31:34] = xyz[31:34, 31:34]
        args = self.args(self.data, grid)
        error = self.failed([*args, "--brush", "32", "32", "4", "12"])
        self.assertIn("No supported samples on the edited", error)
        self.assertFalse(self.out.exists())

    def test_refuse_wrong_axes_types_and_origins(self):
        for origin in [
            (0, 0),
            (0, 0, 0, 0),
            (True, 0, 0),
            (0.0, 0, 0),
            (-1, 0, 0),
            (0, 0, 999938),
        ]:
            with self.assertRaises(rr.Refused):
                bl.render(self.data, plane(), origin)
        for data, xyz in [
            (self.data[:-1], plane()),
            (self.data.astype(np.int8), plane()),
            (self.data, plane()[:64]),
            (self.data, plane().astype(complex)),
            (self.data, plane().astype(object)),
            (self.data, plane() + 1_000_000),
        ]:
            with self.assertRaises(rr.Refused):
                bl.render(data, xyz, (0, 0, 0))
        for brush in [
            (32, 32, 0.25, 12),
            (32, 32, 1),
            (-1, 32, 1, 12),
            (32, 32, 1, 100),
        ]:
            with self.assertRaises(rr.Refused):
                bl.render(self.data, plane(), (0, 0, 0), brush)

    def test_numeric_npy_versions_and_column_major_order(self):
        for ver in [(1, 0), (2, 0), (3, 0)]:
            for path, data, ct in [
                (self.ct, self.data, True),
                (self.xyz, plane().astype(">f4"), False),
            ]:
                with path.open("wb") as f:
                    np.lib.format.write_array(
                        f, np.asfortranarray(data), version=ver, allow_pickle=False
                    )
                got = bl.read(path, ct=ct)
                np.testing.assert_array_equal(got, data)
                self.assertTrue(got.flags.c_contiguous)

    def test_no_pickle_archives_truncation_extra_data_or_large_allocations(self):
        np.save(self.xyz, plane(), allow_pickle=False)
        raw = self.xyz.read_bytes()
        archive = io.BytesIO()
        np.savez(archive, xyz=plane())
        for bad in [
            raw[:-1],
            raw + b"extra",
            raw + raw,
            archive.getvalue(),
            b"bad magic",
        ]:
            self.xyz.write_bytes(bad)
            with self.assertRaises(ValueError):
                bl.read(self.xyz, ct=False)
        for descr, shape in [("|O", (65, 65, 3)), ("<f8", (10**9, 65, 3))]:
            with self.xyz.open("wb") as f:
                np.lib.format.write_array_header_1_0(
                    f, {"descr": descr, "shape": shape, "fortran_order": False}
                )
            with (
                patch.object(np, "frombuffer", side_effect=AssertionError),
                self.assertRaises(rr.Refused),
            ):
                bl.read(self.xyz, ct=False)

    def test_viewer_receives_original_grid_and_refuses_overwrite(self):
        origin = (100, 200, 300)
        xyz = plane(origin)
        args = self.args(self.data, xyz, origin) + [
            "--brush",
            "32",
            "32",
            "-0.5",
            "12",
            "--viewer",
            str(self.viewer),
        ]
        with (
            patch(
                "bounded_view.local_page", return_value=b"<html></html>", create=True
            ) as page,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            bl.main(args)
            data, original, where = page.call_args.args
            np.testing.assert_array_equal(data, self.data)
            np.testing.assert_array_equal(original, xyz)
            self.assertEqual(where, origin)
            self.assertEqual(self.viewer.read_bytes(), b"<html></html>")
            digest = rr.sha(self.out.read_bytes())
            self.failed(args)
            self.assertEqual(rr.sha(self.out.read_bytes()), digest)
            self.out.unlink()
            self.failed(args)
            self.assertFalse(self.out.exists())
            page.assert_called_once()

    def test_viewer_preflight_failure_leaves_no_output(self):
        args = self.args(self.data, plane())
        for name in [
            self.out,
            self.root / "wrong.txt",
            self.root / "missing" / "plot.html",
        ]:
            self.failed([*args, "--viewer", str(name)])
            self.assertFalse(self.out.exists())
        with patch(
            "bounded_view.local_page", side_effect=rr.Refused("bad page"), create=True
        ):
            self.failed([*args, "--viewer", str(self.viewer)])
        self.assertFalse(self.out.exists() or self.viewer.exists())


if __name__ == "__main__":
    unittest.main()
