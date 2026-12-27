# SPDX-License-Identifier: MIT
"""Offline NumPy-only checks. Run python -m unittest test_bounded_render."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import bounded_ct as bc
import bounded_render as br
import numpy as np
import range_recovery as rr


def flat(cube, z=30.5):
    row, col = np.indices((5, 6), dtype=np.float64)
    return np.stack([col + 10, row + 20, row * 0 + z], axis=-1) + cube.origin_zyx[::-1]


class Stack(unittest.TestCase):
    def test_all_packed_sites(self):
        doc = br.mesh()
        recorded = json.loads((br.MESH.parent / "render.json").read_bytes())
        rows = {k: v for k, v in bc.cases().items() if v["available"]}
        self.assertEqual(set(rows), set(doc["windows"]))
        self.assertEqual(len(doc["sources"]), 6)
        count = 0
        for key, row in rows.items():
            with self.subTest(key=key):
                cube = bc.fixture(key)
                stack = br.render(cube)
                self.assertEqual(cube.key, key)
                self.assertFalse(stack["edited"])
                np.testing.assert_array_equal(stack["xyz"][32, 32], row["xyz"])
                np.testing.assert_array_equal(stack["rc"], row["rc"])
                self.assertEqual(stack["segment"], row["segment"])
                np.testing.assert_array_equal(stack["offsets"], np.arange(-4, 5))
                image, valid = stack["image"], stack["valid"]
                self.assertEqual(image.shape, (9, 65, 65))
                self.assertEqual(image.dtype, np.float32)
                np.testing.assert_array_equal(valid, np.isfinite(image))
                self.assertTrue(np.isnan(image[~valid]).all())
                record = recorded["cases"][key]
                self.assertEqual(
                    record["support_sha256"], rr.sha(valid.astype("u1").tobytes())
                )
                count += int(valid.sum())
                normal = stack["normals"]
                lengths = np.linalg.norm(normal, axis=-1)
                np.testing.assert_allclose(
                    lengths[np.isfinite(lengths)], 1, atol=1e-12, rtol=0
                )
                # Independent scalar sampler uses absolute native ZYX.
                for i, offset in enumerate(stack["offsets"]):
                    p = stack["xyz"][32, 32] + offset * normal[32, 32]
                    self.assertAlmostEqual(
                        float(image[i, 32, 32]), cube.sample(p[::-1]), delta=8e-6
                    )
        self.assertEqual(count, 404041)

    def test_synthetic_zero_and_all_six_faces(self):
        data = np.zeros((64,) * 3, dtype=np.uint8)
        data[12, 11, 10] = 80
        points = [[0, 0, 0], [62.9, 62.9, 62.9], [10.5, 11.5, 12.5]]
        for axis in range(3):
            for outside in (-0.001, 63, 63.1, np.nan, np.inf):
                pt = [0.0, 0.0, 0.0]
                pt[axis] = outside
                points.append(pt)
        image, valid = br._trilinear(data, np.array(points))
        np.testing.assert_array_equal(valid[:3], True)
        np.testing.assert_array_equal(image[:3], [0, 0, 10])
        self.assertFalse(valid[3:].any())
        self.assertTrue(np.isnan(image[3:]).all())

    def test_local_edit_and_offset_order(self):
        cube = bc.fixture()
        xyz = flat(cube)
        s = br.render(cube, xyz)
        self.assertTrue(s["edited"])
        self.assertTrue(s["valid"].all())
        np.testing.assert_array_equal(s["normals"][1, 1], [0, 0, 1])
        edited = xyz.copy()
        edited[..., 2] += 1
        np.testing.assert_array_equal(
            br.render(cube, edited)["image"][:-1], s["image"][1:]
        )
        reverse = br.render(cube, xyz[:, ::-1])
        np.testing.assert_array_equal(reverse["image"], s["image"][::-1, :, ::-1])
        np.testing.assert_array_equal(s["xyz"], xyz)

    def test_footprints_change_per_layer(self):
        cube = bc.fixture()
        for z, good in (
            (0, [4, 5, 6, 7, 8]),
            (62, [0, 1, 2, 3, 4]),
            (63, [0, 1, 2, 3]),
        ):
            s = br.render(cube, flat(cube, z))
            np.testing.assert_array_equal(np.flatnonzero(s["valid"][:, 1, 1]), good)

    def test_hole_and_collapsed_grid(self):
        cube = bc.fixture()
        for missing in (-1, np.nan, np.inf):
            xyz = flat(cube)
            xyz[2, 2, 0] = missing
            ok = br.render(cube, xyz)["valid"]
            self.assertFalse(ok[:, 2, 1:4].any())
            self.assertFalse(ok[:, 1:4, 2].any())
            self.assertTrue(ok[:, 1, 1].all())
        self.assertFalse(br.render(cube, np.ones((3, 3, 3)))["valid"].any())

    def test_refuse_disjoint_grid_in_cli(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve()
            np.save(path / "other.npy", br.surface("26/16/25"))
            args = [
                "bounded_render.py",
                "--xyz",
                str(path / "other.npy"),
                "--out",
                str(path / "wrong.npz"),
            ]
            errors = io.StringIO()
            with (
                patch("sys.argv", args),
                contextlib.redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                br.main()
            self.assertIn("No supported samples", errors.getvalue())
            self.assertFalse((path / "wrong.npz").exists())

    def test_invalid_inputs(self):
        cube = bc.fixture()
        for bad in (
            np.zeros((1, 3, 3)),
            np.zeros((2, 2)),
            np.zeros((2, 513, 3)),
            np.array(["x"]),
        ):
            with self.assertRaises(rr.Refused):
                br.render(cube, bad)
        with self.assertRaises(rr.Refused):
            br.surface("7/17/22")
        for origin, data in ((cube.origin_zyx, bytes(bc.N)), ((0, 0, 0), cube.data)):
            with self.assertRaises(rr.Refused):
                br.render(SimpleNamespace(key=cube.key, origin_zyx=origin, data=data))

    def test_export_and_no_clobber(self):
        cube = bc.fixture()
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve()
            output, edit = path / "edited.npz", path / "xyz.npy"
            xyz = flat(cube)
            np.save(edit, xyz, allow_pickle=False)
            source = path / "source"
            bc.save(cube, source)
            args = [
                "bounded_render.py",
                str(source),
                "--out",
                str(output),
                "--xyz",
                str(edit),
            ]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                br.main()
                digest = rr.sha(output.read_bytes())
                with np.load(output, allow_pickle=False) as got:
                    np.testing.assert_array_equal(
                        got["image"], br.render(cube, xyz)["image"]
                    )
                    self.assertTrue(got["edited"])
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    br.main()
                self.assertEqual(digest, rr.sha(output.read_bytes()))
                with self.assertRaises(rr.Refused):
                    br.read_xyz(output)

    def test_mesh_digest(self):
        with TemporaryDirectory() as folder:
            changed = Path(folder) / "mesh.json"
            changed.write_bytes(br.MESH.read_bytes() + b" ")
            with patch.object(br, "MESH", changed), self.assertRaises(rr.Refused):
                br.render(bc.fixture())


if __name__ == "__main__":
    unittest.main()
