# SPDX-License-Identifier: MIT
"""CPU checks with independent patch enumeration and crossings at block boundaries."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from numcodecs import get_codec
import tifffile

from surface_distance import Surface, inflate, save, screen, write_json


def plane(shape=(14, 17), origin=(0, 0), mask=None, offset=0):
    y, x = np.indices(np.array(shape) + 1)
    g = np.stack([x, y, offset + 0 * x], axis=-1).astype("f4")
    if mask is None:
        mask = np.ones(shape, bool)
    return Surface("A", "scan", 1.0, 1, shape, origin, (0, 0), 1, g, mask)


def nearby(pixels, side, step, canvas):
    hit = set()
    for y in range(-side + step, canvas[0], step):
        for x in range(-side + step, canvas[1], step):
            patch = {
                (i, j)
                for i in range(max(0, y), min(y + side, canvas[0]))
                for j in range(max(0, x), min(x + side, canvas[1]))
            }
            if patch & pixels:
                hit.update(patch)
    return hit


class ScreenTests(unittest.TestCase):
    def test_membership(self):
        rng = np.random.default_rng(515)
        for side in (1, 2, 3, 4, 6, 8):
            for step in range(1, side + 1):
                if side % step:
                    continue
                for off in [(0, 0), (3, 1), (1, 5)]:
                    z = rng.random((9, 8)) < 0.05
                    absolute = {tuple(p + off) for p in np.argwhere(z)}
                    expected = nearby(absolute, side, step, (14, 17))
                    observed = {
                        tuple(p + off)
                        for p in np.argwhere(inflate(z, side - 1, np.array(off), step))
                    }
                    intended = {
                        (y, x)
                        for y, x in expected
                        if off[0] <= y < off[0] + 9 and off[1] <= x < off[1] + 8
                    }
                    self.assertEqual(observed, intended)

    def test_brute(self):
        a = plane(origin=(1, 2), mask=np.ones((11, 14), bool))
        b = plane(origin=(3, 4), mask=np.eye(4, dtype=bool), offset=1)
        for side, step in [(1, 1), (3, 1), (4, 2), (4, 4)]:
            status, report = screen(a, b, 1.45, side, step)
            reserve = nearby(
                {tuple(p + b.origin) for p in np.argwhere(b.mask)}, side, step, b.canvas
            )
            self.assertEqual(report["reserved_inputs"], len(reserve))
            for q in np.argwhere(a.mask):
                train = nearby({tuple(q + a.origin)}, side, step, a.canvas)
                hit = any(
                    (i - r) ** 2 + (j - c) ** 2 + 1 <= 1.45**2
                    for i, j in train
                    for r, c in reserve
                )
                self.assertEqual(status[tuple(q)], 2 if hit else 1)

    def test_cutoff(self):
        a = plane()
        b = plane(offset=3)
        self.assertEqual(screen(a, b, 3)[1]["retained"], 0)
        self.assertEqual(screen(a, b, 2.999999)[1]["excluded"], 0)

    def test_global_cell_across_blocks(self):
        a = plane((15, 589), (1, 3), np.ones((12, 580), bool))
        b = plane((15, 589), (4, 515), np.ones((1, 1), bool))
        for step in (1, 4, 8):
            got = screen(a, b, 0.2, 8, step)[0]
            for col in range(506, 536):
                self.assertEqual(
                    got[3, col - 3],
                    2 if abs(515 // step - col // step) <= 2 * (8 // step - 1) else 1,
                )

    def test_missing(self):
        a, b = plane(), plane()
        a.grid[1, 1] = -1
        a.grid[12, 13, 1] = np.nan
        q = replace(b, mask=np.ones((1, 1), bool))
        z, r = screen(a, q, 0.01, 2)
        self.assertEqual(z[1, 1], 3)
        self.assertEqual(z[12, 13], 3)
        self.assertGreater(r["unknown_only"], 0)
        z, r = screen(a, b, 0.01, 3)
        self.assertEqual(z[1, 1], 4)
        self.assertGreater(r["both"], 0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            screen(b, a, 0.01)

    def test_reserved_halo(self):
        b = plane(origin=(5, 5), mask=np.ones((1, 1), bool))
        b.grid[4, 4] = -1
        screen(plane(), b, 1, 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            screen(plane(), b, 1, 2)

    def test_physical(self):
        a = plane()
        y, x = np.indices((12, 15))
        g = np.stack((x + 2, y + 2, (x + 2) * (y + 2)), axis=-1).astype("f4")
        s = replace(a, grid=g, control_origin=(2, 2), stride=4, step=20, pitch=2.399)
        points, ok = s.xyz(np.array([[0, 0], [10, 12], [11, 11]]))
        self.assertEqual(ok.tolist(), [False, True, True])
        np.testing.assert_allclose(
            points, np.array([[2.5, 2.1, 5.25], [2.3, 2.3, 5.29]]) * 2.399, rtol=1e-13
        )

    def test_inconsistent(self):
        for b in [replace(plane(), volume="other"), replace(plane(), pitch=1.1)]:
            with self.assertRaises(ValueError):
                screen(plane(), b, 3)
        for args in [
            (float("nan"),),
            (0,),
            (-1,),
            (1, 0),
            (1, 1025),
            (1, 4, 3),
            (1, 4, 0),
        ]:
            with self.assertRaises(ValueError):
                screen(plane(), plane(), *args)

    def test_sparse(self):
        a = plane((196, 205), (126, 122), np.ones((70, 83), bool))
        b = plane(offset=3)
        status, report = screen(a, b, 0.01)
        status[1, 3] = 3
        with TemporaryDirectory() as temp:
            p = Path(temp) / "result"
            save(p, a, status, report, True)
            with self.assertRaises(FileExistsError):
                save(p, a, status, report)
            z = p / "supervision_mask.zarr" / "0"
            spec = json.loads((z / ".zarray").read_bytes())
            self.assertEqual(spec["shape"], [21, *a.canvas])
            codec = get_codec(spec["compressor"])
            self.assertEqual(len(list(z.glob("0.*"))), 4)
            canvas = np.zeros((21, 256, 256), "u1")
            for tile in z.glob("0.*"):
                _, y, x = map(int, tile.name.split("."))
                canvas[:, 128 * y : 128 * y + 128, 128 * x : 128 * x + 128] = (
                    np.frombuffer(codec.decode(tile.read_bytes()), "u1").reshape(
                        21, 128, 128
                    )
                )
            expected = np.zeros_like(canvas)
            expected[10, 126:196, 122:205] = status == 1
            np.testing.assert_array_equal(canvas, expected)
            np.testing.assert_array_equal(
                tifffile.imread(p / "retained.tif"), status == 1
            )

    def test_descriptor(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            m = root / "a.json"
            for k in "xyz":
                tifffile.imwrite(root / (k + ".tif"), np.ones((4, 4), "f4"))
            spec = {
                "name": "A",
                "volume": "test",
                "stride": 1,
                "voxel_um": 2,
                "canvas": [3, 3],
                "origin": [0, 0],
                "control_origin": [0, 0],
                "grid": ".",
                "mask": "mask.tif",
            }
            write_json(m, spec)
            write_json(root / "meta.json", {"scale": [1, 1], "volume": "test"})
            for code in [1, 255]:
                tifffile.imwrite(root / "mask.tif", np.ones((3, 3), "u1") * code)
                self.assertEqual(Surface.load(m).info()["points"], 9)
            for field, value in [
                ("canvas", [2, 3]),
                ("stride", True),
                ("volume", "elsewhere"),
                ("origin", [-1, 0]),
                ("value", 1),
            ]:
                write_json(m, {**spec, field: value})
                with self.assertRaises(ValueError):
                    Surface.load(m)
            write_json(m, spec)
            for code in [0, 2]:
                tifffile.imwrite(root / "mask.tif", np.full((3, 3), code, "u1"))
                with self.assertRaises(ValueError):
                    Surface.load(m)
            m.write_text('{"name":"A","name":"B"}')
            with self.assertRaisesRegex(ValueError, "Repeated"):
                Surface.load(m)


if __name__ == "__main__":
    unittest.main()
