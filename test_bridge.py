"""Exercise the public CLI and constrained crop format, with synthetic local inputs."""

from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import tifffile

import bridge
from bridge_cli import command, numbered
from bridge_crop import crop_grid, save_volume
from bridge_depth import plan
from bridge_sparse import key, sparse
from bridge_stress import compare
from bridge_volume import gather, rounded
from nine_render import META


class Extract(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.src = self.root / "dense.tif"
        self.fine = self.root / "fine.tif"
        self.out = self.root / "matched"
        a = np.random.default_rng(2).integers(
            0, 65536, size=(82, 24, 32), dtype=np.uint16
        )
        self.ref = a[plan()["reverse"]]
        bridge.write_stack(self.src, a)
        bridge.write_stack(self.fine, self.ref)

    def align(self, *extra):
        with redirect_stdout(StringIO()):
            return bridge.main(
                [
                    "align",
                    str(self.src),
                    str(self.fine),
                    str(self.out),
                    *map(str, extra),
                ]
            )

    def test_16bit_and_overwrite(self):
        self.assertEqual(self.align(), 0)
        z = json.loads((self.out / "match.json").read_text())
        self.assertEqual(z["source_indices"], list(range(80, -1, -4)))
        a = tifffile.imread(self.out / "aligned.tif")
        self.assertEqual(a.dtype, np.uint16)
        np.testing.assert_array_equal(a, self.ref)
        with self.assertRaises(FileExistsError):
            self.align()
        np.testing.assert_array_equal(
            tifffile.imread(self.out / "aligned.tif"), self.ref
        )

    def test_refusal(self):
        self.fine = self.root / "blank.tif"
        bridge.write_stack(self.fine, np.zeros_like(self.ref))
        self.assertEqual(self.align(), 2)
        self.assertEqual([x.name for x in self.out.iterdir()], ["match.json"])
        self.assertIsNone(
            json.loads((self.out / "match.json").read_text())["aligned_sha256"]
        )

    def test_mask(self):
        m = self.root / "good.tif"
        mask = np.ones((24, 32), np.uint8)
        mask[4:7] = 0
        bridge.write_stack(m, mask)
        self.assertEqual(self.align("--valid", m), 0)
        np.testing.assert_array_equal(
            tifffile.imread(self.out / "aligned.tif"), self.ref * mask
        )
        np.testing.assert_array_equal(
            tifffile.imread(self.out / "valid.tif"), 255 * mask
        )

    def test_reject_mask_and_stack(self):
        m = self.root / "bad.tif"
        bridge.write_stack(m, np.full((24, 32), 2, np.uint8))
        with self.assertRaises(ValueError):
            self.align("--valid", m)
        with self.assertRaises(ValueError):
            bridge.read_tiffs(self.src, 21)

    def test_numbered(self):
        src = self.root / "slices"
        src.mkdir()
        for i, a in enumerate(self.ref[:3]):
            bridge.write_stack(src / f"{i:02d}.tif", a)
        np.testing.assert_array_equal(numbered(src, 3), self.ref[:3])
        with self.assertRaises(ValueError):
            numbered(src, 2)
        with self.assertRaises(ValueError):
            numbered(src, 4)
        with self.assertRaises(ValueError):
            numbered(src, 3, (32, 24))
        (src / "01.tif").unlink()
        bridge.write_stack(src / "01.tif", self.ref[0].astype(np.uint8))
        with self.assertRaises(ValueError):
            numbered(src, 3)

    def test_render_options(self):
        a = command(
            "reader",
            "volume",
            "grid",
            [34, 79],
            [31, 40],
            "linear",
            82,
            0.25,
            False,
            self.out,
        )
        self.assertNotIn("--flip-normals", a)
        for x, n in (("x", 79), ("y", 34), ("width", 40), ("height", 31)):
            self.assertEqual(a[a.index("--crop-" + x) + 1], str(n))
        with self.assertRaises(ValueError):
            command(
                "reader",
                "vol",
                "grid",
                [-1, 0],
                [1, 1],
                "linear",
                82,
                0.25,
                True,
                self.out,
            )

    def test_shift_never_wraps(self):
        a = self.ref
        b = np.roll(a, 2, axis=1)
        x = compare(b, a, a[::-1], 2, 1)
        self.assertEqual(x["direction"], "forward")
        self.assertAlmostEqual(x["scores"]["forward"]["profile"], 1)
        self.assertEqual(x["support"], 22 * 32)


class LocalGeometry(TestCase):
    def test_points_and_controls(self):
        y, x = np.mgrid[:60, :60]
        grid = np.stack((5 * x + 90, 5 * y + 70, x + y + 200), axis=-1).astype(
            np.float32
        )
        flags = np.zeros_like(x, bool)
        sub, start, lo, hi = crop_grid(grid, flags, (51, 55))
        r, c = start
        np.testing.assert_array_equal(
            sub + lo, grid[r : r + len(sub), c : c + sub.shape[1]]
        )
        self.assertTrue((sub < hi - lo).all())
        flags[r, c] = True
        with self.assertRaises(ValueError):
            crop_grid(grid, flags, (51, 55))
        with self.assertRaises(ValueError):
            crop_grid(grid, flags, (0, 0))

    def test_volume_padding(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "crop.zarr"
            vol = np.ones((5, 3, 67), np.uint8)
            save_volume(out, vol)
            edge = np.fromfile(out / "0/0.0.1", dtype=np.uint8).reshape((64,) * 3)
            self.assertEqual(edge.sum(), 45)
            self.assertTrue(edge[:5, :3, :3].all())

    def test_xyz_versus_zyx(self):
        z, y, x = np.mgrid[:9, :10, :11]
        vol = (x + 3 * y + 9 * z).astype("u1")
        p = np.array([[[3.25, 4.5, 2.25]]])
        n = np.array([[[0, 0, 1.0]]])
        a = gather(vol, p, n, [-1, 0, 1])
        np.testing.assert_allclose(a[:, 0, 0], [28, 37, 46])
        with self.assertRaises(ValueError):
            gather(vol, p, n, [-4])
        with self.assertRaises(ValueError):
            gather(vol, p, n * 2, [0])
        np.testing.assert_array_equal(
            rounded(np.array([0.5, 1.5, 2.5, 3.5])), [0, 2, 2, 4]
        )

    def test_sparse_fails_closed(self):
        rc = [128, 128]
        name = key(rc)
        self.assertTrue(name.startswith(META["layers"]))
        with patch("ct.fetch", return_value=b"{}"), self.assertRaises(ValueError):
            sparse({name: None})(rc)
        with (
            patch("bridge_sparse.layer", side_effect=FileNotFoundError),
            self.assertRaises(FileNotFoundError),
        ):
            sparse({name: "expected"})(rc)


if __name__ == "__main__":
    main()
