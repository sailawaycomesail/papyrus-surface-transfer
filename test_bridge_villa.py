"""Synthetic CPU bridge checks. Set BRIDGE_VILLA_BINARY for native calls."""

import json
import os
import subprocess
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from bridge_edges import PITCH, command, read_volume, render, trilinear


def fixture(root):
    """A non-cubic affine ramp with 12 chunks and three padded ends."""
    volume = root / "crop.zarr" / "0"
    volume.mkdir(parents=True)
    (volume.parent / ".zgroup").write_text('{"zarr_format":2}')
    z, y, x = np.indices((41, 52, 65))
    a = (x + 2 * y + 2 * z).astype("u1")
    meta = {
        "zarr_format": 2,
        "shape": a.shape,
        "chunks": [32] * 3,
        "dtype": "|u1",
        "order": "C",
        "fill_value": 0,
        "compressor": None,
        "filters": None,
        "dimension_separator": ".",
    }
    (volume / ".zarray").write_text(json.dumps(meta))
    for ijk in product(*(range((v + 31) // 32) for v in a.shape)):
        part = a[tuple(slice(i * 32, (i + 1) * 32) for i in ijk)]
        chunk = np.zeros((32,) * 3, "u1")
        chunk[tuple(slice(0, v) for v in part.shape)] = part
        chunk.tofile(volume / ".".join(map(str, ijk)))
    return volume, a


def mesh(root, z0, hole=False, curve=0):
    path = root / "surface.tifxyz"
    path.mkdir()
    r, c = np.indices((7, 9))
    grid = np.stack(
        [8 + 5 * c, 5 + 5 * r, z0 + curve * ((c - 4) ** 2 + (r - 3) ** 2)]
    ).astype("<f4")
    if hole:
        grid[:, 3, 4] = -1
    for key, a in zip("xyz", grid, strict=True):
        tifffile.imwrite(path / (key + ".tif"), a, metadata=None)
    meta = {"uuid": "surface", "scale": [0.2, 0.2], "type": "seg", "format": "tifxyz"}
    (path / "meta.json").write_text(json.dumps(meta))
    return path


class LocalOracle(unittest.TestCase):
    def test_chunks_and_trilinear(self):
        with TemporaryDirectory() as tmp:
            volume, a = fixture(Path(tmp))
            np.testing.assert_array_equal(read_volume(volume), a)
            samples = np.array(
                [[0, 0, 0], [40, 51, 64], [31.5, 31.25, 31.75], [5.5, 8.75, 19.0]]
            )
            np.testing.assert_array_equal(
                trilinear(a, samples), samples @ [2.0, 2.0, 1.0]
            )

    def test_82_slice_selection(self):
        expected = (4 * np.arange(21) - 39.5) * PITCH
        d = ((np.arange(82) - 40.5) * float(np.float32(PITCH))).astype("f4")
        np.testing.assert_allclose(d[1::4], expected, rtol=0, atol=1e-6)
        self.assertGreater(d[41], 0)


@unittest.skipUnless(
    os.environ.get("BRIDGE_VILLA_BINARY"), "optional Villa CPU executable"
)
class NativeBridge(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.volume, _ = fixture(self.root)

    def sample(
        self, grid, name, mode, layers=82, step=PITCH, flip=False, crop=(0, 0, 35, 45)
    ):
        ct, xyz, n, meta = render(
            self.volume, grid, self.root / name, crop, mode, layers, step, flip
        )
        self.assertNotIn(str(self.root), json.dumps(meta))
        self.assertEqual(meta["chunks_checked"], 12)
        d = np.asarray(meta["offsets"], dtype="f4")
        loc = xyz[None] + d[:, None, None, None] * n[None]
        bad = (
            ~np.isfinite(loc).all(-1) | (loc < 0).any(-1) | (loc > [64, 51, 40]).any(-1)
        )
        expected = loc[..., 0] + 2 * loc[..., 1] + 2 * loc[..., 2]
        expected[bad] = np.nan
        np.testing.assert_allclose(ct, expected, equal_nan=True, atol=4e-5, rtol=0)
        return ct, xyz, n, meta

    def test_hole_and_flip(self):
        grid = mesh(self.root, 20.25, hole=True)
        r, c = np.indices((35, 45))
        missing = (r >= 30) | (c >= 40) | ((r >= 10) & (r < 20) & (c >= 15) & (c < 25))
        plane = np.stack([8 + c + 0.5, 5 + r + 0.5, np.full(r.shape, 20.25)], -1)
        for mode in ("linear", "bicubic"):
            with self.subTest(mode=mode):
                x, a, n, _ = self.sample(grid, "keep-" + mode, mode)
                y, b, m, _ = self.sample(grid, "flip-" + mode, mode, flip=True)
                np.testing.assert_array_equal(x[::-1], y)
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(n, -m)
                np.testing.assert_array_equal(np.isnan(a[..., 0]), missing)
                np.testing.assert_allclose(a[~missing], plane[~missing], atol=2e-5)
                np.testing.assert_allclose(n[..., 2][~missing], 1, atol=1e-5)

    def test_partial_rays(self):
        grid = mesh(self.root, 0.5)
        for mode in ("linear", "bicubic"):
            ct, _, _, meta = self.sample(grid, mode, mode, 5, 1, crop=(4, 7, 13, 19))
            self.assertTrue(np.isnan(ct[:2]).all() and np.isfinite(ct[2:]).all())
            self.assertEqual(meta["outside_samples"], 2 * 13 * 19)

    def test_curved_interpolators(self):
        grid = mesh(self.root, 17.0, curve=0.13)
        a, b = [
            self.sample(grid, mode, mode, 21, 4 * PITCH, crop=(1, 2, 21, 29))[0]
            for mode in ("linear", "bicubic")
        ]
        self.assertGreater(float(np.nanmax(abs(a - b))), 0.05)

    def test_invalid_inputs(self):
        grid = mesh(self.root, 20.0)
        dest = self.root / "new"

        def reject(crop=(0, 0, 2, 3), mode="linear", layers=21, step=1, reason=""):
            args = command(self.volume, grid, dest, crop, mode, layers, step, False)
            p = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(reason, p.stderr)

        reject((-1, 0, 1, 1))
        reject((0, 0, 36, 45), reason="outside")
        reject(layers=0)
        reject(step=0)
        reject(step="inf")
        reject(mode="other")
        chunk = self.volume / "1.1.2"
        chunk.write_bytes(b"short")
        reject(reason="truncated")
        chunk.unlink()
        reject(reason="missing")
        self.assertFalse(dest.exists())
        dest.mkdir()
        reject(reason="already exists")


if __name__ == "__main__":
    unittest.main()
