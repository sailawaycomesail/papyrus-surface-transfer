# SPDX-License-Identifier: MIT
"""Offline control and CT oracles for the released PHerc0343 and PHerc0343P fixtures."""

import hashlib
import itertools
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/support/PHerc0343P-rescue.zip"
HISTORICAL = HERE / "results/local/source/PHerc0343/20261007213123"
ARCHIVE_SHA256 = "731d5d52b2db3f5094cab7386b7f7dafadd578d337ce55834337c83761b47ef9"
CT_HASH = "0308da043fb1c4d573d264433114bf6398ad6e56cd748e50984f25686d25f0f9"
EDIT_HASH = "e9816eef4338a2d9993b15db464c9a97547a1dd5fdf96bb2879e63aa833b68ef"
OFFSETS = (-23.4, 0.0, 23.4)
PARTS = ("x.tif", "y.tif", "z.tif", "meta.json")


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def extract_example(root):
    """Only extract named project components from the known, hash-verified archive."""
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected rescue kit version")
        f.seek(0)
        keys = ["directed.tifxyz/" + s for s in PARTS]
        keys += ["project/ct.zarr/" + s for s in (".zarray", ".zattrs", "meta.json")]
        keys += [
            f"project/ct.zarr/{z}.{y}.{x}"
            for z, y, x in itertools.product(range(6), range(2), range(6))
        ]
        with ZipFile(f) as archive:
            for key in keys:
                p = root / key
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as output:
                    output.write(archive.read(key))


def decode_example(root):
    """Directly assemble the uncompressed uint8 native blocks, dropping only Zarr padding."""
    xyz = np.stack(
        [
            tifffile.imread(root / "directed.tifxyz" / s, maxworkers=1)
            for s in PARTS[:3]
        ],
        axis=-1,
    )
    if xyz.shape != (5, 5, 3) or sha(xyz.astype("<f4")) != EDIT_HASH:
        raise ValueError("Unexpected example geometry")
    folder = root / "project/ct.zarr"
    meta = json.loads((folder / ".zarray").read_bytes())
    if (
        meta["shape"] != [384, 96, 384]
        or meta["chunks"] != [64, 64, 64]
        or meta["compressor"] is not None
    ):
        raise ValueError("Unexpected example layout")
    a = np.empty((384, 96, 384), dtype=np.uint8)
    for z, y, x in itertools.product(range(6), range(2), range(6)):
        data = (folder / f"{z}.{y}.{x}").read_bytes()
        block = np.frombuffer(data, dtype="u1").reshape(64, 64, 64)
        view = a[z * 64 : z * 64 + 64, y * 64 : y * 64 + 64, x * 64 : x * 64 + 64]
        view[:] = block[:, : view.shape[1]]
    if sha(a) != CT_HASH:
        raise ValueError("Unexpected decoded CT")
    return xyz.astype("f8"), a


def normal(p, r, c):
    """On this complete 5 by 5 lattice, use scalar central or boundary secants."""
    u = p[r, min(c + 1, 4)] - p[r, max(c - 1, 0)]
    v = p[min(r + 1, 4), c] - p[max(r - 1, 0), c]
    a, b, c = map(float, u)
    d, e, f = map(float, v)
    x, y, z = b * f - c * e, c * d - a * f, a * e - b * d
    length = math.hypot(x, y, z)
    return x / length, y / length, z / length


def reference(xyz, ct, y_origin=0):
    """Tensor product of two one-dimensional interpolation matrices, inclusive endpoints."""
    unit = np.array([[normal(xyz, r, c) for c in range(5)] for r in range(5)])
    weights = np.zeros((313, 5), dtype="f8")
    for i in range(313):
        j = min(i // 78, 3)
        upper = (i - j * 78) / 78
        weights[i, j : j + 2] = [1.0 - upper, upper]

    def interpolate(g):
        return np.stack(
            [weights @ plane @ weights.T for plane in np.moveaxis(g, -1, 0)], axis=0
        )

    position = interpolate(xyz)
    direction = interpolate(unit)
    direction /= np.sqrt(np.sum(direction**2, axis=0))
    t = np.asarray(OFFSETS).reshape(1, 3, 1, 1)
    address = (position[:, None] + t * direction[:, None])[::-1]
    address[1] -= y_origin
    floor = np.floor(address).astype(np.int64)
    valid = np.all(
        (floor >= 0) & (np.ceil(address) < np.array(ct.shape).reshape(3, 1, 1, 1)),
        axis=0,
    )
    output = np.full(valid.shape, np.nan, dtype="<f4")
    output[valid] = map_coordinates(
        ct,
        address[:, valid],
        order=1,
        output=np.float64,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    return output, valid.astype("u1")


class DepthReference(unittest.TestCase):
    def test_ct(self):
        if not ARCHIVE.exists():
            self.skipTest("Run from a release checkout containing the rescue kit")
        import depth_check as d

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extract_example(root)
            expected, support = reference(*decode_example(root))
            result = root / "out"
            d.run(
                root / "directed.tifxyz",
                result,
                offsets=list(OFFSETS),
                subdivide=78,
                ct=root / "project/ct.zarr",
            )
            got = tifffile.imread(result / "depth.tif")
            mask = tifffile.imread(result / "valid.tif")
            self.assertEqual(got.shape, (3, 313, 313))
            self.assertEqual(got.dtype, np.float32)
            np.testing.assert_array_equal(mask, support)
            np.testing.assert_array_equal(np.isnan(got), support == 0)
            np.testing.assert_allclose(
                got, expected, rtol=0, atol=2**-16, equal_nan=True
            )

    def test_demo_against_full_context(self):
        """An independently placed array spans 18 extra rows below and 14 above."""
        if not ARCHIVE.exists():
            self.skipTest("Run from a release checkout containing the rescue kit")
        import depth_check as d

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extract_example(root)
            xyz, ct = decode_example(root)
            with ZipFile(ARCHIVE) as archive:
                lo, hi = [
                    np.frombuffer(
                        archive.read("context/" + key + ".u8"), dtype=np.uint8
                    ).reshape(384, rows, 384)
                    for key, rows in [("lo", 18), ("hi", 14)]
                ]
            expected, mask = reference(xyz, np.concatenate([lo, ct, hi], axis=1), -18)
            self.assertTrue(mask.all())
            output = root / "example"
            counts = d.demo(ARCHIVE, output)
            self.assertEqual(counts["unchanged"], 293333)
            self.assertEqual(counts["recovered"], 574)
            self.assertEqual(counts["outside_after"], 0)
            got = tifffile.imread(output / "wider/depth.tif")
            np.testing.assert_allclose(got, expected, rtol=0, atol=2**-16)
            for case in ["tight", "wider"]:
                self.assertEqual(
                    (output / case / "preview.png").read_bytes(),
                    (HERE / "results/depth" / (case + ".png")).read_bytes(),
                )

    def test_historical(self):
        """Whole original mesh counts determined independently, one vertex at a time."""
        if not HISTORICAL.exists():
            self.skipTest("Run from a release checkout containing the PHerc0343 source")
        import depth_check as d

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            surface = root / "historical.tifxyz"
            surface.mkdir()
            for name in PARTS:
                shutil.copyfile(HISTORICAL / name, surface / name)
            for name, origin, shape, miss in (
                ("full", [0, 0, 0], [17998, 8595, 8595], 0),
                ("tight", [3955, 3335, 9512], [1489, 1920, 2029], 85),
            ):
                with self.subTest(name=name):
                    dest = root / name
                    rep = d.run(
                        surface,
                        dest,
                        offsets=[-6, 0, 6],
                        origin_xyz=origin,
                        shape_zyx=shape,
                    )
                    self.assertEqual(rep["vertices"]["checked"], 26875)
                    self.assertEqual(rep["vertices"]["outside_any"], miss)
                    self.assertEqual(
                        rep["required_box_xyz"],
                        [[3949, 3329, 9509], [5990, 5260, 11001]],
                    )
                    state = tifffile.imread(dest / "status.tif")
                    self.assertEqual(state.shape, (3, 133, 339))
                    self.assertEqual(state.dtype, np.uint8)
                    for plane, n in zip(state, (0, 0, miss), strict=True):
                        self.assertEqual(
                            np.bincount(plane.ravel(), minlength=4).tolist(),
                            [18197, 15, 26875 - n, n],
                        )
                    if miss:
                        self.assertEqual(
                            (dest / "grid.png").read_bytes(),
                            (HERE / "results/depth/controls.png").read_bytes(),
                        )
                        self.assertEqual(
                            sha(state == 3),
                            "ae4749b9c02efa4408972b18e6dc9d230dd7ce31771d91105c862a18fa99847f",
                        )


if __name__ == "__main__":
    unittest.main()
