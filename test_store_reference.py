# SPDX-License-Identifier: MIT
"""Independent block and intensity checks on the rescue kit and an exact ramp."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import depth_check as d
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates
from test_depth_reference import OFFSETS, decode_example, extract_example

ARCHIVE = Path(__file__).resolve().parent / "results/support/PHerc0343P-rescue.zip"


def rescue_oracle(grid, ct):
    """Evaluate the complete 5×5 fixture by direct bilinear corner weights."""

    def unit(a):
        return a / np.sqrt(np.sum(a * a, axis=-1, keepdims=True))

    dy, dx = np.gradient(grid, axis=(0, 1))
    y, x = np.indices((313, 313))
    i, j = np.minimum(y // 78, 3), np.minimum(x // 78, 3)
    py, px = y - i * 78, x - j * 78

    def expand(a):
        out = np.zeros((313, 313, 3))
        for r, c in itertools.product(range(2), repeat=2):
            numerator = (py if r else 78 - py) * (px if c else 78 - px)
            out += a[i + r, j + c] * numerator[..., None]
        return out / (78 * 78)

    normal = unit(expand(unit(np.cross(dx, dy))))
    xyz = expand(grid) + np.array(OFFSETS)[:, None, None, None] * normal
    q = xyz[..., ::-1]
    inside = ((q >= 0) & (q <= np.array(ct.shape) - 1)).all(-1)
    good = q[inside]
    expected = np.full(inside.shape, np.nan, dtype=np.float32)
    expected[inside] = map_coordinates(
        ct, good.T, order=1, prefilter=False, output=np.float64
    )
    # At an integer center ceil == floor. No zero-weight neighbor adds a key.
    lo = np.floor(good).astype(int) // 64
    hi = np.ceil(good).astype(int) // 64
    keys = set()
    affected = np.zeros(len(good), bool)
    for corner in itertools.product(range(2), repeat=3):
        ids = np.ravel_multi_index(np.where(corner, hi, lo).T, (6, 2, 6))
        keys.update(np.unique(ids).tolist())
        affected |= ids == np.ravel_multi_index((2, 1, 4), (6, 2, 6))
    unavailable = np.zeros_like(inside)
    unavailable[inside] = affected
    return (
        expected,
        {tuple(map(int, np.unravel_index(k, (6, 2, 6)))) for k in keys},
        unavailable,
    )


class StoreReference(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.surface = self.root / "directed.tifxyz"
        self.store = self.root / "project/ct.zarr"

    def render(self, name, offsets, step, allow=False, verify=None):
        root = self.root / name
        d.run(
            self.surface,
            root,
            store=self.store,
            offsets=list(offsets),
            subdivide=step,
            allow_missing=allow,
            verify_against=verify,
        )
        return root

    def compare(self, root, values, keys, missing=(), affected=None):
        report = json.loads((root / "chunks.json").read_text(encoding="utf-8"))
        for k, reference in (("required_zyx", keys), ("missing_zyx", missing)):
            self.assertEqual(sorted(map(tuple, report[k])), sorted(reference))
        state = np.where(np.isfinite(values), 2, 3).astype(np.uint8)
        if affected is not None:
            state[affected] = 4
        for name, target in (("valid", np.uint8(state == 2)), ("status", state)):
            image = tifffile.imread(root / (name + ".tif"))
            self.assertEqual(image.dtype, np.uint8)
            np.testing.assert_array_equal(image, target)
        got = tifffile.imread(root / "depth.tif")
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, values.shape)
        np.testing.assert_array_equal(np.isnan(got), state != 2)
        np.testing.assert_allclose(
            got[state == 2], values[state == 2], rtol=0, atol=2**-16
        )

    @unittest.skipUnless(
        ARCHIVE.exists(), "Requires the rescue ZIP in the release checkout"
    )
    def test_rescue(self):
        # Existing helpers authenticate the ZIP and reconstruct the full crop
        # before we delete any temporary raw blocks. No archive code is run.
        extract_example(self.root)
        grid, ct = decode_example(self.root)
        values, keys, affected = rescue_oracle(grid, ct)
        self.assertEqual(
            (len(keys), int(np.isnan(values).sum()), int(affected.sum())), (60, 574, 17)
        )
        for z, y, x in set(np.ndindex(6, 2, 6)) - keys:
            (self.store / f"{z}.{y}.{x}").unlink()
        out = self.render("partial", OFFSETS, 78)
        self.compare(out, values, keys)
        (self.store / "2.1.4").unlink()
        with self.assertRaises(ValueError):
            self.render("strict", OFFSETS, 78)
        self.assertFalse((self.root / "strict").exists())
        out = self.render("masked", OFFSETS, 78, allow=True)
        self.compare(out, values, keys, [(2, 1, 4)], affected)

    def ramp(self, keys):
        """ZYX data with a partially padded last block on all three axes."""
        self.surface.mkdir()
        self.store.mkdir(parents=True)
        (self.surface / "meta.json").write_text('{"format":"tifxyz"}')
        spec = {
            "zarr_format": 2,
            "shape": [7] * 3,
            "chunks": [4] * 3,
            "compressor": None,
            "filters": None,
            "dtype": "<u2",
            "order": "C",
            "fill_value": 0,
        }
        (self.store / ".zarray").write_text(json.dumps(spec))
        z, y, x = np.indices((8, 8, 8))
        voxels = (z * 100 + y * 10 + x).astype("<u2")
        for key in keys:
            block = voxels[tuple(slice(4 * k, 4 * k + 4) for k in key)]
            (self.store / ".".join(map(str, key))).write_bytes(block.tobytes())

    def plane(self, high):
        y, x = np.indices((2, 2), dtype=np.float32) + high - 1
        for name, g in zip("xyz", (x, y, np.full_like(x, high)), strict=True):
            tifffile.imwrite(self.surface / (name + ".tif"), g)
        return 100 * high + 10 * y + x

    def test_exact_centers(self):
        # Last center of the first block and of the entire uneven volume.
        keys = {(0, 0, 0), (1, 1, 1)}
        self.ramp(keys)
        # Keep all four XY combinations in a single key per run.
        for value, key in ((3, (0, 0, 0)), (6, (1, 1, 1))):
            expected = self.plane(value)
            out = self.render(f"edge-{value}", [0], 1)
            self.compare(out, expected[None], {key})

    def test_one_ulp_across_boundary(self):
        # The next representable Z has positive weight in another block,
        # even when the rounded float32 intensity would be unchanged.
        self.ramp({(0, 0, 0)})
        plane = self.plane(3)
        out = self.render("epsilon", [0, float(np.spacing(3.0))], 1, allow=True)
        affected = np.zeros((2, 2, 2), dtype=bool)
        affected[1] = True
        self.compare(
            out, np.stack([plane, plane]), {(0, 0, 0), (1, 0, 0)}, [(1, 0, 0)], affected
        )

    def test_crossing_and_damage(self):
        keys = set(np.ndindex(2, 2, 2))
        self.ramp(keys)
        self.plane(4)
        offsets = (-1, -0.5, 0)
        z, y, x = np.indices((3, 3, 3), dtype=float) * 0.5 + 3
        values = 100 * z + 10 * y + x
        out = self.render("crossing", offsets, 2)
        self.compare(out, values, keys)
        chunk = self.store / "1.1.1"
        payload = chunk.read_bytes()
        # An equal-length change is legal raw data without a prior receipt.
        # First establish that an unmodified replay accepts the same receipt.
        receipt = out / "chunks.json"
        replay = self.render("same", offsets, 2, verify=receipt)
        self.compare(replay, values, keys)
        chunk.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
        with self.assertRaises(ValueError):
            self.render("mutated", offsets, 2, verify=receipt)
        self.assertFalse((self.root / "mutated").exists())
        chunk.unlink()
        mask = (z > 3) & (y > 3) & (x > 3)
        out = self.render("gap", offsets, 2, allow=True)
        self.compare(out, values, keys, [(1, 1, 1)], mask)
        for k, damaged in enumerate((payload[:-1], payload + b"\x00")):
            chunk.write_bytes(damaged)
            for allow in (False, True):
                name = f"size-{k}-{allow}"
                with self.assertRaises(ValueError):
                    self.render(name, offsets, 2, allow)
                self.assertFalse((self.root / name).exists())


if __name__ == "__main__":
    unittest.main()
