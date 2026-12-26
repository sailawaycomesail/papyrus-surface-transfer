# SPDX-License-Identifier: MIT
"""Checks that do not require a Villa installation, external geometry or a model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from clearance_pair import verify
from distance_pack import KIT, ROOT, unpack_inputs
from distance_villa import occupied, patch_hits, suppress
from surface_distance import Surface


def plane(offset):
    r, c = np.indices((258, 258))
    g = np.stack((c, r, 0 * c + offset), axis=-1).astype("f4")
    return Surface(
        "test",
        "frame",
        1.0,
        1,
        (256, 256),
        (0, 0),
        (0, 0),
        1,
        g,
        np.ones((256, 256), bool),
    )


class OriginTests(unittest.TestCase):
    def test_tangency(self):
        a, b = plane(0), plane(3)
        origins = [(0, 0), (0, 64), (64, 64), (128, 128)]
        bad = patch_hits(a, b, origins, [(0, 0)], 3.0)
        self.assertEqual(bad, set(origins[:-1]))
        self.assertFalse(patch_hits(a, b, origins, [(0, 0)], 2.9999))
        self.assertEqual(patch_hits(a, b, origins, [(0, 0)], 3.32), set(origins))

    def test_offset_cell(self):
        a = plane(0)
        a.origin = (39, 12)
        a.mask = a.mask[:77, :143]
        after = suppress(a, {(0, 0), (64, 64)})
        ij = np.argwhere(after) + a.origin
        left = occupied(ij[:, 0], ij[:, 1], a.canvas)
        self.assertEqual(np.argwhere(left).tolist(), [[0, 1], [0, 2], [1, 0], [1, 2]])
        self.assertEqual(int(a.mask.sum() - after.sum()), 25 * 52 + 52 * 64)
        self.assertTrue(a.mask.all())

    def test_missing(self):
        a = plane(0)
        a.grid[127, 127] = -1
        with self.assertRaisesRegex(ValueError, "Missing geometry"):
            patch_hits(a, plane(1), [(0, 0)], [(0, 0)], 2)
        with self.assertRaisesRegex(ValueError, "boundary"):
            patch_hits(a, plane(1), [(192, 0)], [(0, 0)], 2)

    def test_ledger(self):
        result = json.loads((ROOT / "villa.json").read_bytes())
        rows = result["variants"]
        near = result["near_origins_rc"]
        self.assertEqual(len(near), len(set(map(tuple, near))))
        self.assertEqual(
            rows["original"]["patches"] - len(near), rows["origin"]["patches"]
        )
        self.assertEqual(near, sorted(near))
        self.assertTrue(all(n % 64 == 0 for pair in near for n in pair))
        self.assertEqual(
            [
                rows[k]["near_patches"]
                for k in ("original", "center", "lattice", "context", "origin")
            ],
            [69, 68, 0, 0, 0],
        )

    def test_sample(self):
        names = ["train.json", "train.tif", "reserve.json", "reserve.tif"]
        names += [
            k + ".tifxyz/" + file
            for k in ["w023", "w028"]
            for file in ["x.tif", "y.tif", "z.tif", "meta.json"]
        ]
        with TemporaryDirectory() as d:
            unpack_inputs(KIT, Path(d), names)
            verify(Path(d), True)
        with ZipFile(KIT) as z:
            self.assertEqual(z.read("sample.json"), (ROOT / "sample.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
