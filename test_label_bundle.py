"""The original annotation coordinates must survive packaging and transfer."""

import io
import json
import unittest
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
from ink_eval import GROUPS, SITES
from label_bundle import OUT, PACK, labels, locate, supported
from paired import read
from PIL import Image


class LabelPackage(unittest.TestCase):
    def test_cells_and_ignored_border(self):
        y, x = np.mgrid[:4, :4]
        grid = np.stack((50 + x * 20, 50 + y * 20, x * 0 + 50), -1).astype("f")
        dims = (200,) * 3
        self.assertTrue(supported(grid, dims).all())
        grid[1, 1] = -1
        ok = supported(grid, dims)
        self.assertEqual(ok.sum(), 5)
        unif = np.ones((80, 80), bool)
        result = labels(unif, unif, ok)
        self.assertTrue((result[:40, :40] == 255).all())
        self.assertEqual((result == 1).sum(), 2000)
        self.assertTrue((result[-20:] == 255).all() and (result[:, -20:] == 255).all())
        grid[3, 3] = grid[2, 2]
        self.assertFalse(supported(grid, dims)[2, 2])
        self.assertRaises(ValueError, labels, unif, unif[:60], ok)

    def test_tile_labels(self):
        data = read()
        with ZipFile(PACK) as z:
            manifest = json.loads(z.read("manifest.json"))
            self.assertEqual(manifest, json.loads((OUT / "manifest.json").read_text()))
            counts = np.zeros(2, np.int64)
            for segment, rec in manifest["segments"].items():
                for name, h in rec["sha256"].items():
                    self.assertEqual(sha256(z.read(name)).hexdigest(), h)
                with Image.open(io.BytesIO(z.read(rec["mask"]))) as im:
                    self.assertEqual(list(im.size[::-1]), rec["shape_rc"])
                    hist = np.array(im.histogram())
                    self.assertEqual(hist[2:255].sum(), 0)
                    counts += hist[:2]
                    self.assertEqual(
                        hist[:2].sum(),
                        rec["source_supervised"] - rec["dropped_supervised"],
                    )
                    for i in np.flatnonzero(GROUPS == segment):
                        r, c = np.array(SITES[i]["tile"]) * 128
                        crop = np.array(im.crop((c, r, c + 128, r + 128)))
                        np.testing.assert_array_equal(
                            crop, np.where(data["supervision"][i], data["ink"][i], 255)
                        )
            self.assertEqual(counts.tolist(), [3108641, 1914370])

    def test_lookup(self):
        ident = "20250831000000"
        rec = locate(ident, 768, 6670)
        self.assertEqual(rec["label"], 1)
        self.assertEqual(rec["volume"], "20261223220525")
        self.assertTrue(np.isfinite(rec["xyz"]).all())
        self.assertRaises(ValueError, locate, ident, 6399, 0)
        self.assertRaises(ValueError, locate, ident, -1, 1)
