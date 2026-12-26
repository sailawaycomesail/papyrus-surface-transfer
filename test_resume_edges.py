# SPDX-License-Identifier: MIT
"""End-aligned windows and trusted cache replay without a checkpoint."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import ink_resume as resume


class ResumeEdges(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = np.full((21, 201, 273), 48, dtype=np.float32)
        self.stack[:, 146, 171] = 0
        self.mask = np.ones_like(self.stack, dtype=np.uint8)
        self.calls = []
        self.engine = patch.object(resume, "runtime", self.fake_runtime)
        self.engine.start()
        self.addCleanup(self.engine.stop)

    def fake_runtime(self, mode, checkpoint):
        def predict(tile, ids):
            self.calls.append(tuple(ids))
            # Depend on every consumed byte and on the assigned orientations.
            data = bytes(ids) + tile[2:19].tobytes()
            seed = hashlib.sha256(data).digest()[0]
            y, x = np.indices((128, 128))
            return ((y * 3 + x * 5 + seed) % 256).astype(np.float32) / 256

        return np.ones((128, 128), dtype=np.float32), predict, {"mode": mode}

    def score(self, name, previous=None, mode="weave"):
        a, b = self.root / "ct.tif", self.root / "mask.tif"
        for path, data in ((a, self.stack), (b, self.mask)):
            tifffile.imwrite(path, data, photometric="minisblack")
        return resume.run(
            a,
            self.root / name,
            valid=b,
            mode=mode,
            reuse=self.root / previous if previous else None,
        )

    def image(self, folder, name):
        return tifffile.imread(self.root / folder / (name + ".tif"))

    def test_incremental_irregular_edges(self):
        # Width and height both need a final off-stride window.
        cover = np.zeros((201, 273), dtype=np.uint8)
        ids = []
        for iy, y in enumerate([0, 64, 73]):
            for ix, x in enumerate([0, 64, 128, 145]):
                cover[y : y + 128, x : x + 128] += 1
                if (y, x) != (0, 0):
                    ids.append((2, 7, 6, 3) if (iy + ix) % 2 else (0, 5, 4, 1))
        cover[146, 171] = 0
        self.assertEqual(cover.max(), 9)
        self.mask[2, 0, 0] = 0
        self.stack[2, 0, 0] = np.nan
        self.mask[0, 180, 11] = 0
        self.stack[0, 180, 11] = np.nan
        a = self.score("missing")
        self.assertEqual(self.calls, ids)
        self.assertEqual(a["missing_rays"], 1)
        reason = np.zeros_like(cover)
        reason[:128, :128] = 2
        reason[0, 0] = 3
        reason[146, 171] = 1
        np.testing.assert_array_equal(self.image("missing", "reason"), reason)
        np.testing.assert_array_equal(
            self.image("missing", "coverage"), np.where(reason, 0, cover)
        )
        self.mask[2, 0, 0] = 1
        self.stack[2, 0, 0] = 48
        self.stack[18, -1, -1] = 48.25  # Rounds to the existing detector byte.
        self.stack[20] = 4  # Ignored page.
        b = self.score("repair", "missing")
        self.assertEqual((b["reused"], b["evaluated"]), (11, 1))
        np.testing.assert_array_equal(self.image("repair", "coverage"), cover)
        kept = reason == 0
        np.testing.assert_array_equal(
            self.image("repair", "score")[kept], self.image("missing", "score")[kept]
        )
        self.stack[18, -1, -1] = 48.75  # Only the final flush window changes.
        c = self.score("update", "repair")
        self.assertEqual((c["reused"], c["evaluated"]), (11, 1))
        self.score("clean")
        for key in ("score", "valid", "reason", "coverage"):
            np.testing.assert_array_equal(
                self.image("clean", key), self.image("update", key)
            )

    def test_rejects_cache_damage_and_changed_mode(self):
        self.score("first")
        with self.assertRaises(ValueError):
            self.score("changed", "first", mode="single")
        data = self.root / "first/tiles/73_145.f32"
        raw = data.read_bytes()
        data.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with self.assertRaises(ValueError):
            self.score("damaged", "first")
        self.assertFalse((self.root / "damaged").exists())


if __name__ == "__main__":
    unittest.main()
