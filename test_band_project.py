# SPDX-License-Identifier: MIT
"""Offline round trips and damage checks for VC3D crop volumes."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from band_guard import build, save, write_json
from band_project import ROLES, main, metadata, prepare, verify


class VolumeViews(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.saved = self.root / "saved"
        self.views = self.root / "views"
        raw = np.broadcast_to(
            np.arange(1, 44, dtype="u2")[:, None, None], (43, 128, 128)
        ).copy()
        observed = raw.astype("u1")
        observed[16:27] = 0
        self.arrays, self.report = build(
            observed,
            raw,
            origin=[1000, 80, 90],
            start=1016,
            stop=1027,
            pitch=3.2,
            name="Synthetic",
            credit="Synthetic for tests",
            low=0,
            width=255,
            simulated=True,
        )

    def test_native_writer_and_tiff_only_agree_after_move(self):
        save(self.saved, self.arrays, self.report)
        with redirect_stdout(StringIO()):
            main([str(self.saved), str(self.views)])
            main([str(self.views), "--verify"])
        other = self.root / "direct"
        save(other, self.arrays, self.report, zarr=True)
        self.assertEqual(verify(other), self.report)
        moved = self.views.rename(self.root / "moved folder")
        self.assertEqual(verify(moved), self.report)
        self.assertEqual(
            {p.name for p in moved.iterdir()},
            {"report.json", "published.zarr", "support.zarr", "restored.zarr"},
        )
        for path in moved.rglob("*"):
            if path.is_file():
                self.assertEqual(
                    path.read_bytes(), (other / path.relative_to(moved)).read_bytes()
                )
        ids = set()
        for key in ROLES:
            folder = moved / (key + ".zarr")
            doc = json.loads((folder / "meta.json").read_bytes())
            self.assertEqual(doc["voxelsize"], 3.2)
            self.assertEqual(doc["max"], 1 if key == "support" else 255)
            self.assertEqual(doc["slices"], 43)
            ids.add(doc["uuid"])
            chunk = np.fromfile(folder / "0/1.0.0", dtype="u1").reshape(32, 128, 128)
            np.testing.assert_array_equal(chunk[:11], self.arrays[key][32:])
            self.assertFalse(chunk[11:].any())
        self.assertEqual(len(ids), 3)
        shifted = dict(self.report, origin_zyx=[1000, 80, 91])
        self.assertNotIn(metadata(shifted, "published")["uuid"], ids)

    def test_incorrect_pitch_and_missing_chunk(self):
        save(self.views, self.arrays, self.report, zarr=True)
        path = self.views / "support.zarr/meta.json"
        sidecar = json.loads(path.read_bytes())
        write_json(path, dict(sidecar, auxiliary="extra"))
        self.assertEqual(verify(self.views), self.report)
        write_json(path, dict(sidecar, voxelsize=0))
        with self.assertRaisesRegex(ValueError, "pitch"):
            verify(self.views)
        write_json(path, sidecar)
        (self.views / "published.zarr/0/0.0.0").unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.views)

    def test_payload_and_padding(self):
        save(self.views, self.arrays, self.report, zarr=True)
        path = self.views / "restored.zarr/0/1.0.0"
        raw = path.read_bytes()
        for position, reason in ((-1, "padding"), (0, "hash")):
            block = bytearray(raw)
            block[position] ^= 1
            path.write_bytes(block)
            with self.assertRaisesRegex(ValueError, reason):
                verify(self.views)

    def test_refuse_bad_input_and_output_collisions(self):
        save(self.saved, self.arrays, self.report)
        with self.assertRaises(FileExistsError):
            prepare(self.saved, self.saved)
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare(self.saved, self.saved / "nested")
        (self.saved / "support.tif").write_bytes(
            (self.saved / "published.tif").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "support"):
            prepare(self.saved, self.views)
        self.assertFalse(self.views.exists())


if __name__ == "__main__":
    unittest.main()
