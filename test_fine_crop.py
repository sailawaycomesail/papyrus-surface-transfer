# SPDX-License-Identifier: MIT
"""Offline tests of the native fine-crop box, identity, layout and refusal rules."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import field_return as field
import numpy as np
from local_source import digest

import fine_crop as crop


class FineCrop(unittest.TestCase):
    def setUp(self):
        job = TemporaryDirectory()
        self.addCleanup(job.cleanup)
        self.tmp = Path(job.name).resolve()
        guard = patch(
            "requests.Session.request", side_effect=AssertionError("Unexpected network")
        )
        self.blocked = guard.start()
        self.addCleanup(guard.stop)

    def test_ledger(self):
        book = crop.ledger()
        source = book["source_objects"]
        plan = source["plan"]
        self.assertEqual(plan["boxes"], [[[9835, 4176, 7830], [10219, 4416, 8166]]])
        self.assertEqual(plan["bytes_upper"], 36 * 128**3 + 241)
        self.assertEqual(len(source["sha256"]), 37)
        self.assertEqual(len(book["field_files"]), 156)
        self.assertEqual(
            book["field_files"]["field.json"]["sha256"], book["field_sha256"]
        )
        self.assertEqual(
            sum(x["bytes"] for x in book["field_files"].values()), 38002672
        )
        bad = self.tmp / "changed.json"
        bad.write_bytes(crop.INDEX.read_bytes() + b" ")
        with (
            patch.object(crop, "INDEX", bad),
            self.assertRaisesRegex(ValueError, "ledger"),
        ):
            crop.ledger()

    def test_box_order_margin_and_odd_padding(self):
        # A 49-voxel inclusive interval expands to 64. Split its 15 extra
        # voxels with seven below, eight above. Both edits enter the extent.
        points = np.zeros((3, 5, 5, 3))
        points[:] = [100, 120, 180]
        self.assertEqual(crop.envelope(points), [[149, 89, 69], [213, 153, 133]])
        points[1, 0, 0, 0] += 1.2
        points[2, -1, -1, 1] -= 0.1
        self.assertEqual(crop.envelope(points), [[149, 88, 70], [213, 152, 134]])
        for v in (np.nan, -1, 3, 14000):
            with self.subTest(v=v), self.assertRaises(ValueError):
                points[1, 0, 0, 0] = v
                crop.envelope(points)

    def _tiny(self):
        field_dir = self.tmp / "tiny"
        parent = np.full((165, 126, 3), -1, dtype="<f4")
        y, x = np.indices((5, 5), dtype="<f4")
        local = np.stack([x, y, np.ones_like(x)], axis=-1)
        parent[crop.PATCH] = local + [50, 75, 100]
        box = [[100, 75, 50], [106, 80, 57]]
        data = np.arange(210, dtype=np.uint8).reshape(6, 5, 7)
        mock = {
            "local_sha256": digest(local.tobytes()),
            "ct_sha256": digest(data.tobytes()),
            "parent_sha256": digest(parent.tobytes()),
            "credit": "synthetic",
        }
        crop._field(field_dir, parent, [0.01, 0.01], data, box, mock)
        files = {}
        for p in field_dir.rglob("*"):
            if p.is_file():
                files[p.relative_to(field_dir).as_posix()] = {
                    "bytes": p.stat().st_size,
                    "sha256": digest(p.read_bytes()),
                }
        mock.update(
            field_files=files,
            field_sha256=files["field.json"]["sha256"],
            source_objects={"plan": {"boxes": [box]}},
        )
        return field_dir, mock, data

    def test_local_frame_and_zero_padding(self):
        root, book, data = self._tiny()
        table = json.loads((root / "field.json").read_bytes())
        self.assertEqual(table["origin_xyz"], [50, 75, 100])
        self.assertEqual(table["shape_zyx"], [6, 5, 7])
        np.testing.assert_array_equal(field.volume(root, table), data)
        chunk = root / "ct.zarr/0.0.0"
        self.assertEqual(chunk.stat().st_size, 64**3)
        with patch.object(crop, "ledger", return_value=book):
            self.assertEqual(crop.verify(root)["ct_sha256"], digest(data.tobytes()))
            # Modifying a padding byte leaves all visible voxels unchanged.
            # The stored file hash must still detect that modification.
            chunk.write_bytes(chunk.read_bytes()[:-1] + b"x")
            np.testing.assert_array_equal(field.volume(root, table), data)
            with self.assertRaisesRegex(ValueError, "Changed field"):
                crop.verify(root)

    def test_only_base_subtrees(self):
        root, book, _ = self._tiny()
        (root / "surfaces.vcobj").write_bytes(b"not an input")
        with patch.object(crop, "ledger", return_value=book):
            crop.verify(root)
            (root / "parent.tifxyz/new.tif").touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                crop.verify(root)

    def test_refuse_before_fetch(self):
        ct = self.tmp / "cache"
        geometry = self.tmp / "geometry"
        for dest in (self.tmp, ct, ct / "bad", geometry, self.tmp / "missing" / "out"):
            with self.subTest(path=dest.name), self.assertRaises(ValueError):
                crop.build(ct, geometry, output=dest, fetch=True)
        with self.assertRaises(ValueError):
            crop.build(ct, geometry, compare=self.tmp / "wrong", fetch=True)
        self.assertFalse(ct.exists())
        self.assertFalse(geometry.exists())
        self.blocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
