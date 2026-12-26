# SPDX-License-Identifier: MIT
"""Offline tests using the released templates and the smallest local CT crop."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import field_project
import field_return
import field_starter as starter
import numpy as np
from project_check import members, project

SAMPLE = "PHerc1447"
SEGMENT = "20250502180708"


class TestStarters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "fresh"
        self.cache = self.tmp / "cache"

    def build(self):
        return starter.build(SAMPLE, SEGMENT, self.out, self.cache)

    def crop(self):
        root = self.tmp / "crop"
        members(starter.ARCHIVE.with_name("PHerc1447-small.zip"), root)
        data = json.loads((root / "field.json").read_bytes())
        return field_return.volume(root, data)

    def test_archive_all_94(self):
        self.assertEqual(starter.verify(), 94)
        rows = starter.list_starters()
        self.assertEqual(Counter(d["local_shape_rc"][0] for d in rows), {5: 1, 9: 93})
        self.assertEqual({d["sample"] for d in rows}, set(starter.SAMPLES))
        self.assertEqual(sum(int(np.prod(d["shape_zyx"])) for d in rows), 623529984)
        # Decode each current store head independently of the field builder.
        with ZipFile(starter.ARCHIVE) as z:
            for d in rows:
                name = d["sample"]
                key = f"{name}/{d['segment']}/"
                folder = self.tmp / d["segment"]
                folder.mkdir()
                for filename in (name + ".vcproj", "surfaces.vcobj"):
                    (folder / filename).write_bytes(z.read(key + filename))
                project(folder, name, "ct.zarr", d["volume"], False)
                xyz, meta = field_return.read_store(folder / "surfaces.vcobj", d)
                self.assertEqual(meta["scale"], d["scale"])
                self.assertTrue((xyz >= 0).all() and (xyz < d["shape_zyx"][::-1]).all())

    def test_archive_changed(self):
        changed = self.tmp / "changed.zip"
        changed.write_bytes(starter.ARCHIVE.read_bytes() + b"extra")
        with (
            patch.object(starter, "ARCHIVE", changed),
            self.assertRaisesRegex(ValueError, "Wrong starters"),
        ):
            self.build()
        self.assertFalse(self.out.exists())

    def test_bad_address(self):
        with patch.object(field_project, "build") as build:
            for sample, segment in (("PHerc0139", SEGMENT), (SAMPLE, "../" + SEGMENT)):
                with self.assertRaises(ValueError):
                    starter.build(sample, segment, self.out, self.cache)
            build.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_offline_default(self):
        with (
            patch(
                "requests.Session.get", side_effect=AssertionError("unexpected HTTP")
            ),
            self.assertRaisesRegex(FileNotFoundError, "--fetch"),
        ):
            self.build()
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_new_directory(self):
        with self.assertRaisesRegex(ValueError, "cache outside"):
            starter.build(SAMPLE, SEGMENT, self.out, self.out / "ranges")
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            self.build()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_dangling_link(self):
        try:
            self.out.symlink_to(self.tmp / "missing", target_is_directory=True)
        except OSError:
            self.skipTest("Cannot create a temporary symlink on this platform")
        with self.assertRaisesRegex(ValueError, "new output"):
            self.build()
        self.assertTrue(self.out.is_symlink())

    def test_small_real_field(self):
        # Substitute only the cropped source bytes, avoiding a public range fetch.
        with patch.object(field_project, "acquire", return_value=self.crop()) as obtain:
            d = self.build()
        self.assertIs(obtain.call_args.args[-1], False)
        self.assertEqual(d["center_rc"], [10, 64])
        self.assertEqual(d["local_shape_rc"], [5, 5])
        for name in ("PHerc1447.vcproj", "surfaces.vcobj", "field.json"):
            self.assertEqual(
                (self.out / name).read_bytes(), (self.tmp / "crop" / name).read_bytes()
            )
        _, parent, _, local = field_return.load_field(self.out)
        xyz, meta = field_return.read_store(self.out / "surfaces.vcobj", d)
        self.assertEqual(local.tobytes(), xyz.tobytes())
        xyz = xyz.copy()
        xyz[..., 2] += 0.5
        with self.assertRaisesRegex(ValueError, "--include-rim"):
            field_return.apply(d, parent, local, xyz, meta)
        _, info = field_return.apply(d, parent, local, xyz, meta, include_rim=True)
        self.assertEqual(info["changed"], 25)

    def test_wrong_ct(self):
        bad = self.crop()
        bad.flat[0] ^= 1
        with (
            patch.object(field_project, "acquire", return_value=bad),
            self.assertRaisesRegex(ValueError, "CT differs"),
        ):
            self.build()
        self.assertEqual(set(self.tmp.iterdir()), {self.tmp / "crop"})

    def test_wrong_store_geometry(self):
        read = field_return.read_store

        def changed(*args):
            xyz, meta = read(*args)
            xyz = xyz.copy()
            xyz[0, 0, 2] += 0.5
            return xyz, meta

        with (
            patch.object(field_project, "acquire", return_value=self.crop()),
            patch.object(field_return, "read_store", side_effect=changed),
            self.assertRaisesRegex(ValueError, "Stored controls"),
        ):
            self.build()
        self.assertEqual(set(self.tmp.iterdir()), {self.tmp / "crop"})


if __name__ == "__main__":
    unittest.main()
