# SPDX-License-Identifier: MIT
"""Offline standard-library checks for a calibrated bounded TIFF stack."""

import hashlib
import json
import unittest
from pathlib import Path
from struct import unpack_from
from tempfile import TemporaryDirectory

import bounded_ct as bc
import bounded_tiff as bt
import range_recovery as rr


class BoundedTIFF(unittest.TestCase):
    def setUp(self):
        self.cube = bc.fixture()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name).resolve() / "stack"
        self.image = self.dest / "cube.tif"

    def test_export(self):
        record = bt.export(self.cube, self.dest)
        data = self.image.read_bytes()
        side = (self.dest / "offset.json").read_bytes()
        self.assertEqual(data, bt.tiff(self.cube))
        self.assertEqual(side, bt.sidecar(self.cube))
        self.assertEqual(record, json.loads(side))
        self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(data[-(64**3) :], self.cube.data)
        self.assertEqual(record["sha256_zyx_c_uint8"], self.cube.sha256)
        self.assertEqual(record["origin_zyx"], [3328, 2112, 3392])
        self.assertEqual(record["last_zyx_inclusive"], [3391, 2175, 3455])
        self.assertEqual(record["spacing_um_zyx"], [8.64] * 3)
        self.assertEqual(
            record["pixel"],
            {
                "page": 30,
                "x": 31,
                "y": 27,
                "global_zyx": [3357, 2139, 3423],
                "raw": 72,
            },
        )
        self.assertEqual(
            record["lower_corner"],
            {
                "page": 30,
                "x": 31,
                "y": 26,
                "global_zyx": [3357, 2138, 3423],
                "raw": 20,
            },
        )
        self.assertEqual(record["vertex"]["trilinear"], 66.84953262988711)

    def test_directory_chain(self):
        data = bt.tiff(self.cube)
        self.assertEqual(data[:4], b"II*\x00")
        link = unpack_from("<I", data, 4)[0]
        for z in range(64):
            count = unpack_from("<H", data, link)[0]
            fields = [
                unpack_from("<HHII", data, link + 2 + 12 * i) for i in range(count)
            ]
            tags = {tag: value for tag, _, _, value in fields}
            self.assertEqual(list(tags), sorted(tags))
            self.assertEqual((tags[256], tags[257], tags[258]), (64, 64, 8))
            self.assertEqual((tags[259], tags[262], tags[277], tags[339]), (1, 1, 1, 1))
            self.assertEqual((tags[278], tags[279], tags[296]), (64, 4096, 1))
            for tag in (282, 283):
                self.assertEqual(unpack_from("<II", data, tags[tag]), (25, 216))
            if z == 0:
                desc = data[tags[270] :].split(b"\0", 1)[0].splitlines()
                for value in (b"images=64", b"slices=64", b"unit=um", b"spacing=8.64"):
                    self.assertIn(value, desc)
            start = tags[273]
            self.assertEqual(start, len(data) - 64**3 + z * 4096)
            self.assertEqual(
                data[start : start + 4096], self.cube.data[z * 4096 : (z + 1) * 4096]
            )
            link = unpack_from("<I", data, link + 2 + 12 * count)[0]
        self.assertEqual(link, 0)

    def test_existing_directory(self):
        self.dest.mkdir()
        self.image.write_bytes(b"keep")
        with self.assertRaises((OSError, rr.Refused)):
            bt.export(self.cube, self.dest)
        self.assertEqual(self.image.read_bytes(), b"keep")
        self.assertFalse((self.dest / "offset.json").exists())

    def test_cannot_shift_or_change_data(self):
        for name, bad in (("origin_zyx", (0, 0, 0)), ("data", bytes(bc.N))):
            with self.subTest(name=name):
                cube = bc.Cube(self.cube.key, self.cube.data)
                object.__setattr__(cube, name, bad)
                with self.assertRaises(rr.Refused):
                    bt.export(cube, self.dest)
                self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
