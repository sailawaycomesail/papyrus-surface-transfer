# SPDX-License-Identifier: MIT
"""Offline CT viewer input, packing, provenance and output tests."""

import base64
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
import zlib
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import band_view as view


def decode(meta, payload):
    """Decode by absolute byte offsets, including same-byte assignments."""
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    shape = tuple(meta["shape_zyx"])
    n = int(np.prod(shape))
    before = np.frombuffer(raw, np.uint8, n).reshape(shape)
    bits = np.frombuffer(raw, np.uint8, n // 8, n)
    mask = np.unpackbits(bits, bitorder="little").reshape(shape)
    after = before.copy()
    after[mask == 1] = np.frombuffer(raw, np.uint8, offset=n + n // 8)
    return before, after, mask


class BandView(unittest.TestCase):
    def setUp(self):
        self.report = {
            "origin_zyx": [7315, 20, 1024],
            "pitch_um": 2.6,
            "span": [7316, 7319],
            "name": "Sample",
            "simulated": False,
            "credit": "Local fixture",
            "extra": "do-not-publish",
        }
        data = np.arange(5 * 128 * 128, dtype=np.uint8).reshape(5, 128, 128)
        support = np.zeros_like(data)
        support[1:4, 11:45, 5::7] = 1
        patched = data.copy()
        patched[support == 1] ^= 207
        patched[2, 11, 5] = data[2, 11, 5]
        self.arrays = (data, patched, support)

    def write(self, folder):
        (folder / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
        for k, a in zip(view.NAMES, self.arrays, strict=True):
            tifffile.imwrite(folder / (k + ".tif"), a, photometric="minisblack")

    def test_sparse_roundtrip(self):
        meta, payload = view.encode(self.report, self.arrays)
        self.assertEqual(meta["changed"] + 1, meta["replaced"])
        self.assertNotIn("extra", meta)
        for k, a, b in zip(view.NAMES, self.arrays, decode(meta, payload), strict=True):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(meta["sha256"][k], sha256(b.tobytes()).hexdigest())

    def test_template_and_privacy(self):
        self.report["credit"] = "</script><img src=x> & @@APP@@ @@PACK@@"
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.write(folder)
            page = view.build(folder)
            self.assertNotIn(b"do-not-publish", page)
            self.assertNotIn(b"<img src=x>", page)
            text = re.search(rb'<script id="meta"[^>]*>(.*?)</script>', page)[1]
            self.assertEqual(json.loads(text)["credit"], self.report["credit"])
            self.assertIn(b"connect-src 'none'", page)
            with self.assertRaisesRegex(ValueError, "Wrong bundled"):
                view.build(folder, bundled=True)

    def test_consistency(self):
        for index, pos, value in [
            (2, (4, 4, 4), 1),
            (2, (2, 11, 5), 255),
            (1, (0, 1, 1), 71),
            (2, (2, 11, 12), 0),
        ]:
            with self.subTest(index=index, pos=pos):
                arrays = [a.copy() for a in self.arrays]
                arrays[index][pos] = value
                with self.assertRaises(ValueError):
                    view.encode(self.report, arrays)
        with self.assertRaises(ValueError):
            view.encode(self.report, [*self.arrays[:2], self.arrays[-1][1:]])

    def test_input_shape_and_type(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.tif"
            for data in (
                np.zeros((129, 128), np.uint8),
                np.zeros((128, 128), np.uint16),
                np.zeros((1025, 1, 1), np.uint8),
            ):
                tifffile.imwrite(p, data, photometric="minisblack")
                with self.assertRaises(ValueError):
                    view.read_tiff(p)
            tifffile.imwrite(p, self.arrays[0], photometric="miniswhite")
            with self.assertRaises(ValueError):
                view.read_tiff(p)

    def test_bad_metadata(self):
        for key, bad in (
            ("span", [7316, 7316]),
            ("span", [7314, 7316]),
            ("span", [7317, 7321]),
            ("pitch_um", float("nan")),
            ("pitch_um", 0),
            ("pitch_um", True),
            ("origin_zyx", [7315, True, 9]),
            ("origin_zyx", [7315, -2, 1]),
            ("name", ""),
            ("credit", None),
            ("simulated", "false"),
        ):
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                view.encode({**self.report, key: bad}, self.arrays)

    def test_depth_limits(self):
        for d in (1, 1024):
            a = np.zeros((d, 128, 128), np.uint8)
            info = {**self.report, "span": [7315, 7315 + d]}
            meta, _ = view.encode(info, (a, a, a))
            self.assertEqual(meta["replaced"], 0)
            self.assertEqual(meta["shape_zyx"], [d, 128, 128])

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            target = folder / "note.html"
            target.write_bytes(b"unchanged")
            with (
                patch.object(sys, "argv", ["band_view.py", d, "--out", str(target)]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                view.main()
            self.assertEqual(err.exception.code, 2)
            self.assertEqual(target.read_bytes(), b"unchanged")

    def test_example(self):
        meta, payload = view.inputs(view.EXAMPLE)
        self.assertEqual(meta["sha256"], view.CHECK)
        self.assertTrue(meta["simulated"])
        self.assertEqual(meta["origin_zyx"], [12789, 3088, 3833])
        self.assertEqual(meta["span"], [12849, 12945])
        self.assertEqual((meta["replaced"], meta["changed"]), (1572864, 1572756))
        self.assertEqual(
            [int(a[108, 64, 64]) for a in decode(meta, payload)], [0, 41, 1]
        )


if __name__ == "__main__":
    unittest.main()
