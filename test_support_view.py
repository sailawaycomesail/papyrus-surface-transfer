# SPDX-License-Identifier: MIT
"""Offline evidence checks and boundary fixtures for the CT review."""

import base64
import unittest
import zlib
from io import BytesIO

import numpy as np
from PIL import Image

import support_view as v


class TestModel(unittest.TestCase):
    def setUp(self):
        self.row = {
            "segment": "20250902170447",
            "center_rc": [108, 69],
            "mode": "stress",
            "shift_y": -3,
            "reference_shift_y": -4,
            "status": "extended",
            "selection": "targeted",
        }
        self.zero = np.zeros(v.SHAPE, "u1")

    def test_zero_is_a_valid_byte(self):
        a = self.zero.copy()
        b = a.copy()
        c = a.copy()
        m = np.zeros_like(a, bool)
        m[4, 311, 310:] = True
        c[4, 311, 310] = 240
        b[4, 311, 310] = 239
        a[1, 77, 230] = 255
        c[1, 77, 230] = 1
        b[1, 77, 230] = 255
        stats = v.summary((a, b, c, m))
        self.assertEqual(
            (stats["n"], stats["changed"], stats["remaining"], stats["zeros"]),
            (2, 1, 1, 1),
        )
        self.assertEqual(
            (stats["worst"], stats["residual"], stats["maximum"]), (240, 1, 254)
        )
        self.assertEqual(v.focus(stats), (4, 311, 310))
        self.assertEqual(v.corner(311), 288)
        self.assertEqual(v.corner(0), 0)

    def test_reversible_unsigned_arithmetic(self):
        rng = np.random.default_rng(7)
        z = rng.integers(0, 256, (3, *v.SHAPE), dtype="u1")
        m = z[0] > 200
        inputs = (*z, m)
        body = v.block(inputs)
        self.assertEqual(len(body), 1521000)
        for got, want in zip(v.unpack(body), inputs, strict=True):
            np.testing.assert_array_equal(got, want)
        with self.assertRaises(ValueError):
            v.unpack(body[:-1])
        with self.assertRaises(ValueError):
            v.block((z[0].astype("f4"), z[1], z[2], m))
        with self.assertRaises(ValueError):
            v.block((*z, m.astype("u1")))

    def test_selection_and_ties(self):
        z = self.zero
        m = np.zeros_like(z, bool)
        self.assertEqual(v.focus(v.summary((z, z, z, m))), (2, 156, 156))
        m[3, 0, 0] = True
        m[0, 311, 311] = True
        self.assertEqual(v.focus(v.summary((z, z, z, m))), (0, 311, 311))
        np.testing.assert_array_equal(
            v.window(np.arange(256, dtype="u1")), np.arange(256)
        )

    def test_reject_malformed_inputs(self):
        z = self.zero[None]
        m = np.ones_like(z, bool)
        with self.assertRaises(ValueError):
            v.prepare([dict(self.row, status="unchanged")], (z, z, z, m))
        with self.assertRaises(ValueError):
            v.prepare([self.row, self.row], (z, z, z, m))
        for key, value in (
            ("segment", "<script>"),
            ("mode", "unrecognized"),
            ("shift_y", 0),
            ("center_rc", [True, 42]),
            ("selection", "secret"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                v.clean(dict(self.row, **{key: value}))
        self.assertEqual(v.clean(dict(self.row, extra="internal")), self.row)


class TestDistributed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.arrays = v.load()
        cls.model = v.release()

    def test_all_comparisons(self):
        self.assertEqual(self.model["source"], v.SOURCE)
        for i, case in enumerate(self.model["cases"]):
            got = v.unpack(
                zlib.decompress(base64.b64decode(case["data"], validate=True))
            )
            for a, b in zip(got, self.arrays, strict=True):
                np.testing.assert_array_equal(a, b[i])
            tight, extended, shifted, mask = got
            err1, err2 = [
                np.abs(x.astype(int) - shifted.astype(int)) for x in (tight, extended)
            ]
            self.assertEqual(case["changed"], np.sum(err1[mask] != 0))
            self.assertEqual(case["remaining"], np.sum(err2[mask] != 0))
            self.assertEqual(case["maximum"], int(np.max(err2)))
            self.assertEqual(
                [p["n"] for p in case["planes"]], np.sum(mask, axis=(1, 2)).tolist()
            )
            if mask.any():
                pt = v.focus(case)
                self.assertTrue(mask[pt])
                self.assertEqual(err1[pt], err1[mask].max())

    def test_omissions(self):
        omitted = self.model["omitted"]
        self.assertEqual(len(omitted), 6)
        self.assertEqual(
            sorted((d["mode"], d["outside"]) for d in omitted if d["blocked"]),
            [("directed", 5), ("saved", 149)],
        )
        self.assertEqual(
            sorted(d["outside"] for d in omitted if not d["blocked"]),
            [0, 0, 1999, 2590],
        )
        self.assertEqual(len(self.model["cases"]), 18)

    def test_featured(self):
        self.assertEqual(self.model["featured"]["directed"], self.model["first"])
        for mode, pt, values in (
            ("directed", (4, 91, 311), [0, 134, 134]),
            ("saved", (4, 78, 311), [102, 133, 133]),
        ):
            i = self.model["featured"][mode]
            self.assertEqual(v.focus(self.model["cases"][i]), pt)
            self.assertEqual([int(a[(i, *pt)]) for a in self.arrays[:3]], values)

    def test_artifacts(self):
        page = v.page(self.model)
        self.assertEqual(page, (v.ROOT / "view.html").read_bytes())
        self.assertIn(b"connect-src 'none'", page)
        for token in (
            b"<iframe",
            b"<script src",
            b"fetch(",
            b"file://",
            b"__PACKETS__",
        ):
            self.assertNotIn(token, page)
        png = v.preview(self.model)
        self.assertEqual(png, (v.ROOT / "preview.png").read_bytes())
        with Image.open(BytesIO(png)) as im:
            self.assertEqual(im.size, (1440, 824))
            self.assertEqual(im.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
