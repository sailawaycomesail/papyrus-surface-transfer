# SPDX-License-Identifier: MIT
"""Offline TIFF comparison tests. All pixels and sidecars are synthetic."""

import base64
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import villa_compare as vc


class LocalComparison(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b = (Path(folder.name) / k for k in ("first.tif", "second.tif"))
        self.values = np.arange(39 * 61, dtype="u1").reshape(39, 61)
        self.write(self.a, self.values, tile=(16, 16))
        self.write(self.b, 255 - self.values, rowsperstrip=7)

    @staticmethod
    def write(file, array, **kwargs):
        args = {"compression": "lzw", "photometric": "minisblack", "metadata": None}
        tifffile.imwrite(file, array, **(args | kwargs))

    @staticmethod
    def side(file, row=12, col=28, **kwargs):
        meta = {
            "parent_grid_retained": True,
            "input": "private-geometry.zarr",
            "parent_shape_yx": [100, 130],
            "input_resolution": "0",
            "roi_row_start_stop_col_start_stop": [row, row + 39, col, col + 61],
        }
        file.with_suffix(".tif.roi.json").write_text(json.dumps(meta | kwargs))

    def test_tile_strip_last_pixel_manual_origin(self):
        for crop in [(51, 72, 39, 61), (66, 102, 24, 31), (89, 132, 1, 1)]:
            first, second, box, starts, checked = vc.maps(
                self.a, self.b, crop=crop, origin=[51, 72]
            )
            r, c, h, w = crop
            expected = self.values[r - 51 : r - 51 + h, c - 72 : c - 72 + w]
            np.testing.assert_array_equal(first, expected)
            np.testing.assert_array_equal(second, 255 - expected)
            self.assertEqual((box, starts, checked), (crop, [(51, 72)] * 2, False))

    def test_intersection(self):
        self.side(self.a)
        self.side(self.b, 20, 16)
        first, second, box, starts, checked = vc.maps(self.a, self.b)
        self.assertEqual(
            (box, starts, checked), ((20, 28, 31, 49), [(12, 28), (20, 16)], True)
        )
        np.testing.assert_array_equal(first, self.values[8:, :49])
        np.testing.assert_array_equal(second, 255 - self.values[:31, 12:])
        with self.assertRaisesRegex(ValueError, "override"):
            vc.maps(self.a, self.b, origin=[12, 28])
        with self.assertRaisesRegex(ValueError, "outside"):
            vc.maps(self.a, self.b, crop=[19, 28, 1, 1])

    def test_mismatched_sidecars(self):
        self.side(self.a)
        with self.assertRaisesRegex(ValueError, "Only one"):
            vc.maps(self.a, self.b)
        for change in [
            {"input": "elsewhere"},
            {"input_resolution": 1},
            {"parent_grid_retained": False},
            {"parent_shape_yx": [100, 131]},
            {"row": 60},
            {"col": 100},
            {"roi_row_start_stop_col_start_stop": [False, 39, 1, 62]},
            {"roi_row_start_stop_col_start_stop": [1, 39, 2, 62]},
        ]:
            self.side(self.b, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                vc.maps(self.a, self.b)

    def test_incompatible_files(self):
        for values, options in [
            (self.values[:, :-1], {}),
            (self.values, {"compression": None}),
            (self.values.astype("u2"), {}),
            (np.stack([self.values] * 2), {}),
            (np.stack([self.values] * 3, axis=-1), {"photometric": "rgb"}),
            (self.values, {"extratags": [(274, "H", 1, 6, False)]}),
        ]:
            self.write(self.b, values, **options)
            with (
                self.subTest(options=options, shape=values.shape),
                self.assertRaises(ValueError),
            ):
                vc.maps(self.a, self.b)

    def test_limits_and_untouched_tiles(self):
        with patch.object(vc, "MAX_PIXELS", 4):
            with self.assertRaisesRegex(ValueError, "smaller"):
                vc.maps(self.a, self.b)
            vc.maps(self.a, self.b, crop=[0, 0, 2, 2])
        self.a.write_bytes(self.a.read_bytes()[:-1])
        # The missing final byte lies outside this crop. No other tiles are decoded.
        vc.maps(self.a, self.b, crop=[0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            vc.maps(self.a, self.b)

    def test_portable_html(self):
        for file in [self.a, self.b]:
            self.side(file)
        name = "</script><script>x"
        raw = vc.build(self.a, self.b, names=(name, "Test")).decode()
        for token in ["private-geometry", "first.tif", name, "__DATA__", "__VIEWER__"]:
            self.assertNotIn(token, raw)
        packed = raw.split('<script id="source" type="application/json">')[1].split(
            "</script>"
        )[0]
        data = json.loads(packed)
        self.assertEqual(data["names"], [name, "Test"])
        self.assertEqual(data["frame"], "parent")
        for encoded, original in zip(
            data["maps"], (self.values, 255 - self.values), strict=True
        ):
            self.assertEqual(base64.b64decode(encoded), original.tobytes())

    def test_no_overwrite(self):
        argv = ["villa_compare.py", str(self.a), str(self.b), "-o", str(self.a)]
        before = self.a.read_bytes()
        with (
            patch("sys.argv", argv),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as result,
        ):
            vc.main()
        self.assertEqual(result.exception.code, 2)
        self.assertEqual(before, self.a.read_bytes())


if __name__ == "__main__":
    unittest.main()
