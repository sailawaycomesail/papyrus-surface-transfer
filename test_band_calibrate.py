# SPDX-License-Identifier: MIT
"""Synthetic uint16/uint8 cases for the offline calibration helper."""

from __future__ import annotations

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from band_calibrate import fit, main


def ramp(low=7100, width=23500):
    x = np.arange(65536, dtype=np.uint16).reshape(4, 128, 128)
    y = np.clip((x.astype(np.int64) - low) * 255 // width, 0, 255)
    return x, y.astype(np.uint8)


class Calibration(unittest.TestCase):
    def test_unique_and_clipped(self):
        for pair in ((7100, 23500), (0, 65535), (100, 488), (21796, 43739)):
            x, y = ramp(*pair)
            self.assertEqual(fit(x, y), pair)

    def test_mask_and_strided_big_endian_input(self):
        x, y = ramp()
        y[(x % 19) == 5] = 0
        y[-1] = 0
        self.assertEqual(fit(x.astype(">u2").T, y.T), (7100, 23500))

    def test_ambiguity_even_on_complete_ramp(self):
        x, y = ramp(1234, 255)
        _, same = ramp(1233, 256)
        np.testing.assert_array_equal(y, same)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            fit(x, y)

    def test_insufficient(self):
        x = np.arange(10, dtype=np.uint16)
        for code in (0, 40, 255):
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                fit(x, np.full(x.shape, code, np.uint8))

    def test_inconsistent_and_ambiguous(self):
        for raw, codes, reason in [
            ([1000, 2000], [42, 84], "Ambiguous"),
            ([2000, 2000], [18, 19], "Inconsistent"),
            ([4000, 4110], [255, 78], "Inconsistent"),
            ([0, 5000], [3, 17], "Inconsistent"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                fit(np.array(raw, np.uint16), np.array(codes, np.uint8))

    def test_no_outlier_trimming(self):
        x, y = ramp()
        y = y.copy()
        y.ravel()[18435] = 217
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            fit(x, y)

    def test_shape_and_type(self):
        x, y = ramp()
        for a, b in [
            (x.astype("i2"), y),
            (x, y.astype("f4")),
            (x, y[0]),
            (x[:0], y[:0]),
            (x, np.ma.array(y)),
            (x.tolist(), y),
        ]:
            with self.assertRaises(ValueError):
                fit(a, b)

    def test_cli_local_and_no_clobber(self):
        with TemporaryDirectory() as tmp:
            a, b, o = (Path(tmp) / n for n in ("src.npy", "seen.npy", "law.json"))
            x, y = ramp()
            np.save(a, x)
            np.save(b, y)
            args = [str(a), str(b)]
            with redirect_stdout(StringIO()) as stream:
                main(args)
            expected = {"low": 7100, "width": 23500}
            self.assertEqual(json.loads(stream.getvalue()), expected)
            args.extend(["--out", str(o)])
            main(args)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(json.loads(o.read_text()), expected)


if __name__ == "__main__":
    unittest.main()
