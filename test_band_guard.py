# SPDX-License-Identifier: MIT
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from band_guard import build, convert, save
from band_source import Archive, SCANS


def fixture():
    raw = np.random.default_rng(62173).integers(
        0, 65536, size=(56, 128, 128), dtype="u2"
    )
    observed = convert(raw, 12240, 47200)
    observed[16:40] = 0
    return observed, raw


def trial(observed, raw, **changes):
    opts = {
        "origin": [100, 12, 9],
        "start": 116,
        "stop": 140,
        "pitch": 7.91,
        "name": "Synthetic",
        "low": 12240,
        "width": 47200,
        "credit": "Test data",
        "simulated": True,
    }
    return build(observed, raw, **{**opts, **changes})


class Protection(unittest.TestCase):
    def test_complete_domain(self):
        codes = np.arange(65536, dtype="u2")
        for low, width in [v[3:5] for v in SCANS.values()] + [(0, 65535), (65534, 1)]:
            expected = np.array(
                [min(255, max(0, (x - low) * 255 // width)) for x in range(65536)], "u1"
            )
            np.testing.assert_array_equal(convert(codes, low, width), expected)
        for args in [(-1, 1), (0, 0), (60000, 6000), (True, 64), (2, 1.5)]:
            with self.assertRaises(ValueError):
                convert(codes, *args)

    def test_preserve(self):
        m, s = fixture()
        before = m.copy()
        values, info = trial(m, s)
        np.testing.assert_array_equal(m, before)
        np.testing.assert_array_equal(values["restored"], convert(s, 12240, 47200))
        self.assertTrue(values["support"][16:40].all())
        self.assertFalse(values["support"][:16].any())
        self.assertFalse(values["support"][40:].any())
        self.assertEqual(info["span"], [116, 140])
        self.assertGreater(info["positions_from_source"], info["nonzero_from_source"])
        # A hidden spatial mask could differ despite perfect flanks. This is a view
        # of the alternate volume. There is no assertion of original mask recovery.

    def test_no_replacement_of_signal(self):
        m, s = fixture()
        for page in (16, 24, 39):
            m[page, 56, 37] = 1
            with self.assertRaisesRegex(ValueError, "contains signal"):
                trial(m, s)
            m[page, 56, 37] = 0

    def test_moved_source(self):
        m, s = fixture()
        for axis in range(3):
            for step in (-1, 1):
                with self.assertRaisesRegex(ValueError, "flanking bytes"):
                    trial(m, np.roll(s, step, axis=axis))

    def test_empty_or_constant_source(self):
        m, s = fixture()
        s[30] = 0
        with self.assertRaisesRegex(ValueError, "empty planes"):
            trial(m, s)
        s.fill(52000)
        m = convert(s, 12240, 47200)
        m[16:40] = 0
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            trial(m, s)

    def test_bad_inputs(self):
        m, s = fixture()
        for wrong in [
            {"origin": [0, 0]},
            {"origin": [1, 2, -1]},
            {"start": 115},
            {"start": 140},
            {"stop": 141},
            {"pitch": float("nan")},
            {"low": 0},
            {"name": ""},
            {"width": -1},
        ]:
            with self.assertRaises(ValueError):
                trial(m, s, **wrong)
        for a, b in [
            (m[:, 0], s[:, 0]),
            (m, s[:42]),
            (m[:, 1:], s[:, 1:]),
            (m.astype("i2"), s),
            (m, s.astype("f4")),
        ]:
            with self.assertRaises(ValueError):
                trial(a, b)

    def test_isolated_output(self):
        m, s = fixture()
        values, report = trial(m, s)
        with TemporaryDirectory() as td:
            root = Path(td)
            p = root / "saved"
            save(p, values, report, True)
            for key in ("support", "restored", "published"):
                blocks = p / (key + ".zarr") / "0"
                chunks = [
                    np.fromfile(blocks / f"{i}.0.0", "u1").reshape(32, 128, 128)
                    for i in (0, 1)
                ]
                all_planes = np.concatenate(chunks)
                np.testing.assert_array_equal(values[key], all_planes[:56])
                np.testing.assert_array_equal(
                    values[key], tifffile.imread(p / (key + ".tif"))
                )
                self.assertFalse(all_planes[56:].any())
            self.assertEqual(report, json.loads((p / "report.json").read_bytes()))
            with self.assertRaises(FileExistsError):
                save(p, values, report)
            (root / "dangling").symlink_to(root / "missing")
            with self.assertRaises(FileExistsError):
                save(root / "dangling", values, report)
            values["restored"][0, 0, 0] ^= 1
            with self.assertRaises(ValueError):
                save(root / "bad", values, report)
            self.assertFalse((root / "bad").exists())

    def test_offline_only(self):
        with TemporaryDirectory() as tmp, patch("band_source.request") as f:
            p = Path(tmp)
            a = Archive(p)
            with self.assertRaises(FileNotFoundError):
                a.plane_block("mask7", 32, 13, 13)
            (p / "mask7-.zarray").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Different source"):
                a.plane_block("mask7", 32, 13, 13)
            with self.assertRaises(FileNotFoundError):
                a.read("mask7", "33/13/13")
            self.assertFalse(f.called)

    def test_pinned_absence(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            with patch("band_source.request", return_value=b"404\n") as f:
                a = Archive(p, True)
                self.assertIsNone(a.read("mask7", "33/13/13"))
                f.assert_called_once()
            self.assertIsNone(Archive(p).read("mask7", "33/13/13"))
            (p / "mask7-33-13-13.absent").write_bytes(b"connection failure")
            with self.assertRaises(ValueError):
                a.read("mask7", "33/13/13")


if __name__ == "__main__":
    unittest.main()
