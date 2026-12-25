"""Offline acceptance checks for the continuous renderer and release receipts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import continuous
from continuous_check import checked, compare


class ContinuousExport(unittest.TestCase):
    def test_raw_tiff_page_dimensions(self):
        with tempfile.TemporaryDirectory() as d:
            for i, shape in enumerate(
                [(3, 1, 1), (3, 43, 1), (3, 1, 29), (21, 17, 1), (1, 1)]
            ):
                values = np.arange(np.prod(shape), dtype="<f4").reshape(shape)
                name = f"field{i}"
                continuous.save(
                    Path(d), name, values, "CYX" if len(shape) == 3 else "YX"
                )
                with tifffile.TiffFile(Path(d) / (name + ".tif")) as f:
                    self.assertEqual(len(f.pages), shape[0] if len(shape) == 3 else 1)
                    for page in f.pages:
                        self.assertEqual(
                            (page.imagelength, page.imagewidth), shape[-2:]
                        )

    def test_published_crop(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("continuous.prepare", side_effect=AssertionError("CT requested")),
        ):
            out = Path(d) / "off"
            meta = continuous.extract("w016", (1013, 1654), (27, 29), out, saved=True)
            self.assertEqual(meta["source_field"], "w016-fresh-1")
            self.assertEqual(meta["supported_pixels"], 27 * 29)
            self.assertEqual(json.loads((out / "map.json").read_bytes()), meta)
            self.assertIn(b"Local export", (out / "review.html").read_bytes())
            with np.load(continuous.ROOT / "w016-fresh-1.npz", allow_pickle=False) as f:
                for src, dst in [
                    ("ct", "surface"),
                    ("isolated", "isolated"),
                    ("blended", "score"),
                    ("spread", "spread"),
                ]:
                    np.testing.assert_array_equal(
                        tifffile.imread(out / (dst + ".tif")), f[src][53:80, 54:83]
                    )
            self.assertEqual(tifffile.imread(out / "xyz.tif").shape, (3, 27, 29))
            self.assertTrue((tifffile.imread(out / "coverage.tif") == 4).all())
            with self.assertRaises(FileExistsError):
                continuous.extract("w016", (1013, 1654), (27, 29), out, saved=True)

    def test_unavailable_and_invalid_requests(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "failed"
            for origin, shape in [
                ((959, 1600), (4, 4)),
                ((-1, 1), (1, 1)),
                ((0, 0), (1, 1025)),
                ((0, 0), (0, 1)),
                ((7019, 7219), (2, 2)),
            ]:
                with self.assertRaises(ValueError):
                    continuous.extract("w016", origin, shape, out, saved=True)
                self.assertFalse(out.exists())
            for options in (
                {},
                {"saved": True, "d4": True},
                {"saved": True, "context": True},
                {"saved": True, "checkpoint": out},
            ):
                with self.assertRaises(ValueError):
                    continuous.extract("w016", (960, 1600), (1, 1), out, **options)
            self.assertFalse(out.exists())

    def test_wrong_model_rejected_before_scan(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("continuous.prepare", side_effect=AssertionError("CT requested")),
        ):
            path = Path(d) / "model"
            path.write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                continuous.extract(
                    "46527", (640, 896), (128, 128), Path(d) / "new", checkpoint=path
                )

    def test_malformed_receipts(self):
        with self.assertRaises(ValueError):
            compare({"score": 0.123}, {"score": 0.124}, "test")
        with self.assertRaises(ValueError):
            compare({"score": float("nan")}, {"score": 1.0}, "test")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wrong.npz"
            np.savez(path, ct=np.zeros((2, 2), "u1"))
            with self.assertRaises(ValueError):
                checked(path, ("ct",), (2, 2), {"ct": "wrong"})
            with self.assertRaises(ValueError):
                checked(path, ("ct", "isolated"), (2, 2), {})


if __name__ == "__main__":
    unittest.main()
