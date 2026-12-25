"""Synthetic geometry and an opt-in, strictly cache-only release replay."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import ct
import replica_alternatives as alt
from pooled_grid import crop
from replica_alternatives import METHODS, PINS, cached, export, fresh, rectangle, verify


class Synthetic:
    def box(self, start, shape):
        z, y, x = np.indices(shape) + np.asarray(start)[:, None, None, None]
        return ((3 * z + x + 2 * y) % 251).astype("u1")


def plane(h, w):
    y, x = np.mgrid[:h, :w]
    return np.stack((x * 5 + 40, y * 5 + 40, x * 0.25 + y * 0.5 + 80), axis=-1).astype(
        "f4"
    )


class AlternativeTests(unittest.TestCase):
    def test_seams_and_holes(self):
        grid = plane(45, 54)
        grid[26:28, 24:27] = -1
        args = (grid, Synthetic(), (3, 7), (187, 233))
        a, mask = rectangle(*args)
        ref, valid = crop(*args)
        self.assertTrue(mask.any() and not mask.all())
        np.testing.assert_array_equal(mask, valid)
        np.testing.assert_array_equal(a, ref)
        self.assertFalse(a[:, ~mask].any())

    def test_single_pixel_and_full_width(self):
        grid = plane(7, 415)
        stack, valid = rectangle(grid, Synthetic(), (7, 0), (1, 2075))
        self.assertEqual(stack.shape, (21, 1, 2075))
        self.assertFalse(valid[:, -5:].any())
        pixel, support = rectangle(grid, Synthetic(), (7, 132), (1, 1))
        self.assertTrue(support.all())
        np.testing.assert_array_equal(pixel[:, 0, 0], stack[:, 0, 132])
        for p, shape in [((0, -1), (1, 1)), ((0, 0), (36, 2)), ((0, 0), (0, 2))]:
            with self.assertRaises(ValueError):
                rectangle(grid, Synthetic(), p, shape)

    def test_single_column_tiff_and_common_comparison(self):
        grids = {m: plane(12, 12) for m in METHODS}
        with (
            TemporaryDirectory() as tmp,
            patch.object(alt, "grids", return_value=grids),
            patch.object(ct, "Volume", return_value=Synthetic()),
        ):
            out = Path(tmp) / "cut"
            report = alt.compare(Path(tmp), (8, 9), (6, 1), out)
            self.assertEqual(report["common_pixels"], 6)
            self.assertEqual(tifffile.imread(out / "axial.tif").shape, (21, 6, 1))
            self.assertEqual(
                report["methods"]["affine"]["mean_absolute_delta_from_smooth"], 0.0
            )

    def test_output_safety_and_missing_cache(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "crop"
            with self.assertRaisesRegex(ValueError, "aborted"), fresh(out) as stage:
                (stage / "partial").write_bytes(b"x")
                raise ValueError("aborted")
            self.assertFalse(out.exists())
            out.mkdir()
            with self.assertRaises(FileExistsError), fresh(out):
                pass
            with (
                patch.object(ct, "CACHE", Path(tmp)),
                self.assertRaises(FileNotFoundError),
            ):
                cached("missing", sparse=True)

    @unittest.skipUnless(
        os.environ.get("REPLICA_REPLAY"), "Optional cached PHerc0814 replay"
    )
    def test_full_cache_only_replay(self):
        with TemporaryDirectory() as tmp, patch.object(ct, "fetch", cached):
            root = Path(tmp) / "grids"
            report = export(root)
            self.assertEqual((report["valid"], report["missing"]), (175568, 118798))
            executable = os.environ.get("VILLA_DEMO_BINARY")
            results = verify(root, Path(executable).resolve() if executable else None)
            for m in METHODS:
                self.assertEqual(results[m]["exact_stacks_and_masks"], 17)
            if executable:
                for m in PINS:
                    self.assertEqual(results[m]["villa"]["patches"], 9)
                    self.assertTrue(results[m]["villa"]["exact_xyz_and_validity"])
