# SPDX-License-Identifier: MIT
"""Synthetic and offline checks for the supplemental full-block reference."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import support_wide as wide


class FullSourceTests(unittest.TestCase):
    def test_flat_absolute_positions_and_depth_sign(self):
        r, c = np.indices((5, 5))
        local = np.stack((10 + 37 * c, 12 + 25 * r, 90 + 0 * r), axis=-1).astype("f4")
        pos = wide.rays(local, [8000, 10000, 6001])
        self.assertEqual(pos.shape, (5, 312, 312, 3))
        q = (np.arange(312) + 0.5338592529296875) * float(np.float32(2.215 / 172.8))
        np.testing.assert_allclose(pos[2, 0, :, 0], 8010 + 37 * q, rtol=0, atol=1e-9)
        np.testing.assert_allclose(pos[2, :, 0, 1], 10012 + 25 * q, rtol=0, atol=1e-9)
        for z, d in enumerate([-51.84, -25.92, 0, 25.92, 51.84]):
            np.testing.assert_allclose(
                pos[z, ..., 2], 6091 + d / 2.215, rtol=0, atol=1e-9
            )
        local[0, 0] = np.nan
        with self.assertRaises(ValueError):
            wide.rays(local, [0, 0, 0])

    def test_world_sampling_preserves_small_local_offsets(self):
        # Absolute XYZ at this magnitude cannot retain 2**-12 in float32.
        # Interpolate across the 0.5 rounding tie on each side of the center.
        t = np.array([0.5 - 2**-12, 0.5 + 2**-12])
        pts = np.stack((8192 + t, 4096 + 0 * t, 1024 + 0 * t), axis=-1)
        a = np.zeros((2, 2, 2), np.uint8)
        a[:, :, 1] = 1
        np.testing.assert_array_equal(wide.sample(a, [1024, 4096, 8192], pts), [0, 1])
        for p in (
            [8191.9, 4096, 1024],
            [8193, 4096, 1024],
            [8192, 4097, 1024],
            [8192, 4096, np.nan],
        ):
            with self.assertRaisesRegex(ValueError, "stencil"):
                wide.sample(a, [1024, 4096, 8192], np.array([p]))

    def test_block_seam_and_pin_check(self):
        row = {"origin_zyx": [0, 0, 120], "shape_zyx": [8, 8, 40], "chunks": 2}
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            pins = {}
            for i, value in enumerate((100, 200)):
                key = wide.raw.PREFIX + f"0/0/{i}"
                block = bytes((value,)) * 128**3
                (cache / key).parent.mkdir(parents=True, exist_ok=True)
                (cache / key).write_bytes(block)
                pins[key] = wide.digest(block)
            volume = wide.blocks(row, cache, pins)
            self.assertEqual(volume.shape, (128, 128, 256))
            # Last two points lie outside the original x=120..159 field.
            q = np.array(
                [
                    [127.25, 1.0, 1.0],
                    [127.5, 1.0, 1.0],
                    [110, 1.0, 1.0],
                    [160.5, 1.0, 1.0],
                ]
            )
            np.testing.assert_array_equal(
                wide.sample(volume, [0, 0, 0], q), [125, 150, 100, 200]
            )
            pins[key] = "0" * 64
            with self.assertRaisesRegex(ValueError, "source object"):
                wide.blocks(row, cache, pins)
            (cache / key).unlink()
            with self.assertRaises(FileNotFoundError):
                wide.blocks(row, cache, pins)

    def test_all_intensities_and_both_error_signs(self):
        x = np.array([0, 255, 0, 3], dtype="u1")
        y = np.array([255, 0, 0, 4], dtype="u1")
        m = np.array([True, True, False, False])
        a = wide.compare(x, y, m)
        self.assertEqual(a["outside"]["absolute_sum"], 510)
        self.assertEqual(a["outside"]["over_one"], 2)
        self.assertEqual(a["outside"]["zeros"], 1)
        self.assertEqual(a["outside"]["reference_zeros"], 1)
        self.assertEqual(a["inside"]["samples"], 2)
        self.assertEqual(a["inside"]["different"], 1)
        b = wide.compare(x, x, np.zeros_like(m))
        self.assertIsNone(b["outside"]["maximum"])
        rows = [
            {"mode": "directed", "tight": a, "recovered": None},
            {"mode": "saved", "tight": b, "recovered": b},
        ]
        total = wide.summarize(rows)
        self.assertEqual(total["all"]["tight"]["edits"], 2)
        self.assertEqual(total["all"]["paired_tight"]["edits"], 1)
        self.assertEqual(total["all"]["paired_recovered"]["edits"], 1)
        self.assertIsNone(total["directed"]["paired_recovered"]["outside"])
        self.assertEqual(total["all"]["blocked"]["outside"]["different"], 2)

    def test_never_renders_blocked_recovery(self):
        rows = []
        called = []

        def case(i, status):
            def crop(_):
                self.assertEqual(status, "extended")
                return i + 10, (None, i)

            return SimpleNamespace(original_ct=i, edited=i, crop=crop)

        for i, status in enumerate(["blocked", "extended", "unchanged"] * 2):
            rows.append(
                (
                    None,
                    {"mode": "saved", "status": status, "reference_shift_y": None},
                    case(i, status),
                )
            )

        def render(ct, grids, image):
            called.append(ct)
            return [np.array([ct], dtype="u1")]

        with (
            patch.object(wide.study, "rebuild", return_value=rows),
            patch.object(wide.support_render, "render", side_effect=render),
        ):
            data = wide._new_native(Path("cache"), Path("image"))
        self.assertEqual(called, [0, 1, 11, 2, 3, 4, 14, 5])
        self.assertEqual(data["extra_tight"].shape[0], 6)
        self.assertEqual(data["extra_extended"].shape[0], 2)


if __name__ == "__main__":
    unittest.main()
