"""Image sampling and native index checks without a renderer or source cache."""

import unittest

import numpy as np
from PIL import Image

import bridge_figure as fig


class GuideTests(unittest.TestCase):
    def test_projection_keeps_subpixel_origin_and_sign(self):
        z, y, x = np.indices((4, 67, 70))
        volume = (10 * z + y + 2 * x).astype("u1")
        origin = np.array([101, 202, 303])
        p = origin + [33.25, 32.75, 1.55]
        slab, center, ray = fig.section(
            volume, origin, p, np.array([0.6, -0.8, 0.0]), -9.366
        )
        np.testing.assert_array_equal(center, origin + [33, 33, 2])
        np.testing.assert_array_equal(slab, volume[2, 9:58, 9:58])
        base, opposite, matched = ray * 49 / fig.PANEL
        np.testing.assert_allclose(base, [24.75, 24.25])
        np.testing.assert_allclose(opposite - base, [0.6, -0.8])
        np.testing.assert_allclose(matched - base, [-0.6, 0.8])
        with self.assertRaisesRegex(ValueError, "outside"):
            fig.section(volume, origin, p - [25, 0, 0], np.array([1.0, 0.0, 0.0]), 1.0)

    def test_display_window(self):
        data = np.arange(256, dtype="u1").reshape(2, 128)
        display = np.array(fig.gray(data))
        self.assertEqual(display.shape, (6, 384))
        expected = np.clip(
            np.floor((data.astype(float) - 15) * 255 / 185 + 0.5), 0, 255
        )
        np.testing.assert_array_equal(display[1::3, 1::3], expected)

    def test_index_guide(self):
        rule = fig.plan()
        self.assertEqual(rule["forward"], list(range(1, 82, 4)))
        self.assertEqual(rule["reverse"], list(range(80, -1, -4)))
        p = fig.viewer.planes()[fig.J]
        self.assertEqual(p["fine_inclusive"], [29, 32])
        self.assertEqual((p["native"], 81 - p["native"]), (17, 64))
        self.assertAlmostEqual(p["study_um"], -56.4705)

    def test_shipped_pixels(self):
        # Read back the actual plate outside all annotations. No fonts needed.
        with Image.open(fig.viewer.ROOT / "guide.png") as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (fig.WIDTH, fig.HEIGHT))
            a = np.asarray(image)
        for i, site in enumerate(fig.CROPS):
            key = site + "-bicubic"
            data = fig.viewer.load(
                fig.viewer.ROOT / "view-data" / (key + ".npz"), fig.viewer.PINS[key]
            )
            top = 380 + 552 * i
            for x, k in zip(
                fig.COLUMNS[:3], ("reference", "unflipped", "flipped"), strict=True
            ):
                field = a[top : top + fig.PANEL, x : x + fig.PANEL, 0]
                keep = np.ones_like(field, bool)
                keep[175:212, 175:212] = False
                np.testing.assert_array_equal(
                    field[keep], np.asarray(fig.gray(data[k][4]))[keep]
                )
                strip = a[top + 398 : top + 461, x : x + fig.PANEL, 0]
                np.testing.assert_array_equal(
                    strip, np.asarray(fig.gray(data[k][:, 64, :]))
                )


if __name__ == "__main__":
    unittest.main()
