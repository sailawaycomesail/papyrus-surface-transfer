"""Offline readback of the PHerc0009B example selection and displayed stack order."""

import unittest

import numpy as np
from PIL import Image

import bridge_trial_figure as fig
from bridge_pairs import ROOT, arrays, read


class TrialFigure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = arrays(ROOT / "pairs.npz")
        cls.protocol = read("protocol.json")
        cls.trial = read("trial.json")
        cls.refs = read("references.json")

    def test_selection_in_one_based_order(self):
        codes = fig.decisions(self.data, self.protocol, self.trial, self.refs)
        self.assertEqual([i + 1 for i in fig.examples(codes)], [1, 5, 28, 31])
        self.assertEqual(
            [i + 1 for i, c in enumerate(codes) if c == "0"], [2, 3, 4, 8, 13, 18]
        )
        self.assertEqual(codes[27], "W")
        self.assertEqual(codes[30], "?")
        for code, row in zip(codes, self.protocol["fields"], strict=True):
            if code in ("F", "R"):
                self.assertEqual(code, "F" if row["flip"] else "R")

    def test_missing_reference_provenance(self):
        altered = self.refs.copy()
        key = next(k for k, v in altered.items() if v is None)
        altered[key] = "not a sparse key"
        with self.assertRaisesRegex(ValueError, "ledger"):
            fig.decisions(self.data, self.protocol, self.trial, altered)

    def test_published_planes_and_profiles(self):
        with Image.open(ROOT / "trial.png") as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (fig.WIDTH, fig.HEIGHT))
            pixels = np.asarray(image)
        for j, i in enumerate((0, 4, 27, 30)):
            y = fig.TOP + fig.STEP * j
            for x, k in zip(fig.COLS, ("reference", "forward", "reverse"), strict=True):
                stack = self.data[k][i]
                for start, a in ((y, stack[4]), (y + 398, stack[:, 64, :])):
                    grey = np.array(fig.gray(a))
                    output = pixels[start : start + len(grey), x : x + fig.PANEL]
                    np.testing.assert_array_equal(
                        output, np.repeat(grey[..., None], 3, axis=-1)
                    )
