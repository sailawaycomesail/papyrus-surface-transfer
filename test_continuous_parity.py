"""Offline comparison with the saved Villa flat-inference fixtures."""

import json
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from continuous_blend import merge, windows
    from continuous_cpu import hann, sigmoid
    from continuous_parity import (
        INFER_SHA256,
        ROI,
        SHAPE,
        VILLA_COMMIT,
        digest,
        fixture,
    )

RECEIPT = Path(__file__).resolve().parent / "results" / "continuous" / "parity.json"


@unittest.skipIf(torch is None, "Optional NumPy and CPU PyTorch environment")
class ContinuousParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pins = json.loads(RECEIPT.read_bytes())

    def check_map(self, name):
        self.assertEqual(self.pins["villa_commit"], VILLA_COMMIT)
        self.assertEqual(self.pins["infer_sha256"], INFER_SHA256)
        self.assertEqual(tuple(self.pins["shape"]), SHAPE)
        self.assertEqual(tuple(self.pins["roi"]), ROI)
        receipt = self.pins["fixtures"][name]
        origins, logits, present, mask = fixture(name)
        self.assertEqual(digest(logits), receipt["logits"])
        self.assertEqual(len(origins), receipt["windows"])
        self.assertEqual(windows(SHAPE, (0, 0), SHAPE), origins)
        p = sigmoid(logits)
        self.assertEqual(p.dtype, np.float32)
        p[~present] = np.nan
        taper = hann()
        self.assertEqual(taper.dtype, np.float32)
        full = merge((0, 0), mask, origins, p, taper)
        r0, r1, c0, c1 = ROI
        box = np.s_[r0:r1, c0:c1]
        keep = [
            i
            for i, (r, c) in enumerate(origins)
            if r < r1 and r + 128 > r0 and c < c1 and c + 128 > c0
        ]
        starts = windows(SHAPE, (r0, c0), mask[box].shape)
        self.assertEqual(starts, [origins[i] for i in keep])
        roi = merge((r0, c0), mask[box], starts, p[keep], taper)
        for key in ("weight", "numerator", "uint8", "count"):
            np.testing.assert_array_equal(roi[key], full[key][box])
        self.assertEqual(
            int((full["weight"] > 0).sum()), receipt["positive_weight_pixels"]
        )
        self.assertEqual(int(full["count"].max()), 9)
        for y, x, value in receipt["probe_yx_uint8"]:
            self.assertEqual(int(full["uint8"][y, x]), value)
        for region, array in (("full", full), ("roi", roi)):
            self.assertEqual(array["uint8"].dtype, np.uint8)
            self.assertEqual(digest(array["uint8"]), receipt[region]["uint8"])
            # Float kernels can vary across PyTorch builds. The saved receipt
            # also records exact intermediate values for the reference build.
            if (
                str(torch.__version__) == self.pins["torch"]
                and np.__version__ == self.pins["numpy"]
            ):
                for key, a in (
                    ("window", taper),
                    ("weight", array["weight"]),
                    ("numerator", array["numerator"]),
                ):
                    self.assertEqual(digest(a), receipt[region][key], key)

    def test_ramp(self):
        self.check_map("ramp")

    def test_seeded(self):
        self.check_map("seed")


if __name__ == "__main__":
    unittest.main()
