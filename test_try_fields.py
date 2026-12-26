# SPDX-License-Identifier: MIT
"""Compare both chart rasters directly with the published v2.29 CT bytes."""

import json
import unittest
from io import BytesIO

import numpy as np
import support_view as source
from PIL import Image

import try_fields as charts


class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = source.release()

    def test_original_pixels(self):
        rows = json.loads((source.ROOT / "cases.json").read_bytes())
        with np.load(source.ROOT / "stacks.npz", allow_pickle=False) as inputs:
            tight, wide, shifted, outside = (
                inputs[k] for k in ("tight", "extended", "shifted", "outside")
            )
        for key, mode, y, values in [
            ("center", "saved", 78, (102, 133, 133)),
            ("directed", "directed", 91, (0, 134, 134)),
        ]:
            [i] = [
                j
                for j, d in enumerate(rows)
                if d["mode"] == mode
                and d["segment"] == "20250902170447"
                and d["center_rc"] == [108, 69]
            ]
            crop, mask = charts.example(self.model, key)
            np.testing.assert_array_equal(mask, outside[i, 4, y, -16:])
            np.testing.assert_array_equal(crop[:, 8, -1], values)
            body = charts.render(self.model, key)
            self.assertEqual(body, (charts.ROOT / (key + ".png")).read_bytes())
            with Image.open(BytesIO(body)) as image:
                self.assertEqual(image.size, (864, 1134))
                self.assertEqual(image.mode, "RGB")
                pixels = np.asarray(image)
            # The central pixel of each magnified square lies inside any outline.
            for n, arr in enumerate((tight, wide, shifted)):
                col = 32 + 272 * n
                recovered = pixels[238:486:16, col + 8 : col + 256 : 16]
                expected = arr[i, 4, y - 8 : y + 8, 296:312]
                np.testing.assert_array_equal(
                    recovered, np.repeat(expected[:, :, None], 3, axis=2)
                )

    def test_wrong_case(self):
        switched = {
            **self.model,
            "featured": {
                **self.model["featured"],
                "saved": self.model["featured"]["directed"],
            },
        }
        with self.assertRaises(ValueError):
            charts.example(switched, "center")

    def test_changed_evidence(self):
        cases = self.model["cases"].copy()
        i = self.model["featured"]["saved"]
        cases[i] = {**cases[i], "hash": "0" * 64}
        with self.assertRaises(ValueError):
            charts.example({**self.model, "cases": cases}, "center")


if __name__ == "__main__":
    unittest.main()
