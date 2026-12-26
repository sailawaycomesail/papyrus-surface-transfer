# SPDX-License-Identifier: MIT
"""The offline comparison must carry the exact rendered floats and NaNs."""

import base64
import hashlib
import json
import unittest

import numpy as np

import zarr_compare as viewer


class Comparison(unittest.TestCase):
    def test_replay(self):
        page = viewer.build()
        self.assertEqual(page.encode("utf-8"), viewer.PAGE.read_bytes())
        raw = json.loads(
            page.split('<script type="application/json" id="stacks">')[1].split(
                "</script>"
            )[0]
        )
        arrays = []
        for key, expected in zip(
            viewer.NAMES,
            (
                "37517eddc1c0750738ecd9f648f6d89df64396ff03991321c168544d2e22e542",
                "8f2a54c21681f7fdfd956d7755057837988c5584661cd9310580c9c77fd5205c",
                "ff05e8033fbbc9e0175b90bd6f5cbda7a0a3e57cc78241eb2b018b783c711b79",
            ),
            strict=True,
        ):
            payload = base64.b64decode(raw[key], validate=True)
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected)
            arrays.append(np.frombuffer(payload, dtype="<f4").reshape(3, 101, 101))
        full, partial, filled = arrays
        missing = np.isnan(partial)
        self.assertEqual(int(missing.sum()), 6202)
        self.assertEqual(int(np.count_nonzero(filled[missing])), 435)
        self.assertTrue(missing[1, 52, 19])
        np.testing.assert_array_equal(filled[~missing], full[~missing])
        np.testing.assert_array_equal(partial[~missing], full[~missing])


if __name__ == "__main__":
    unittest.main()
