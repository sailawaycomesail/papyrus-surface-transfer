# SPDX-License-Identifier: MIT
"""Small deterministic exercises for the offline fine-scan explorer."""

import base64
import io
import json
import re
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import fragment_view as v


def restore(raw, shape):
    """Scalar decoder independent of NumPy clipping and JS typed arrays."""
    h, w = shape
    decoded = np.zeros(shape, np.uint8)
    for i in range(h):
        for j in range(w):
            left = int(decoded[i, j - 1]) if j else 0
            above = int(decoded[i - 1, j]) if i else 0
            diag = int(decoded[i - 1, j - 1]) if i * j else 0
            median = sorted((left, above, left + above - diag))[1]
            decoded[i, j] = (median + raw[i * w + j]) % 256
    return decoded


class Explorer(unittest.TestCase):
    def test_residual(self):
        rng = np.random.default_rng(1331)
        for shape in ((1, 1), (14, 1), (1, 24), (59, 19)):
            a = rng.integers(0, 256, size=shape, dtype="u1")
            np.testing.assert_array_equal(restore(v.residual(a).tobytes(), shape), a)

    def test_grade_or_omit(self):
        coverage = np.array([[0, 1, 3, 4, 6, 9]], dtype="u1")
        valid = (coverage != 0).astype("u1") * 255
        support = np.array([[255, 0, 255, 255, 0, 255]], dtype="u1")
        marks = np.array([[255, 0, 0, 255, 0, 0]], dtype="u1")
        result = v.flags(valid, coverage, support, marks)
        np.testing.assert_array_equal(result, [[0, 1, 19, 52, 6, 25]])
        with self.assertRaises(ValueError):
            v.flags(valid, coverage, valid, marks)
        with self.assertRaises(ValueError):
            v.flags(valid, coverage + 1, support, marks)
        with self.assertRaises(ValueError):
            v.flags(valid, coverage, support, np.ones_like(marks))

    def test_block_roundtrip_rectangular_remainders(self):
        rng = np.random.default_rng(7)
        arr = rng.integers(0, 256, (4, 37, 46), dtype="u1")
        arr[3] = 4
        arr[:, 30:, 35:] = 0
        with patch.object(v, "EDGE", 16):
            data = v.build(arr, [(4, 5)])
            self.assertEqual(data, v.build(arr, [(4, 5)]))
        meta = json.loads(
            re.search(b'<script id="metadata" type="application/json">([^<]+)', data)[1]
        )
        self.assertEqual(meta["shape"], [37, 46])
        blocks = re.findall(
            b'<script type="application/octet-stream" class="block">([^<]+)', data
        )
        self.assertEqual(len(blocks), 9)
        for index, block in enumerate(blocks):
            i, j = divmod(index, 3)
            expected = arr[:, i * 16 : i * 16 + 16, j * 16 : j * 16 + 16]
            raw = zlib.decompress(base64.b64decode(block, validate=True))
            for k, plane in enumerate(expected):
                np.testing.assert_array_equal(
                    restore(raw[k * plane.size :], plane.shape), plane
                )
        self.assertNotIn(b"__META__", data)
        self.assertIn(b"connect-src 'none'", data)
        arr[0, -1, -1] = 255
        with self.assertRaises(ValueError):
            v.build(arr, [(4, 5)])

    def test_preset_selection(self):
        a = np.ones((512, 512), dtype="u1")
        self.assertEqual(v.ungraded(a), (256, 256))
        a[:, :] = 17
        self.assertIsNone(v.ungraded(a))
        a[:256, 256:] = 9
        self.assertEqual(v.ungraded(a), (128, 384))
        a[0, -1] = 0
        self.assertIsNone(v.ungraded(a))

    def test_wrong_tiff(self):
        def read(image):
            stream = io.BytesIO()
            tifffile.imwrite(stream, image, photometric="minisblack", metadata=None)
            stream.seek(0)
            return v.plane(stream)

        with patch.object(v, "SHAPE", (13, 24)):
            a = np.zeros((13, 24), dtype="u1")
            np.testing.assert_array_equal(read(a), a)
            for b in (a.T, a.astype("u2"), np.stack((a, a))):
                with self.assertRaises(ValueError):
                    read(b)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "saved.html"
            path.write_bytes(b"original")
            with (
                patch("sys.argv", ["fragment_view.py", "--output", str(path)]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                v.main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(path.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
