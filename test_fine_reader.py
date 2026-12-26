# SPDX-License-Identifier: MIT
"""Purely synthetic S3 responses. All network requests are intercepted."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import fine_reader as f

META = json.dumps(
    {
        "shape": list(f.SHAPE),
        "chunks": [128] * 3,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
        "dtype": "|u1",
    },
    indent=2,
).encode()
SIMPLE = [((1, 2, 3), (5, 6, 7))]
MULTI = [((126, 127, 255), (130, 129, 259)), ((128, 128, 256), (129, 129, 258))]


def pattern(z, y, x):
    return ((3 * z + 5 * y + 7 * x) % 251 + 1).astype(np.uint8)


def synthetic(key):
    if key == f.HEADER:
        return META
    z, y, x = (int(i) * 128 for i in key.removeprefix(f.PREFIX).split("/"))
    a, b, c = np.ogrid[z : z + 128, y : y + 128, x : x + 128]
    return pattern(a, b, c).tobytes()


class Response:
    def __init__(self, data, status=200):
        self.status_code = status
        self.data = data
        self.raw = self
        self.headers = {"Content-Length": str(len(data))}
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def close(self):
        pass

    def read(self, amount, *, decode_content):
        assert not decode_content and amount == len(self.data) + 1
        self.reads += 1
        return self.data


class FineTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "objects"
        self.called = []
        self.reader = f.Reader(self.root, workers=2)
        self.assertEqual(f._digest(META), f.HEADER_PIN)
        self.mock = patch.object(
            f.requests.Session, "get", autospec=True, side_effect=self.get
        )
        self.network = self.mock.start()
        self.addCleanup(self.mock.stop)

    def get(self, session, url, **kw):
        self.assertFalse(session.trust_env)
        self.assertTrue(url.startswith(f.BASE + f.PREFIX))
        self.assertFalse(kw["allow_redirects"])
        self.assertTrue(kw["stream"])
        self.assertEqual(kw["headers"], {"Accept-Encoding": "identity"})
        key = url.removeprefix(f.BASE)
        self.called.append(key)
        return Response(synthetic(key))

    def test_plan_dedup_and_budget_refusal(self):
        plan = f.prepare(MULTI)
        self.assertEqual(plan["chunk_count"], 8)
        self.assertEqual(plan["bytes_upper"], 241 + 8 * 128**3)
        self.assertEqual(plan["chunks_zyx"][0], [0, 0, 1])
        self.assertEqual(plan["chunks_zyx"][-1], [1, 1, 2])
        self.assertEqual(len(set(plan["objects"])), 9)
        self.assertEqual(f.prepare(np.array(MULTI)), plan)
        with self.assertRaises(ValueError):
            f.Reader(self.root, budget=plan["bytes_upper"] - 1).fetch(MULTI)
        with self.assertRaises(FileNotFoundError):
            self.reader.read(*SIMPLE[0])
        self.assertFalse(self.root.exists())
        self.network.assert_not_called()

    def test_cache_receipt_and_reads_across_boundaries(self):
        receipt = self.reader.fetch(iter(MULTI))
        self.assertEqual(self.called[0], f.HEADER)
        self.assertCountEqual(self.called, f.prepare(MULTI)["objects"])
        self.assertEqual(
            self.reader.remaining, f.DEFAULT_BUDGET - receipt["plan"]["bytes_upper"]
        )
        self.network.reset_mock()
        (path,) = (self.root / "receipts").glob("*.json")
        self.assertEqual(json.loads(path.read_bytes()), receipt)
        out = f.Reader(self.root, budget=0, pins=receipt["sha256"])
        self.assertEqual(out.verify(MULTI), receipt)
        self.assertEqual(out.fetch(MULTI), receipt)
        z, y, x = np.ogrid[126:130, 127:129, 255:259]
        np.testing.assert_array_equal(out.read(*MULTI[0]), pattern(z, y, x))
        self.network.assert_not_called()

    def test_pads_only_outside_volume(self):
        lo = tuple(d - 2 for d in f.SHAPE)
        hi = tuple(d + 2 for d in f.SHAPE)
        boxes = [((-1, -2, -3), (2, 2, 2)), (lo, hi)]
        self.reader.fetch(boxes)
        self.network.reset_mock()
        for index, pad in ((0, [(1, 0), (2, 0), (3, 0)]), (1, [(0, 2)] * 3)):
            start = np.maximum(boxes[index][0], 0)
            z, y, x = np.ogrid[0:2, 0:2, 0:2]
            arr = pattern(z + start[0], y + start[1], x + start[2])
            np.testing.assert_array_equal(
                self.reader.read(*boxes[index]), np.pad(arr, pad)
            )
        self.network.assert_not_called()

    def test_missing_s3_object_fails_and_can_resume(self):
        initial = f.Reader(self.root, workers=1)
        error = Response(b"", 404)
        self.network.side_effect = [Response(META), error]
        with self.assertRaises(OSError):
            initial.fetch(SIMPLE)
        self.assertEqual(error.reads, 0)
        self.network.side_effect = self.get
        result = initial.fetch(SIMPLE)
        self.assertEqual(self.called, [f.PREFIX + "0/0/0"])
        self.assertEqual(result["sha256"][f.HEADER], f.HEADER_PIN)

    def test_missing_or_incorrect_pin_rejected(self):
        with self.assertRaises(ValueError):
            f.Reader(self.root, pins={f.HEADER: f.HEADER_PIN}).fetch(SIMPLE)
        self.network.assert_not_called()
        fake = {f.HEADER: f.HEADER_PIN, f.PREFIX + "0/0/0": "0" * 64}
        with self.assertRaises(OSError):
            f.Reader(self.root, pins=fake).fetch(SIMPLE)
        self.assertFalse((self.root / (f.PREFIX + "0/0/0")).exists())

    def test_cached_corruption_and_unpinned_objects(self):
        self.reader.fetch(SIMPLE)
        self.network.reset_mock()
        path = self.root / (f.PREFIX + "0/0/0")
        with path.open("r+b") as stream:
            stream.write(b"\0")
        with self.assertRaises(OSError):
            self.reader.fetch(SIMPLE)
        with self.assertRaises(OSError):
            self.reader.read(*SIMPLE[0])
        path.with_name("0.sha256").unlink()
        with self.assertRaises(OSError):
            f.Reader(self.root).verify(SIMPLE)
        self.network.assert_not_called()

    def test_partial_commit_checks_pin_on_resume(self):
        receipt = self.reader.fetch(SIMPLE)
        obj = self.root / (f.PREFIX + "0/0/0")
        obj.unlink()
        self.network.reset_mock()
        self.assertEqual(f.Reader(self.root).fetch(SIMPLE), receipt)
        self.network.assert_called_once()

    def test_unsupported_redirect_encoding_length_header(self):
        for status, extra in (
            (301, {}),
            (200, {"Content-Length": "255"}),
            (200, {"Content-Range": "bytes 0-240/500"}),
            (200, {"Content-Encoding": "gzip"}),
        ):
            response = Response(META, status)
            response.headers.update(extra)
            self.network.side_effect = [response]
            with self.assertRaises(OSError):
                self.reader.fetch(SIMPLE)
            self.assertEqual(response.reads, 0)
        self.network.side_effect = [Response(b"x" * len(META))]
        with self.assertRaises(OSError):
            self.reader.fetch(SIMPLE)
        self.assertFalse(self.root.exists())

    def test_invalid_or_excessive_boxes_and_links(self):
        for low in [(True, 0, 0), (0, 0, 0.1), (1, 1), (0, 0, 128), (2**60, 1, 1)]:
            with self.assertRaises(ValueError):
                f.prepare([(low, (2, 3, 4))])
        for boxes in (
            [],
            [((0, 0, 0), (600, 600, 600))],
            [((-9, -9, -9), (-1, -1, -1))],
        ):
            with self.assertRaises(ValueError):
                f.prepare(boxes)
        self.root.symlink_to(self.root.parent)
        with self.assertRaises(OSError):
            self.reader.fetch(SIMPLE)
        self.network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
