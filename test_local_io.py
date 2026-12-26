"""No network or source intensities. Original metadata, synthetic bytes only."""

import hashlib
import itertools
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import google_crc32c
import local_ct
import local_v2 as z
import numpy as np
from vc_delta3d import Delta3D


def signal(start, shape):
    a, b, c = (np.arange(i, i + n, dtype=np.int32) for i, n in zip(start, shape))
    return (
        (3 * a[:, None, None] + 11 * b[None, :, None] + 23 * c[None, None, :]) % 251 + 1
    ).astype(np.uint8)


class V2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.v = z.Volume(cache=self.root)
        session = patch("local_v2.requests.Session")
        self.http = session.start()
        self.addCleanup(session.stop)
        self.http.side_effect = AssertionError("No network")

    def store(self, native, volume=None):
        v = volume or self.v
        p = self.root / v.prefix / "/".join(map(str, native))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(signal(tuple(i * 128 for i in native), (128,) * 3).tobytes())
        return p

    def test_original_metadata(self):
        data = json.loads((z.ROOT / "inventory.json").read_bytes())
        for level, oldshape, counts in [
            (0, (5398, 5057, 5057), [60257, 7988, 499, 56]),
            (5, (169, 159, 159), [2, 6, 0, 0]),
        ]:
            v = z.Volume("PHerc0343P", 20250521134555, level, cache=self.root)
            a = data[str(level)]
            self.assertEqual(v.shape, oldshape)
            self.assertEqual([int((v.sizes == i).sum()) for i in (0, 1, 8, 64)], counts)
            raw = {
                "/".join(map(str, i)): int(v.sizes[i]) * 128**3
                for i in np.ndindex(v.sizes.shape)
                if v.sizes[i]
            }
            s = (json.dumps(raw, sort_keys=True, separators=(",", ":")) + "\n").encode()
            self.assertEqual(hashlib.sha256(s).hexdigest(), a["size_sha256"])
            self.assertEqual(
                hashlib.sha256(json.dumps(a["zarray"], indent=2).encode()).hexdigest(),
                a["header_sha256"],
            )

    def test_seam_and_octants(self):
        for k in itertools.product(range(2), range(15, 17), range(11, 13)):
            self.store(k)
        p = (37, 15 * 128 + 9, 11 * 128 + 29)
        size = (199, 186, 171)
        expected = signal(p, size)
        np.testing.assert_array_equal(self.v.box(p, size), expected)
        for k in itertools.product(range(2), range(30, 32), range(22, 24)):
            a = self.v.chunk(k)
            self.assertEqual(a.dtype, np.uint8)
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(
                a, signal(tuple(i * 64 for i in k), (64,) * 3)
            )
        self.assertEqual(len(self.v.reads), 8)
        import ct

        np.testing.assert_array_equal(ct.Volume.box(self.v, p, size), expected)

    def test_native_split_preflight(self):
        a = self.v.sources((0, 0, 1408), (64, 64, 64))
        b = self.v.sources((64, 64, 1472), (64, 64, 64))
        self.assertEqual(a, b)
        self.assertEqual(a, {(0, 0, 11): 128**3})
        self.assertEqual(self.v.sources((0, 0, 0), (1, 1, 1)), {(0, 0, 0): 0})
        with self.assertRaisesRegex(ValueError, "128 MiB"):
            self.v.box((2800, 0, 0), (513, 512, 512))
        self.assertFalse(self.v.reads)
        self.http.assert_not_called()

    def test_sparse(self):
        v = z.Volume(fetch=True, cache=self.root)
        self.store((0, 0, 27), v)
        a = v.box((5, 27, 28 * 128 - 3), (4, 5, 9))
        np.testing.assert_array_equal(
            a[:, :, :3], signal((5, 27, 28 * 128 - 3), (4, 5, 3))
        )
        self.assertFalse(a[:, :, 3:].any())
        self.assertFalse(v.chunk((0, 0, 56)).any())
        self.assertEqual(v.reads[v.prefix + "0/0/28"], "absent")
        self.http.assert_not_called()

    def test_complete_synthetic_level5(self):
        import ct

        v = z.Volume(level=5, cache=self.root)
        for idx in np.ndindex(2, 2, 2):
            if idx[:2] != (0, 1):
                self.store(idx, v)
        want = signal((0, 0, 0), v.shape)
        want[:128, 128:, :] = 0
        np.testing.assert_array_equal(v.box((0, 0, 0), v.shape), want)
        np.testing.assert_array_equal(ct.Volume.box(v, (0, 0, 0), v.shape), want)
        self.assertEqual(len(v.reads), 8)
        self.assertEqual(list(v.reads.values()).count("absent"), 2)

    def test_padded_edge(self):
        v = z.Volume(level=5, cache=self.root)
        self.store((1, 1, 1), v)
        # Deliberately store nonzero edge padding. It must never leak.
        expected = np.zeros((64,) * 3, np.uint8)
        expected[:41, :31, :31] = signal((128,) * 3, (41, 31, 31))
        np.testing.assert_array_equal(v.chunk(np.array([2, 2, 2])), expected)
        np.testing.assert_array_equal(
            v.box((128,) * 3, (41, 31, 31)), expected[:41, :31, :31]
        )
        with self.assertRaises(ValueError):
            v.box((128,) * 3, (42, 31, 31))

    def test_refuse_known_oversize_and_bad_cache(self):
        v = z.Volume(fetch=True, cache=self.root)
        for native in [(1, 6, 8), (0, 3, 2)]:
            with self.assertRaisesRegex(OSError, "listed size"):
                v.chunk(tuple(i * 2 for i in native))
            with self.assertRaisesRegex(OSError, "listed size"):
                v.box((0, 0, 0), tuple(i * 128 + 1 for i in native))
        self.assertFalse(v.reads)
        path = self.store((0, 0, 11))
        for length in (0, z.N - 1, z.N + 1):
            with path.open("r+b") as f:
                f.truncate(length)
            with self.assertRaisesRegex(OSError, "cached length"):
                v.chunk((0, 0, 22))
        self.http.assert_not_called()

    def test_missing_is_not_fill(self):
        with self.assertRaises(FileNotFoundError):
            self.v.chunk((0, 0, 22))
        self.http.assert_not_called()
        self.assertFalse(self.v.reads)

    def test_invalid_inputs(self):
        for idx in [
            (85, 0, 0),
            (0, -1, 0),
            (False, 1, 2),
            (0, 0),
            (0.5, 1, 2),
            (0, 0, 80),
        ]:
            with self.assertRaises(ValueError):
                self.v.chunk(idx)
        for shape in [(1, 0, 1), (-1, 2, 3), (5399, 1, 1), (1, 1.0, 2)]:
            with self.assertRaises(ValueError):
                self.v.box((0, 0, 0), shape)
        for args in [("PHerc0343", z.OLD), (z.SAMPLE, 1), (z.SAMPLE, z.OLD, 4)]:
            with self.assertRaises(ValueError):
                z.Volume(*args, cache=self.root)

    def test_fake_s3(self):
        self.http.side_effect = None
        req = self.http.return_value.__enter__.return_value.get
        response = req.return_value.__enter__.return_value
        ok = {"Content-Length": str(z.N)}
        v = z.Volume(cache=self.root, fetch=True)
        for status, headers in [
            (403, ok),
            (404, ok),
            (302, ok),
            (206, ok),
            (200, {}),
            (200, {"Content-Length": str(z.N * 8)}),
            (200, {**ok, "Content-Encoding": "gzip"}),
            (200, {**ok, "Content-Range": "partial"}),
        ]:
            response.status_code, response.headers = status, headers
            with self.assertRaises(OSError):
                v.chunk((0, 0, 22))
            response.raw.read.assert_not_called()
        response.status_code, response.headers = 200, ok
        for size in [1, z.N + 1]:
            response.raw.read.return_value = bytes(size)
            with self.assertRaises(OSError):
                v.chunk((0, 0, 22))
        self.assertFalse(list(self.root.iterdir()))
        response.raw.read.return_value = signal((0, 0, 11 * 128), (128,) * 3).tobytes()
        expected = signal((0, 0, 11 * 128), (64,) * 3)
        np.testing.assert_array_equal(v.chunk((0, 0, 22)), expected)
        np.testing.assert_array_equal(self.v.chunk((0, 0, 22)), expected)
        self.assertEqual(req.call_args.args[0], z.BASE + z.PATH + "0/0/0/11")
        self.assertFalse(req.call_args.kwargs["allow_redirects"])
        self.assertTrue(req.call_args.kwargs["stream"])
        self.assertEqual(v.reads, self.v.reads)

    def test_v2_pinned(self):
        name = self.v.prefix + "0/0/11"
        val = signal((0, 0, 11 * 128), (128,) * 3)
        self.store((0, 0, 11))
        for pins in ({}, {name: [z.N, "0" * 64]}):
            with self.assertRaises(OSError):
                z.Volume(cache=self.root, pins=pins).chunk((0, 0, 22))
        pins = {name: [z.N, hashlib.sha256(val.tobytes()).hexdigest()]}
        got = z.Volume(cache=self.root, pins=pins).chunk((0, 0, 22))
        np.testing.assert_array_equal(got, val[:64, :64, :64])


class Sharded(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.v = local_ct.volume("PHerc0343", "new", self.root)
        self.key = self.v.prefix + "0/0/0"
        self.file = self.root / (self.key + ".-65540")
        self.file.parent.mkdir(parents=True)
        self.idx = np.full((16, 16, 16, 2), local_ct.EMPTY, dtype="<u8")

    def index(self):
        raw = self.idx.tobytes()
        self.file.write_bytes(raw + struct.pack("<I", google_crc32c.value(raw)))

    def test_decode_and_sparse_seam(self):
        a = signal((64 * 3, 64 * 2, 64), (64,) * 3)
        b = Delta3D().encode(a)
        self.idx[3, 2, 1] = [10, len(b)]
        self.index()
        path = self.root / (self.key + f".10-{len(b) + 9}")
        path.write_bytes(b)
        expected = np.zeros((5, 10, 12), "u1")
        expected[:, :, :4] = a[5:10, 7:17, 60:64]
        np.testing.assert_array_equal(
            self.v.box((197, 135, 124), expected.shape), expected
        )
        path.write_bytes(b[:-1])
        with self.assertRaises(OSError):
            self.v.chunk((3, 2, 1))

    def test_corrupt_index_or_extent(self):
        with self.assertRaises(FileNotFoundError):
            self.v.chunk((0, 0, 0))
        self.file.write_bytes(bytes(local_ct.INDEX_BYTES))
        with self.assertRaisesRegex(OSError, "CRC"):
            self.v.chunk((0, 0, 0))
        self.idx[0, 0, 0] = [local_ct.EMPTY, 25]
        self.index()
        with self.assertRaisesRegex(OSError, "changed during use"):
            self.v.chunk((0, 0, 0))
        self.v = local_ct.volume("PHerc0343", "new", self.root)
        with self.assertRaisesRegex(OSError, "entry"):
            self.v.chunk((0, 0, 0))

    def test_wrong_ledger_refused_before_download(self):
        with patch("local_ct._download", side_effect=AssertionError("socket")):
            v = local_ct.volume("PHerc0343", "new", self.root, fetch=True, pins={})
            with self.assertRaisesRegex(OSError, "Unlisted"):
                v.chunk((0, 0, 0))
            a = local_ct.inputs("PHerc0343", "train", self.root)
            for i in (-1, 128, True):
                with self.assertRaises(IndexError):
                    a.pair(i)

    @patch("local_ct.requests.Session")
    def test_ranges(self, session):
        req = session.return_value.__enter__.return_value.get
        resp = req.return_value.__enter__.return_value
        resp.status_code = 206
        resp.headers = {"Content-Range": "bytes 9-11/12", "Content-Length": "3"}
        resp.raw.read.return_value = b"abc"
        for span in ("9-11", "-3"):
            self.assertEqual(local_ct._download(self.key, span, 3), b"abc")
            self.assertEqual(req.call_args.kwargs["headers"]["Range"], "bytes=" + span)
        resp.raw.read.reset_mock()
        for status, region in [
            (200, "bytes 9-11/12"),
            (206, "bytes 8-10/12"),
            (206, "bytes 9-11/11"),
            (404, ""),
        ]:
            resp.status_code = status
            resp.headers["Content-Range"] = region
            with self.assertRaises(OSError):
                local_ct._download(self.key, "9-11", 3)
        resp.raw.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
