"""Offline checks. Set W016_CACHE to include direct checks against the source labels."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from urllib.parse import urlsplit

import numpy as np
from numcodecs import blosc

import cross_labels as labels

HERE = Path(__file__).parent / "results" / "cross"
CACHE = os.environ.get("W016_CACHE")


class MaskTests(unittest.TestCase):
    def test_origins_are_row_major_and_skip_empty(self):
        one = labels.EMPTY.copy()
        one[127, 3] = True
        a = labels.origins(
            {(4, 1): one, (2, 5): one, (2, 4): one, (3, 0): labels.EMPTY}
        )
        self.assertEqual(a.tolist(), [[256, 512], [256, 640], [512, 128]])
        self.assertEqual(labels.origins({}).shape, (0, 2))

    def test_channel_and_binary_contract(self):
        block = np.zeros((21, 128, 128), np.uint8)

        def compressed():
            return blosc.compress(block.tobytes(), b"zstd", 3, typesize=1)

        self.assertIsNone(labels.decode(compressed()))
        block[10, 3, 5] = 1
        np.testing.assert_array_equal(labels.decode(compressed()), block[10])
        with self.assertRaisesRegex(ValueError, "lengths"):
            labels.decode(compressed()[:-1])
        for plane, value in [(0, 1), (20, 1), (10, 2)]:
            block[plane, 0, 0] = value
            with self.assertRaisesRegex(ValueError, "binary"):
                labels.decode(compressed())
            block[plane, 0, 0] = 0

    def test_exclusion_boundary_across_tiles(self):
        # Test the top-left of tile (1,1) at absolute [128,128].
        v = labels.EMPTY.copy()
        v[0, 0] = True
        for r, c, keep in [
            (0, 0, True),
            (0, 128, True),
            (128, 0, True),
            (1, 1, False),
            (1, 128, False),
            (128, 1, False),
            (255, 255, False),
            (256, 255, True),
            (127, 127, False),
        ]:
            t = labels.EMPTY.copy()
            t[r % 128, c % 128] = True
            got = labels.conservative(v, {(r // 128, c // 128): t}, (1, 1))
            self.assertEqual(int(got.sum()), int(keep), (r, c))
        np.testing.assert_array_equal(labels.conservative(v, {}, (0, 0)), v)

    def test_no_edge_wrap_and_exact_distance(self):
        rng = np.random.default_rng(5)
        points = rng.integers(0, 512, (8, 2))
        train = {}
        for r, c in points:
            train.setdefault((r // 128, c // 128), labels.EMPTY.copy())[
                r % 128, c % 128
            ] = True
        for key in [(0, 0), (0, 1), (1, 1), (2, 0), (3, 3)]:
            v = rng.random((128, 128)) < 0.4
            row, col = np.indices(v.shape)
            row += key[0] * 128
            col += key[1] * 128
            expected = v.copy()
            for r, c in points:
                expected &= np.maximum(abs(row - r), abs(col - c)) >= 128
            np.testing.assert_array_equal(labels.conservative(v, train, key), expected)

    def test_reject_nonpublisher_or_looped_pagination(self):
        prefix = labels.FOLDER + "inklabels.zarr/"
        for url in ("https://example.org/?page=2", labels.API + prefix + "0"):
            session = Mock()
            session.get.return_value.links = {"next": {"url": url}}
            session.get.return_value.json.return_value = []
            with self.assertRaisesRegex(ValueError, "pagination"):
                labels.online_index(session, prefix)
            self.assertEqual(session.get.call_count, 1)

    def test_archive_integrity(self):
        arrays = {"truth": np.array([-1, 0, 1], np.int8)}
        with TemporaryDirectory() as d:
            p = Path(d) / "test.npz"
            np.savez_compressed(p, **arrays)
            labels.verify(p, arrays)
            for wrong in (
                {"truth": np.array([-1, 0, 1], np.int16)},
                {"truth": np.array([1, 0, -1], np.int8)},
                {"other": arrays["truth"]},
            ):
                with self.assertRaises(ValueError):
                    labels.verify(p, wrong)


def read_region(cache, name, start, end):
    """Independent direct channel extraction, including the halo across the tile roster."""
    index = json.loads((cache / (name + ".all.json")).read_bytes())
    r0, c0 = start
    r1, c1 = end
    region = np.zeros((r1 - r0, c1 - c0), np.uint8)
    for r in range(r0 // 128, (r1 + 127) // 128):
        for c in range(c0 // 128, (c1 + 127) // 128):
            xid = index[f"0.{r}.{c}"][1]
            payload = (cache / "w016-label-files" / xid).read_bytes()
            block = np.frombuffer(blosc.decompress(payload), np.uint8).reshape(
                21, 128, 128
            )[10]
            a, b = max(r0, r * 128), min(r1, r * 128 + 128)
            x, y = max(c0, c * 128), min(c1, c * 128 + 128)
            region[a - r0 : b - r0, x - c0 : y - c0] = block[
                a - r * 128 : b - r * 128, x - c * 128 : y - c * 128
            ]
    return region


@unittest.skipUnless(CACHE, "set W016_CACHE for the pinned, offline source checks")
class PublishedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Path(CACHE)
        cls.arrays, cls.report = labels.build(cls.cache)

    def test_published_counts_and_origins(self):
        self.assertEqual(self.report, json.loads((HERE / "counts.json").read_bytes()))
        rc = labels.plan(self.cache)
        np.testing.assert_array_equal(rc, self.arrays["origin_rc"])
        self.assertEqual(rc.tolist(), json.loads((HERE / "origins.json").read_bytes()))
        self.assertEqual(rc.shape, (23, 2))
        self.assertTrue((rc % 128 == 0).all())
        self.assertEqual(len(set(map(tuple, rc))), len(rc))
        for name in ("truth", "strict_truth"):
            self.assertEqual(self.arrays[name].shape, (23, 128, 128))
            self.assertEqual(self.arrays[name].dtype, np.int8)

    def test_direct_reconstruction_and_summed_area_exclusion(self):
        # A single summed-area table over a dense subcanvas bypasses the implementation's
        # sparse tile decoder, halo assembly, max filter and roster placement.
        rc = self.arrays["origin_rc"]
        low = rc.min(axis=0)
        high = rc.max(axis=0) + 128
        valid = read_region(self.cache, "validation_mask", low, high)
        ink = read_region(self.cache, "inklabels", low, high)
        train = read_region(self.cache, "supervision_mask", low - 127, high + 127)
        p = (
            np.pad(train, ((1, 0), (1, 0)))
            .cumsum(0, dtype=np.int32)
            .cumsum(1, dtype=np.int32)
        )
        nearby = p[255:, 255:] - p[:-255, 255:] - p[255:, :-255] + p[:-255, :-255]
        expected = np.where(valid, ink.astype(np.int8), -1)
        conservative = np.where(nearby == 0, expected, -1)
        for name, ref in (("truth", expected), ("strict_truth", conservative)):
            actual = np.full_like(ref, -1)
            for tile, (r, c) in zip(self.arrays[name], rc - low, strict=True):
                actual[r : r + 128, c : c + 128] = tile
            np.testing.assert_array_equal(actual, ref)

    def test_replay_publisher_pagination_and_corruption(self):
        # Simulate the bucket from locally captured data. No HTTP requests.
        indices = {
            k: json.loads((self.cache / (k + ".all.json")).read_bytes())
            for k in labels.LAYERS
        }
        seen = []

        def reply(url, timeout):
            self.assertTrue(
                url.startswith(
                    (labels.FILES + labels.FOLDER, labels.API + labels.FOLDER)
                )
            )
            suffix = url.split(labels.FOLDER, 1)[1]
            key, path = suffix.split(".zarr/")
            response = Mock()
            if url.startswith(labels.API):
                self.assertEqual(path.split("?")[0], "0")
                page = int(urlsplit(url).query.removeprefix("cursor=") or "0")
                prefix = labels.FOLDER + key + ".zarr/0/"
                chunks = list(indices[key].items())[1000 * page : 1000 * (page + 1)]
                records = [
                    {"type": "file", "path": prefix + k, "size": n, "xetHash": xid}
                    for k, (n, xid) in chunks
                ]
                if page == 0:
                    records.insert(0, {"type": "file", "path": prefix + ".zarray"})
                response.json.return_value = records
                response.links = (
                    {"next": {"url": url.split("?")[0] + f"?cursor={page + 1}"}}
                    if page < 3
                    else {}
                )
            elif path in labels.SUFFIX:
                response.content = (
                    self.cache / (key + labels.SUFFIX[path])
                ).read_bytes()
            else:
                self.assertTrue(path.startswith("0/0."))
                xid = indices[key][path[2:]][1]
                seen.append(xid)
                response.content = (self.cache / "w016-label-files" / xid).read_bytes()
            return response

        session = Mock()
        session.get.side_effect = reply
        with TemporaryDirectory() as d:
            rebuilt = Path(d) / "offline"
            arrays, report = labels.fetch(rebuilt, session=session)
            self.assertEqual(len(seen), 104)
            self.assertEqual(len(set(seen)), 104)
            self.assertEqual(self.report, report)
            for key in arrays:
                np.testing.assert_array_equal(self.arrays[key], arrays[key])
            with self.assertRaisesRegex(ValueError, "new cache"):
                labels.fetch(rebuilt, session=session)
            blob = rebuilt / "w016-label-files" / seen[0]
            raw = blob.read_bytes()
            blob.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            with self.assertRaisesRegex(ValueError, "Compressed annotation"):
                labels.build(rebuilt)
            blob.write_bytes(raw)
            (rebuilt / "validation_mask.all.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "annotation chunk"):
                labels.plan(rebuilt)


if __name__ == "__main__":
    unittest.main()
