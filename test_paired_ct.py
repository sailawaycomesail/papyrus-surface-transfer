# SPDX-License-Identifier: MIT
"""Real grid metadata, synthetic CT only. No live requests or study cache needed."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import google_crc32c
import numpy as np
import paired_ct as ct
import tifffile
from vc_delta3d import Delta3D

SEGMENT = "20250904233748"
CENTER = [21, 70]


def image(origin, shape, offset):
    z, y, x = np.ogrid[
        tuple(slice(start, start + n) for start, n in zip(origin, shape, strict=True))
    ]
    return ((z * 3 + y * 5 + x + offset) % 223 + 1).astype(np.uint8)


def synthetic_sources(report):
    """Create miniature responses just for this request, computing ranges independently."""
    prefixes, _ = ct._layout(ct.ledger())
    responses = {}
    shards = {}
    for role, plane in report["planes"].items():
        hist = role == "historical"
        side = 128 if hist else 64
        start = np.asarray(plane["origin_zyx"])
        initial = start // side
        count = (start + plane["shape_zyx"] - 1) // side - initial + 1
        for delta in np.ndindex(*count):
            ijk = initial + delta
            pos = tuple(ijk % 16)
            b = image(ijk * side, [side] * 3, 0 if hist else 9)
            host = ijk if hist else ijk // 16
            key = prefixes[role] + "/".join(map(str, host))
            if hist:
                responses[key] = b.tobytes()
            else:
                if key not in shards:
                    shards[key] = [
                        np.full((16, 16, 16, 2), ct.local_ct.EMPTY, dtype="<u8"),
                        1234,
                    ]
                index, begin = shards[key]
                code = Delta3D().encode(b)
                end = begin + len(code)
                responses[key + f".{begin}-{end - 1}"] = code
                index[pos] = [begin, len(code)]
                shards[key][1] = end
    for key, (index, _) in shards.items():
        body = index.tobytes()
        responses[key + ".-65540"] = body + struct.pack("<I", google_crc32c.value(body))
    return responses


class TestPairedCT(unittest.TestCase):
    def setUp(self):
        stop = patch.object(
            ct.requests.Session, "get", side_effect=AssertionError("network")
        )
        stop.start()
        self.addCleanup(stop.stop)

    def test_pinned_cold_plan(self):
        info = ct.ledger()
        self.assertEqual(len(ct.known_pins()), 3990)
        self.assertEqual(len(info["fields"]), 12)
        keys = set()
        for name, item in info["fields"].items():
            self.assertEqual(
                name, item["segment"] + "-" + "-".join(map(str, item["center_rc"]))
            )
            for p in item["planes"].values():
                keys.update(p["keys"])
        self.assertEqual(len(keys), 80)
        pins = ct.known_pins()
        self.assertEqual(sum(pins[k][0] for k in keys), 62232369)
        p = ct.plan(SEGMENT, CENTER)
        self.assertEqual(p["missing_bytes_upper"], 4582120)
        self.assertEqual(p["unresolved_december_zyx"], [])
        self.assertEqual(p["planes"]["historical"]["origin_zyx"], [1004, 2156, 2945])
        self.assertEqual(p["planes"]["december"]["z"], [992, 993, 994])
        self.assertEqual(ct._box([62.5, 63.5, 12.5], [100] * 3), [11, 37, 35])
        self.assertRaises(ValueError, ct._box, [5, 5, 10], [100] * 3)

    def test_invalid_and_budget(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            cache = root / "cache"
            for center in ([True, 70], [21.0, 70], [-1, 0], [0, 0], [21], [500000, 70]):
                self.assertRaises(ValueError, ct.plan, SEGMENT, center, cache)
            self.assertRaises(ValueError, ct.plan, "../bad", CENTER, cache)
            self.assertRaisesRegex(
                ValueError, "Incomplete cache", ct.read, SEGMENT, CENTER, cache
            )
            self.assertRaisesRegex(
                ValueError,
                "above --max-mib",
                ct.read,
                SEGMENT,
                CENTER,
                cache,
                fetch=True,
                max_mib=4,
            )
            self.assertRaises(ValueError, ct.read, SEGMENT, CENTER, cache, fetch=1)
            self.assertRaises(ValueError, ct.read, SEGMENT, CENTER, cache, max_mib=33)
            self.assertRaises(
                ValueError, ct.export, SEGMENT, CENTER, cache, root, fetch=True
            )
            self.assertFalse(cache.exists())

    def test_reject_bad_pinned_cache(self):
        cold = ct.plan(SEGMENT, CENTER)
        key = cold["planes"]["historical"]["keys"][0]
        with tempfile.TemporaryDirectory() as t:
            cache = Path(t)
            path = cache / key
            path.parent.mkdir(parents=True)
            path.write_bytes(bytes(128**3))
            self.assertRaisesRegex(
                ValueError,
                "digest mismatch",
                ct.read,
                SEGMENT,
                CENTER,
                cache,
                fetch=True,
            )
            path.unlink()
            path.symlink_to(cache / "does-not-exist")
            self.assertRaisesRegex(
                ValueError, "symbolic links", ct.plan, SEGMENT, CENTER, cache
            )

    def test_invalid_directory_and_payload(self):
        with tempfile.TemporaryDirectory() as t:
            cache = Path(t)
            a = ct._Cache(cache, {}, None)
            (cache / "abc").write_bytes(b"x")
            self.assertRaisesRegex(ValueError, "Unpinned", a.need, "abc", 1)
            self.assertRaisesRegex(
                ValueError, "CRC32C", ct._crc, bytes(ct.local_ct.INDEX_BYTES)
            )
            for record in [
                (ct.local_ct.EMPTY, ct.local_ct.EMPTY),
                (0, 0),
                (0, 1_000_001),
                (2**34, 1),
            ]:
                self.assertRaises(
                    ValueError, ct._span, struct.pack("<QQ", *record), (16, 32, 48)
                )
            payload = b"x" * 50
            with patch.object(ct.local_ct, "_download", return_value=payload):
                a = ct._Cache(cache, {"foo.1-50": [50, "0" * 64]}, budget=50)
                self.assertRaisesRegex(ValueError, "SHA-256", a.need, "foo.1-50", 50)
                self.assertFalse((cache / "foo.1-50").exists())

    def test_first_use_then_offline(self):
        # Strip the pins in this local mock only. Both first-use paths must remain safe.
        fixture = ct.ledger()
        for item in fixture["scans"].values():
            item["hashes"] = {}
        fixture.update(fields={}, december_spans_zyx={})
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(ct, "ledger", return_value=fixture),
        ):
            cache = Path(t) / "cache"
            out = Path(t) / "result"
            cold = ct.plan(SEGMENT, CENTER, cache)
            self.assertTrue(cold["unresolved_december_zyx"])
            self.assertFalse(cache.exists())
            sources = synthetic_sources(cold)
            self.assertLessEqual(
                sum(map(len, sources.values())), cold["missing_bytes_upper"]
            )
            visited = []

            def take(key):
                self.assertNotIn(key, visited)
                visited.append(key)
                return sources[key]

            def download(target, span, n):
                body = take(target + "." + span)
                self.assertEqual(len(body), n)
                return body

            with (
                patch.object(ct.local_v2, "_payload", side_effect=take),
                patch.object(ct.local_ct, "_download", side_effect=download),
            ):
                receipt = ct.export(SEGMENT, CENTER, cache, out, fetch=True)
            self.assertEqual(set(visited), set(sources))
            self.assertEqual(json.loads((out / "receipt.json").read_bytes()), receipt)
            self.assertEqual(ct.plan(SEGMENT, CENTER, cache)["missing_bytes_upper"], 0)
            arrays, again = ct.read(SEGMENT, CENTER, cache)
            self.assertEqual(again, receipt)
            self.assertEqual(ct.read(SEGMENT, CENTER, cache, fetch=True)[1], receipt)
            self.assertRaises(ValueError, ct.export, SEGMENT, CENTER, cache, out)
            for role, values in arrays.items():
                target = image(
                    cold["planes"][role]["origin_zyx"],
                    ct.SHAPE,
                    0 if role == "historical" else 9,
                )
                np.testing.assert_array_equal(target, values)
                np.testing.assert_array_equal(
                    target, tifffile.imread(out / f"{role}.tif")
                )
            first = cache / visited[0]
            first.write_bytes(b"0" * first.stat().st_size)
            self.assertRaisesRegex(
                ValueError,
                "digest mismatch",
                ct.read,
                SEGMENT,
                CENTER,
                cache,
                fetch=True,
            )


if __name__ == "__main__":
    unittest.main()
