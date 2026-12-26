# SPDX-License-Identifier: MIT
"""Small generated NCF1 frames inside synthetic Zarr v3 shards. No scan data or network."""

import copy
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from depth_check import v3_read, v3_spec


def spec():
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1025, 1026, 1027],
        "data_type": "uint8",
        "fill_value": 0,
        "storage_transformers": [],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1024] * 3}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [64] * 3,
                    "index_location": "end",
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"},
                    ],
                    "codecs": [
                        {"name": "bytes"},
                        {
                            "name": "vc-delta3d",
                            "configuration": {"predictor": "fast", "quant": 1},
                        },
                    ],
                },
            }
        ],
    }


def shard_bytes(payload, entries):
    import google_crc32c

    index = np.full((16, 16, 16, 2), 2**64 - 1, dtype="<u8")
    for key, pair in entries.items():
        index[key] = pair
    b = index.tobytes()
    return payload + b + struct.pack("<I", google_crc32c.value(b))


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "c/0/0/0"
        self.path.parent.mkdir(parents=True)
        self.key = (1, 2, 3)
        self.other = (4, 3, 2)
        self.empty = (0, 0, 0)
        self.end = (16, 16, 16)
        self.meta = spec()

    def read(self, keys=None):
        return v3_read(self.root, self.meta, [self.key] if keys is None else keys)

    def test_header_only_and_rejections(self):
        m = self.meta
        with patch.dict(sys.modules, {"google_crc32c": None, "vc_delta3d": None}):
            self.assertEqual(
                v3_spec(m), ((1025, 1026, 1027), (64, 64, 64), np.dtype("u1"))
            )
            m["codecs"][0]["configuration"]["codecs"][0]["configuration"] = {
                "endian": "little"
            }
            self.assertEqual(v3_spec(m)[1], (64,) * 3)
        for change in [
            {"node_type": "group"},
            {"shape": [1, 2, 3]},
            {"shape": [32.5, 48, 12]},
            {"dimension_names": ["x", "y", "z"]},
            {"fill_value": False},
            {"data_type": "uint16"},
            {"chunk_key_encoding": {"name": "v2"}},
            {"storage_transformers": [{"name": "unknown"}]},
            {
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [64] * 3},
                }
            },
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                v3_spec(m | change)
        for change in [
            {"index_location": "start"},
            {"chunk_shape": [128] * 3},
            {"index_codecs": [{"name": "bytes"}]},
        ]:
            mod = copy.deepcopy(m)
            mod["codecs"][0]["configuration"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                v3_spec(mod)
        for level in (2, True, 1.0):
            mod = copy.deepcopy(m)
            mod["codecs"][0]["configuration"]["codecs"][1]["configuration"]["quant"] = (
                level
            )
            with self.assertRaises(ValueError):
                v3_spec(mod)

    def test_exact_selected_reads_and_zero(self):
        from vc_delta3d import Delta3D

        raw = np.arange(64**3, dtype=np.uint8).reshape((64,) * 3)
        payload = Delta3D().encode(raw)
        other = Delta3D().encode(np.zeros_like(raw))
        blob = shard_bytes(
            other + payload,
            {self.other: (0, len(other)), self.key: (len(other), len(payload))},
        )
        self.path.write_bytes(blob)
        seen = []
        original = Path.open

        class Observer:
            def __init__(self, *args, **kwargs):
                self.file = original(*args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.file.close()

            def __getattr__(self, name):
                return getattr(self.file, name)

            def read(self, n):
                seen.append((self.file.tell(), n))
                return self.file.read(n)

        with patch.object(
            Path, "open", lambda path, *a, **kw: Observer(path, *a, **kw)
        ):
            chunks, rows = self.read([self.key, self.key, self.empty, self.end])
        self.assertEqual(seen, [(len(blob) - 65540, 65540), (len(other), len(payload))])
        np.testing.assert_array_equal(chunks[self.key], raw)
        self.assertIsNone(chunks[self.empty])
        self.assertIsNone(chunks[self.end])
        self.assertEqual(
            [r["kind"] for r in rows],
            ["index", "absent_chunk", "payload", "absent_shard"],
        )
        self.assertEqual(rows[2]["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(rows[0]["sha256"], hashlib.sha256(blob[-65540:]).hexdigest())
        self.assertNotIn(str(self.root), json.dumps(rows))
        zero = self.read([self.other])[0][self.other]
        self.assertIsNotNone(zero)
        self.assertEqual(zero.shape, (64,) * 3)
        self.assertFalse(zero.any())
        # The final partial block still stores a full padded frame in the last shard.
        tail = self.root / "c/1/1/1"
        tail.parent.mkdir(parents=True)
        tail.write_bytes(shard_bytes(payload, {self.empty: (0, len(payload))}))
        np.testing.assert_array_equal(self.read([self.end])[0][self.end], raw)

    def test_invalid_input_and_budget(self):
        for bad in [
            (0, -1, 0),
            (False, 0, 1),
            (0, 17, 1),
            ("1", 2, 3),
            (1, 2),
            [1, 3, 0.0],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read([bad])
        with self.assertRaises(ValueError):
            self.read(list(np.ndindex((5, 16, 16))))

    def test_invalid_crc_bounds_overlap_and_truncation(self):
        sentinel = 2**64 - 1
        blob = shard_bytes(b"", {})
        for part in [blob[:-3], blob[:-1] + bytes([blob[-1] ^ 1])]:
            self.path.write_bytes(part)
            with self.assertRaises(ValueError):
                self.read()
        for pair in [
            (sentinel, 1),
            (17, sentinel),
            (0, 0),
            (0, 33),
            (32, 1),
            (5, 6),
            (0, 1_048_577),
        ]:
            self.path.write_bytes(
                shard_bytes(bytes(32), {self.key: pair, self.other: (4, 4)})
            )
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.read()

    def test_invalid_selected_frame(self):
        from vc_delta3d import Delta3D

        raw = np.arange(64**3, dtype=np.uint8).reshape((64,) * 3)
        good = Delta3D().encode(raw)
        for bad in [
            good[:-1],
            good[:10],
            b"nope" + good[4:],
            good[:8] + b" " + good[9:],
        ]:
            self.path.write_bytes(shard_bytes(bad, {self.key: (0, len(bad))}))
            with self.assertRaises(ValueError):
                self.read()

    def test_optional_decoder_message(self):
        self.path.write_bytes(shard_bytes(b"", {}))
        with (
            patch.dict(sys.modules, {"google_crc32c": None}),
            self.assertRaisesRegex(ValueError, "google-crc32c"),
        ):
            self.read()

    def test_reject_symlinks(self):
        try:
            self.path.symlink_to(self.root / "missing")
        except OSError:
            self.skipTest("Cannot create a symlink on this system")
        with self.assertRaises(ValueError):
            self.read()
        self.path.unlink()
        branch = self.path.parent
        branch.rmdir()
        branch.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.read()
        link = self.root / "alias"
        link.symlink_to(self.root / "c", target_is_directory=True)
        with self.assertRaises(ValueError):
            v3_read(link / "0", self.meta, [self.empty])


if __name__ == "__main__":
    unittest.main()
