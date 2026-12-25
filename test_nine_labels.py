"""Sparse fixture and optional replay of the PHerc0009B support census."""

import json
import os
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import google_crc32c
import numpy as np
from numcodecs import blosc

import nine_labels as reader


def _frame(data, table):
    trailer = table.tobytes()
    return data + trailer + struct.pack("<I", google_crc32c.value(trailer))


def _fixture(shape, order, seed):
    """Sparse, shuffled chunks in one deliberately padded final row/column."""
    hdr = {
        "shape": list(shape),
        "data_type": "uint8",
        "fill_value": 0,
        "zarr_format": 3,
        "node_type": "array",
        "codecs": [reader.SPEC],
        "storage_transformers": [],
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [1536, 1024]},
        },
    }
    truth = np.zeros((1536, 1024), np.uint8)
    table = np.full((3, 2, 2), reader.FILL, dtype="<u8")
    data = b""
    rng = np.random.default_rng(seed)
    for row, col in order:
        a = rng.integers(0, 2, (512, 512), dtype="u1") * 255
        truth[row * 512 : (row + 1) * 512, col * 512 : (col + 1) * 512] = a
        buf = blosc.compress(
            a, cname=b"zstd", clevel=3, shuffle=blosc.BITSHUFFLE, typesize=1
        )
        table[row, col] = len(data), len(buf)
        data += buf
    return json.dumps(hdr).encode(), data, table, truth[: shape[0], : shape[1]]


class SupportTest(unittest.TestCase):
    def test_phases(self):
        meta, data, t, truth = _fixture(
            (1037, 1001), [(2, 1), (0, 1), (0, 0), (1, 0)], 7707
        )
        raw = _frame(data, t)
        for k in (1, 2, 4):
            for i, j in np.ndindex(k, k):
                np.testing.assert_array_equal(
                    reader.strided(meta, raw, k, (i, j)), truth[i::k, j::k]
                )

    def test_joint_counts_and_phase_errors(self):
        sources = []
        truths = []
        for i, order in enumerate(([(2, 1), (0, 0), (1, 0)], [(0, 0), (0, 1), (1, 1)])):
            meta, data, t, truth = _fixture((1040, 1000), order, seed=i)
            sources.append((meta, _frame(data, t)))
            truths.append(truth.astype(bool))
        v, s = truths
        # Flip the reference so an absent chunk must also register mismatches.
        refs = [~a[::4, ::4] for a in truths]
        stats = reader.compare(sources, refs, 4)
        self.assertEqual(stats["overlap"], np.count_nonzero(v & s))
        self.assertEqual(stats["validation_only"], np.count_nonzero(v & ~s))
        self.assertEqual(stats["supervision_only"], np.count_nonzero(~v & s))
        for a, x, ref in zip(reader.SUPPORT, truths, refs, strict=True):
            for i, j in np.ndindex(4, 4):
                self.assertEqual(
                    stats[a]["mismatches_vs_level2_by_phase_rc"][i][j],
                    np.count_nonzero(x[i::4, j::4] != ref),
                )

    def test_invalid_data(self):
        meta, data, t, _ = _fixture((1037, 1001), [(0, 0), (0, 1)], 777)
        raw = _frame(data, t)
        bad = t.copy()
        bad[0, 1] = bad[0, 0]
        for corrupt in (
            raw[:-3],
            _frame(data, bad),
            raw[:-1] + bytes([raw[-1] ^ 1]),
            b"",
            _frame(b"\0" * len(data), t),
        ):
            with self.assertRaises(ValueError):
                list(reader.parts(meta, corrupt))
        m = json.loads(meta)
        m["fill_value"] = 255
        with self.assertRaises(ValueError):
            reader.index(json.dumps(m).encode(), raw)
        with self.assertRaises(ValueError):
            reader.boolean(np.array([0, 1, 255], np.uint8))

    def test_border_empty_and_full(self):
        v = np.zeros((9, 10), bool)
        s = v.copy()
        s[:4, :4] = True
        s[8, 9] = True
        result = reader.tiling(v, s, 4)
        self.assertIsNone(result["counts"]["validation"]["bounds_inclusive_rc"])
        self.assertEqual(result["validation_sites"], [])
        self.assertEqual(result["counts"]["supervision"]["full_tiles"], 1)
        self.assertEqual(
            result["counts"]["supervision"]["pixels_in_incomplete_border"], 1
        )
        v[7, 2] = True
        self.assertEqual(
            reader.tiling(v, s, 4)["validation_sites"],
            [{"origin_rc": [4, 0], "validation": 1, "supervision": 0}],
        )

    def test_whitelist_and_offline(self):
        keys = reader.pins()
        self.assertEqual(len(keys), 18)
        self.assertEqual(
            {k for k in keys if not k.endswith("zarr.json")},
            {
                reader.PREFIX + f"{a}.zarr/{level}/c/0/0"
                for a in reader.SUPPORT
                for level in range(3)
            },
        )
        key = reader.PREFIX + "validation.zarr/2/c/0/0"
        with TemporaryDirectory() as tmp, patch.object(reader.requests, "get") as get:
            with self.assertRaises(FileNotFoundError):
                reader.read(tmp, key)
            with self.assertRaises(ValueError):
                reader.source(tmp, "inklabels", 2, True)
            with self.assertRaises(ValueError):
                reader.read(tmp, reader.PREFIX + "inklabels.zarr/2/c/0/0", True)
            p = Path(tmp) / key
            p.parent.mkdir(parents=True)
            p.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                reader.read(tmp, key, True)
            get.assert_not_called()

    @unittest.skipUnless(
        os.getenv("NINE_LABEL_CACHE"),
        "supply NINE_LABEL_CACHE to replay the two support masks",
    )
    def test_local_replay(self):
        directory = Path(os.environ["NINE_LABEL_CACHE"])
        v, s = reader.masks(directory)
        self.assertEqual(v.shape, s.shape)
        self.assertEqual(v.shape, (6340, 5130))
        self.assertEqual((v.dtype, s.dtype), (np.bool_, np.bool_))
        self.assertEqual(int(np.count_nonzero(v & ~s)), 0)
        del v, s
        self.assertEqual(
            reader.support(directory),
            json.loads((reader.ROOT / "support.json").read_bytes()),
        )
