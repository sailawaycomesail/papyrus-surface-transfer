"""Offline decoder tests using generated pixels and independently specified layouts."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import google_crc32c
import numpy as np
from numcodecs import blosc

from canvas_guard import Refused, index, lookup, sha
from historical_reader import cases
import mirror_decode as md


def pack(data):
    return blosc.compress(
        data.ravel(), cname=b"zstd", clevel=3, shuffle=blosc.BITSHUFFLE
    )


def signed(payload, table):
    return payload + table + struct.pack("<I", google_crc32c.value(table))


def header(y, x):
    """Regenerate the exact public header and independently verify its release hash."""
    blob = {
        "name": "blosc",
        "configuration": {
            "typesize": 1,
            "cname": "zstd",
            "clevel": 3,
            "shuffle": "bitshuffle",
            "blocksize": 0,
        },
    }
    shard = {
        "chunk_shape": [512, 512],
        "codecs": [{"name": "bytes"}, blob],
        "index_codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c"},
        ],
        "index_location": "end",
    }
    data = {
        "shape": [y, x],
        "data_type": "uint8",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [(n + 511) // 512 * 512 for n in (y, x)]},
        },
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "sharding_indexed", "configuration": shard}],
        "attributes": {},
        "dimension_names": ["y", "x"],
        "zarr_format": 3,
        "node_type": "array",
        "storage_transformers": [],
    }
    return json.dumps(data, indent=2).encode()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class Decoder(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.row = lookup(index(), "20250919125754")

    def prepare(self, sid, *, sparse=False):
        row = lookup(index(), sid)
        d, y, x = row["target"]["shape_zyx"]
        compressed = sid == "20240304141531"
        base = self.root / row["target"]["key"] / "2"
        desc = {
            "zarr_format": 2,
            "shape": [d, y // 4, x // 4],
            "chunks": [d, 128, 128],
            "dtype": "|u1",
            "compressor": {"id": "blosc", "clevel": 3} if compressed else None,
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": "." if compressed else "/",
        }
        write(base / ".zarray", json.dumps(desc).encode())
        z, yy, xx = np.ogrid[:d, :256, :256]
        image = ((z + yy * 3 + xx * 5) % 251).astype("u1")
        for r, c in np.ndindex(2, 2):
            tile = image[:, r * 128 : (r + 1) * 128, c * 128 : (c + 1) * 128]
            key = f"0.{r}.{c}" if compressed else f"0/{r}/{c}"
            write(base / key, pack(tile) if compressed else tile.tobytes())
        want = {"image": image}
        for n, name in enumerate(cases()[sid]["arrays"]):
            a = np.zeros((256, 256), dtype="u1")
            a[(7 * n) :: 3, (2 * n) :: 4] = 255
            if sparse and name == "inklabels":
                a[:] = 0
            want["label" if n == 0 else name] = a
            arr = (self.root / row["labels"]["key"]).parent / (name + ".zarr") / "0"
            write(arr / "zarr.json", header(y, x))
            table = np.full(
                ((y + 511) // 512, (x + 511) // 512, 2), 2**64 - 1, dtype="<u8"
            )
            data = bytearray()
            for r, c in np.ndindex(2, 2):
                if sparse and name == "inklabels":
                    continue
                # Poison off-grid samples so the wrong phase cannot pass.
                v = np.full((512, 512), 123, dtype="u1")
                v[::4, ::4] = a[r * 128 : r * 128 + 128, c * 128 : c * 128 + 128]
                part = pack(v)
                table[r, c] = len(data), len(part)
                data.extend(part)
            write(arr / "c/0/0", signed(bytes(data), table.tobytes()))
        self.row = row
        return want

    def compare(self, sid):
        want = self.prepare(sid)
        actual = md.decode(self.root, self.row, (127, 93), (72, 104))
        self.assertEqual(actual.keys(), want.keys())
        for role, arr in actual.items():
            self.assertEqual(arr.dtype, np.uint8)
            np.testing.assert_array_equal(arr, want[role][..., 127:199, 93:197])

    def test_raw_crossing(self):
        self.compare("20250919125754")

    def test_blosc_dot_separator(self):
        self.compare("20240304141531")

    def test_supervision_only(self):
        self.compare("20250831000000")

    def test_every_descriptor(self):
        roles = cases()
        count = 0
        for row in index():
            spec = roles[row["segment"]]
            digest = sha(header(*row["labels"]["canvas_yx"]))
            for name in spec["arrays"]:
                self.assertEqual(spec["extras"][name + ".zarr/0/zarr.json"], digest)
                count += 1
        self.assertEqual(count, 42)

    def test_exact_last_position(self):
        for row in index():
            y, x = (v // 4 for v in row["labels"]["canvas_yx"])
            md._window(row, (y - 1, x - 1), (1, 1))
            with self.assertRaises(Refused):
                md._window(row, (y - 1, x - 1), (2, 1))

    def test_bad_arguments(self):
        for origin, shape in [
            ((0, 0), (1, 513)),
            ((0, 0), (0, 1)),
            ((False, 0), (1, 1)),
            ((1,), (1, 1)),
            ((1, 1), (1.0, 1)),
            ((-1, 0), (1, 1)),
        ]:
            with self.assertRaises(Refused):
                md._window(self.row, origin, shape)

    def test_maximum_crossing(self):
        coverage = np.zeros((512, 512), dtype="u1")
        tiles = list(md._tiles((127, 127), (512, 512)))
        self.assertEqual(len(tiles), 25)
        for _, _, dst in tiles:
            coverage[dst] += 1
        self.assertTrue((coverage == 1).all())

    def test_exact_endpoint(self):
        self.assertEqual([p for p, _, _ in md._tiles((1, 2), (127, 126))], [(0, 0)])

    def test_wrong_row(self):
        with self.assertRaises(Refused):
            md._window(dict(self.row, volume="other"), (0, 0), (1, 1))

    def test_sparse_inner_but_required_outer(self):
        self.prepare(self.row["segment"], sparse=True)
        out = md.decode(self.root, self.row, (1, 1), (2, 2))
        self.assertFalse(out["label"].any())
        (self.root / self.row["labels"]["key"] / "0/c/0/0").unlink()
        with self.assertRaises(Refused):
            md.decode(self.root, self.row, (1, 1), (2, 2))

    def test_no_image_fill(self):
        self.prepare(self.row["segment"])
        key = self.root / self.row["target"]["key"] / "2/0/0/1"
        key.unlink()
        with self.assertRaises(Refused):
            md.decode(self.root, self.row, (127, 127), (2, 2))

    def test_short_tile(self):
        self.prepare(self.row["segment"])
        (self.root / self.row["target"]["key"] / "2/0/0/0").write_bytes(b"x")
        with self.assertRaises(Refused):
            md.decode(self.root, self.row, (0, 0), (1, 1))

    def test_bad_label_header(self):
        self.prepare(self.row["segment"])
        (self.root / self.row["labels"]["key"] / "0/zarr.json").write_bytes(b"{}")
        with self.assertRaises(Refused):
            md.decode(self.root, self.row, (0, 0), (1, 1))

    def test_bad_image_header(self):
        self.prepare(self.row["segment"])
        p = self.root / self.row["target"]["key"] / "2/.zarray"
        meta = json.loads(p.read_bytes())
        for raw in (
            b"{",
            json.dumps(dict(meta, order="F")).encode(),
            json.dumps(dict(meta, fill_value=False)).encode(),
        ):
            p.write_bytes(raw)
            with self.assertRaises(Refused):
                md.decode(self.root, self.row, (0, 0), (1, 1))

    def test_short_index(self):
        with self.assertRaises(Refused):
            md._shard(bytes(19), 1, 1)

    def test_bad_index_crc(self):
        with self.assertRaises(Refused):
            md._shard(bytes(20), 1, 1)

    def test_unpaired_fill_or_out_of_range(self):
        for pair in ((md.FILL, 16), (0, md.FILL), (0, 15), (1, 16)):
            with self.assertRaises(Refused):
                md._shard(signed(bytes(16), struct.pack("<QQ", *pair)), 1, 1)

    def test_overlap(self):
        with self.assertRaises(Refused):
            md._shard(signed(bytes(32), struct.pack("<QQQQ", 0, 16, 15, 16)), 1, 129)

    def test_frame_size_checked_before_codec(self):
        with patch.object(blosc, "decompress", side_effect=AssertionError):
            for a in (
                bytes(15),
                bytes(100),
                struct.pack("<4B3I", 2, 1, 0, 1, 2**31, 16, 16),
            ):
                with self.assertRaises(Refused):
                    md._unpack(a, 16)

    def test_disagreement_refused(self):
        left = {"image": np.zeros(1, dtype="u1")}
        for right in ({"image": np.ones(1, dtype="u1")}, {}):
            with (
                patch.object(md, "decode", return_value=left),
                patch.object(md, "native", return_value=right),
                self.assertRaises(Refused),
            ):
                md.compare(self.root, self.row, (0, 0), (1, 1))


if __name__ == "__main__":
    unittest.main()
