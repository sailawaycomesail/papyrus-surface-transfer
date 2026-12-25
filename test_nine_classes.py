"""Synthetic PHerc0009B class checks. No real annotation values are required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numcodecs import blosc

import nine_classes as reader
import nine_labels as masks
from test_nine_labels import _frame


def _encoded(canvas):
    h, w = canvas.shape
    rows, cols = (h + 511) // 512, (w + 511) // 512
    hdr = {
        "shape": [h, w],
        "data_type": "uint8",
        "fill_value": 0,
        "zarr_format": 3,
        "node_type": "array",
        "codecs": [masks.SPEC],
        "storage_transformers": [],
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [rows * 512, cols * 512]},
        },
    }
    table = np.full((rows, cols, 2), masks.FILL, dtype="<u8")
    data = b""
    for i, j in np.ndindex(rows, cols):
        x = canvas[i * 512 : i * 512 + 512, j * 512 : j * 512 + 512]
        if not x.any():
            continue
        a = np.zeros((512, 512), np.uint8)
        a[: x.shape[0], : x.shape[1]] = x
        packed = blosc.compress(
            a, cname=b"zstd", clevel=3, shuffle=blosc.BITSHUFFLE, typesize=1
        )
        table[i, j] = len(data), len(packed)
        data += packed
    return json.dumps(hdr).encode(), _frame(data, table)


class ClassTest(unittest.TestCase):
    def test_sparse_multivalued_counts_and_phases(self):
        a = np.zeros((1040, 1000), np.uint8)
        a[0:500:4, 3:500:4] = 255
        a[1033, 995] = 31
        a[0, 0] = 7
        v = np.zeros_like(a)
        v[:100, :100] = 255
        s = v.copy()
        s[1033, 995] = 255
        refs = {k: a[::k, ::k].copy() for k in (2, 4)}
        for b in refs.values():
            b[0, 0] = 3
            b[150, 160] = 255
        out = reader._level(_encoded(a), [_encoded(v), _encoded(s)], refs)
        self.assertEqual(
            out["n_positive_outside_supervision"], np.count_nonzero((a > 0) & (s == 0))
        )
        self.assertEqual(
            out["support"]["validation"]["n_positive"], np.count_nonzero(a[v > 0])
        )
        self.assertEqual(
            out["value_counts"],
            {str(i): int(n) for i, n in enumerate(np.bincount(a.ravel())) if n},
        )
        for k, b in refs.items():
            errors = out["mismatches_by_stride_and_phase_rc"][str(k)]
            for i, j in np.ndindex(k, k):
                view = a[i::k, j::k]
                self.assertEqual(errors["raw"][i][j], np.count_nonzero(view != b))
                self.assertEqual(
                    errors["binary"][i][j], np.count_nonzero((view > 0) != (b > 0))
                )
        self.assertEqual(errors["raw"][0][0], 2)
        self.assertEqual(errors["binary"][0][0], 1)

    def test_mask_failure_and_empty_labels(self):
        z = np.zeros((16, 12), np.uint8)
        x = z.copy()
        x[3, 4] = 255
        with self.assertRaisesRegex(ValueError, "outside supervision"):
            reader._level(_encoded(z), [_encoded(x), _encoded(z)], {})
        with self.assertRaisesRegex(ValueError, "Different support"):
            reader._level(_encoded(z), [_encoded(z[:-1]), _encoded(z)], {})
        out = reader._level(_encoded(z), [_encoded(x), _encoded(x)], {})
        self.assertEqual(out["support"]["validation"]["n_negative"], 1)
        self.assertEqual(out["value_counts"], {"0": 192})

    def test_pin_and_fetch(self):
        key = "fixture"
        with (
            TemporaryDirectory() as tmp,
            patch.object(reader, "KEYS", (key,)),
            patch.object(reader.requests, "get") as get,
        ):
            with self.assertRaises(FileNotFoundError):
                reader._payload(tmp, key, False, None)
            with self.assertRaises(ValueError):
                reader._payload(tmp, "../other", True, None)
            get.assert_not_called()
            get.return_value.content = b"synthetic"
            get.return_value.status_code = 200
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                reader._payload(tmp, key, True, {})
            self.assertFalse((Path(tmp) / key).exists())
            raw, pin = reader._payload(tmp, key, True, None)
            self.assertEqual(reader._payload(tmp, key, False, pin), (raw, pin))
            (Path(tmp) / key).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                reader._payload(tmp, key, True, pin)
            self.assertEqual(get.call_count, 2)

    def test_record_replay_and_change(self):
        a = np.zeros((96, 80), np.uint8)
        a[8::4, 12::4] = 43
        support = {"source_hashes_sha256": masks.SOURCES, "levels": []}
        keys = tuple(f"fixture/{i}/c/0/0" for i in range(3))
        headers = {}
        sources = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, key in enumerate(keys):
                b = a[:: 2**i, :: 2**i]
                path = root / key
                path.parent.mkdir(parents=True)
                meta, raw = _encoded(b)
                path.write_bytes(raw)
                headers[key.removesuffix("c/0/0") + "zarr.json"] = meta
                sources[i] = _encoded(np.full_like(b, 255))
                support["levels"].append(
                    {k: {"positive_mask_pixels": b.size} for k in masks.SUPPORT}
                )
            (root / "support.json").write_text(json.dumps(support))
            with (
                patch.object(reader, "KEYS", keys),
                patch.object(reader, "REPORT", root / "classes.json"),
                patch.object(masks, "ROOT", root),
                patch.object(masks, "read", side_effect=lambda _, k, f: headers[k]),
                patch.object(masks, "support", return_value=support),
                patch.object(
                    masks, "source", side_effect=lambda _, name, i, f: sources[i]
                ),
                patch.object(reader.requests, "get") as get,
            ):
                marked, report = reader._audit(root, False, None)
                np.testing.assert_array_equal(marked, a[::4, ::4] > 0)
                reader.REPORT.write_text(json.dumps(report))
                np.testing.assert_array_equal(reader.classes(root), marked)
                report["levels"][2]["n_positive"] += 1
                reader.REPORT.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "audit differs"):
                    reader.classes(root)
                (root / keys[0]).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "pin mismatch"):
                    reader.classes(root)
                get.assert_not_called()
