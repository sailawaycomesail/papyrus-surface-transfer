"""Offline synthetic tests for the PHerc0841 annotation reader."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import eight_classes as reader
import eight_labels as support
from test_nine_classes import _encoded


class ClassTest(unittest.TestCase):
    def test_signed_phase_and_disjoint_sparse_tiles(self):
        x = np.zeros((1032, 1040), np.uint8)
        x[12:40:3, 5:48:2] = 255
        x[1027, 1030] = 19
        x[0, 0] = 1
        v = np.zeros_like(x)
        v[:1024, :512] = 255
        s = np.zeros_like(x)
        s[:19, :512] = 255
        s[1024:, 1024:] = 255
        refs = {k: x[::k, ::k].copy() for k in (2, 4)}
        for b in refs.values():
            b[0, 0] = 9
            b[0, -1] = 99
        result = reader._audit_level(_encoded(x), [_encoded(v), _encoded(s)], refs)
        self.assertEqual(
            result["value_counts"],
            {str(i): int(n) for i, n in enumerate(np.bincount(x.ravel())) if n},
        )
        self.assertEqual(
            result["positive_outside_supervision"], np.count_nonzero((x > 0) & (s == 0))
        )
        for name, mask in (
            ("validation", v),
            ("supervision", s),
            ("intersection", v & s),
        ):
            n = np.count_nonzero(mask)
            p = np.count_nonzero(x[mask > 0])
            self.assertEqual(
                result["support"][name], {"pixels": n, "positive": p, "negative": n - p}
            )
        for k, b in refs.items():
            delta = result["mismatches_by_stride_and_phase_rc"][str(k)]
            for i, j in np.ndindex(k, k):
                a = x[i::k, j::k]
                for key, expected in (
                    ("raw", a != b),
                    ("binary", (a > 0) != (b > 0)),
                    ("fine_only", (a > 0) & (b == 0)),
                    ("coarse_only", (a == 0) & (b > 0)),
                ):
                    self.assertEqual(delta[key][i][j], np.count_nonzero(expected))

    def test_empty_and_bad_shapes(self):
        z = np.zeros((48, 36), np.uint8)
        all_valid = np.full_like(z, 255)
        a = _encoded(z)
        result = reader._audit_level(a, [_encoded(all_valid), a], {})
        self.assertEqual(
            result["support"]["intersection"],
            {"pixels": 0, "positive": 0, "negative": 0},
        )
        self.assertEqual(result["value_counts"], {"0": z.size})
        with self.assertRaises(ValueError):
            reader._audit_level(a, [a, _encoded(z[1:])], {})
        with self.assertRaises(ValueError):
            reader._audit_level(a, [a, a], {4: z[::2, ::2]})

    def test_synthetic_fetch_mismatch(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(reader, "keys", return_value=["toy"]),
            patch.object(reader.requests, "get") as get,
        ):
            with self.assertRaises(ValueError):
                reader._load(tmp, "example", "other", True, None)
            with self.assertRaises(FileNotFoundError):
                reader._load(tmp, "example", "toy", False, None)
            get.assert_not_called()
            get.return_value.status_code = 200
            get.return_value.content = b"synthetic"
            with self.assertRaises(ValueError):
                reader._load(tmp, "example", "toy", True, {})
            self.assertFalse((Path(tmp) / "toy").exists())
            raw, pin = reader._load(tmp, "example", "toy", True, None)
            self.assertEqual(
                reader._load(tmp, "example", "toy", False, pin), (raw, pin)
            )
            self.assertEqual(get.call_count, 2)

    def test_synthetic_capture_and_replay(self):
        segment = "example"
        paths = [f"fixture/{i}/c/0/0" for i in range(3)]
        arr = np.zeros((80, 92), np.uint8)
        arr[12:48:4, 8:72:8] = 127
        levels = []
        headers = {}
        pairs = {}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for l, k in enumerate(paths):
                a = arr[:: 2**l, :: 2**l]
                v = np.full_like(a, 255)
                s = (a > 0).astype("u1") * 255
                s[0, 0] = 255
                pairs[l] = {"validation": _encoded(v), "supervision": _encoded(s)}
                meta, data = _encoded(a)
                headers[k.removesuffix("c/0/0") + "zarr.json"] = meta
                f = folder / k
                f.parent.mkdir(parents=True)
                f.write_bytes(data)
                n = int(np.count_nonzero(s))
                levels.append(
                    {
                        "validation": {"pixels": int(a.size)},
                        "supervision": {"pixels": n},
                        "intersection": n,
                    }
                )
            census = {"levels": levels}
            package = {
                "segments": {segment: census},
                "source_hashes_sha256": support.SOURCES,
            }
            (folder / "support.json").write_text(json.dumps(package))
            with (
                patch.object(reader, "REPORT", folder / "classes.json"),
                patch.object(reader, "keys", return_value=paths),
                patch.object(support, "ROOT", folder),
                patch.object(support, "SEGMENTS", {segment: ()}),
                patch.object(support, "read", side_effect=lambda d, k, f: headers[k]),
                patch.object(support, "support", return_value=census),
                patch.object(
                    support, "source", side_effect=lambda d, k, a, l, f: pairs[l][a]
                ),
                patch.object(reader.requests, "get") as get,
            ):
                target, record = reader._segment(folder, segment, False, None)
                package = {
                    "source_base": reader.BASE,
                    "positive_rule": "uint8 > 0",
                    "segments": {segment: record},
                }
                reader.REPORT.write_text(json.dumps(package))
                np.testing.assert_array_equal(target, arr[::4, ::4] > 0)
                np.testing.assert_array_equal(reader.classes(folder, segment), target)
                record["levels"][1]["positive"] += 1
                reader.REPORT.write_text(json.dumps(package))
                with self.assertRaisesRegex(ValueError, "report mismatch"):
                    reader.classes(folder, segment)
                (folder / paths[-1]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Changed class shard"):
                    reader.classes(folder, segment)
                get.assert_not_called()
