"""Synthetic checks for support-only enumeration and cold-cache safety."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import w029_support as support


class SupportTest(unittest.TestCase):
    def test_edge_is_excluded_only_if_outside_intersection(self):
        v = np.zeros((257, 258), bool)
        s = np.zeros_like(v)
        s[-1, 0] = v[0, -1] = True
        s[127:129, 127:129] = v[127:129, 127:129] = True
        v[129, 129] = s[129, 129] = True
        report = support.census(v, s)
        self.assertEqual(report["intersection"], 5)
        self.assertEqual(report["incomplete_tail_rc"], [1, 2])
        self.assertEqual(
            [f["origin"] for f in report["fields"]],
            [[0, 0], [0, 128], [128, 0], [128, 128]],
        )
        self.assertEqual([f["n"] for f in report["fields"]], [1, 1, 1, 2])
        self.assertEqual([r["n"] for r in report["regions_4connected"]], [4, 1])
        self.assertEqual(
            report["regions_4connected"][0]["bounds_rc_half_open"],
            [[127, 127], [129, 129]],
        )
        self.assertEqual(
            report["fields"][1]["mask"],
            sha256((v & s)[:128, 128:256].tobytes()).hexdigest(),
        )
        for pair in ((v, s), (s.T, v.T)):
            a, b = pair
            with self.assertRaisesRegex(ValueError, "incomplete"):
                support.census(a | b, b)

    def test_no_false_eligibility(self):
        v = np.eye(128, dtype=bool)
        for a, b in ((v, ~v), (v, v[:10]), (v.astype(np.uint8), v)):
            with self.assertRaises(ValueError):
                support.census(a, b)

    def test_offline_and_unknown_objects(self):
        with (
            TemporaryDirectory() as cache,
            patch.object(support.requests, "get") as get,
        ):
            with self.assertRaises(FileNotFoundError):
                support.masks(cache)
            self.assertEqual(
                {k for k in support.PINS if "/c/" in k},
                {"validation.zarr/2/c/0/0", "supervision.zarr/2/c/0/0"},
            )
            with self.assertRaisesRegex(ValueError, "Unknown"):
                support._read(cache, "other.zarr/2/c/0/0", True)
            key = "validation.zarr/2/c/0/0"
            path = Path(cache) / support.PREFIX / key
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not the expected shard")
            with self.assertRaisesRegex(ValueError, "Changed support"):
                support._read(cache, key, True)
            get.assert_not_called()
