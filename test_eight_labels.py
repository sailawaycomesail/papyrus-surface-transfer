"""Synthetic and optional cached checks for class-free PHerc0841 support."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import eight_labels as labels
from test_nine_classes import _encoded


class SupportTest(unittest.TestCase):
    def test_whitelist_offline_and_validation(self):
        pins = labels.pins()
        self.assertEqual(len(pins), 54)
        self.assertEqual(
            {k for k in pins if not k.endswith("/zarr.json")},
            {
                labels.prefix(s) + f"{a}.zarr/{l}/c/0/0"
                for s in labels.SEGMENTS
                for a in labels.SUPPORT
                for l in range(3)
            },
        )
        self.assertTrue(
            all("inklabels" not in k or k.endswith("zarr.json") for k in pins)
        )
        with TemporaryDirectory() as tmp, patch.object(labels.requests, "get") as get:
            for unknown in ("w00", "../other", 23):
                with self.assertRaises(ValueError):
                    labels.masks(tmp, unknown, True)
            with self.assertRaises(ValueError):
                labels.read(tmp, "../outside", True)
            key = next(iter(pins))
            with self.assertRaises(FileNotFoundError):
                labels.read(tmp, key)
            f = Path(tmp) / key
            f.parent.mkdir(parents=True)
            f.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                labels.read(tmp, key, True)
            get.assert_not_called()

    def test_intersection_edge_and_connectivity(self):
        v = np.ones((260, 267), bool)
        s = np.zeros_like(v)
        s[10:15, 120:133] = True
        s[15, 133] = True  # diagonal contact, not 4-connected
        s[128:256, 128:256] = True
        s[-1, -1] = True
        s[75, 75] = True
        v[75, 75] = False
        result = labels.field_report(v, s)
        self.assertEqual(result["evaluation_4connected_sizes"], [65, 1, 16384, 1])
        self.assertEqual(
            result["counts"]["intersection"]["pixels_in_incomplete_border"], 1
        )
        self.assertEqual([t["evaluation"] for t in result["sites"]], [40, 26, 16384])
        self.assertEqual(result["sites"][0]["supervision"], 41)
        self.assertEqual(result["sites"][0]["validation"], 16383)
        self.assertEqual(labels.field_report(~v, np.zeros_like(v))["sites"], [])

    def test_overlap_and_every_phase(self):
        v = np.zeros((1032, 1040), np.uint8)
        s = v.copy()
        v[513:, 5:530] = 255
        s[700:1030, 502:1030] = 255
        ref = [~x[::4, ::4].astype(bool) for x in (v, s)]
        result = labels.census([_encoded(v), _encoded(s)], ref, 4)
        self.assertEqual(result["intersection"], np.count_nonzero(v & s))
        self.assertEqual(result["validation_only"], np.count_nonzero(v & ~s))
        self.assertEqual(result["supervision_only"], np.count_nonzero(s & ~v))
        for name, a, b in zip(labels.SUPPORT, (v, s), ref, strict=True):
            for i, j in np.ndindex(4, 4):
                self.assertEqual(
                    result[name]["mismatches_vs_level2_by_phase_rc"][i][j],
                    np.count_nonzero((a[i::4, j::4] > 0) != b),
                )

    @unittest.skipUnless(
        os.getenv("EIGHT_LABEL_CACHE"), "Set EIGHT_LABEL_CACHE to verify local masks"
    )
    def test_cached_masks(self):
        cache = Path(os.environ["EIGHT_LABEL_CACHE"])
        rebuilt = labels.report(cache)
        self.assertEqual(
            rebuilt, json.loads((labels.ROOT / "support.json").read_bytes())
        )
        for seg, n, k in zip(
            labels.SEGMENTS, (1520879, 933802, 1215000), (132, 86, 105), strict=True
        ):
            v, s = labels.masks(cache, seg)
            self.assertEqual(int((v & s).sum()), n)
            self.assertFalse((s & ~v).any())
            sites = rebuilt["segments"][seg]["level2_tiling"]["sites"]
            self.assertEqual(len(sites), k)
            self.assertEqual(sum(t["evaluation"] for t in sites), n)
