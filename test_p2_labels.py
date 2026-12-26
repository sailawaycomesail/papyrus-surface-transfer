"""Class-free support checks and synthetic binary-reader tests for PHerc0500P2."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import p2_labels as p2
from nine_overlap import windows
from test_nine_classes import _encoded


class P2Support(unittest.TestCase):
    def test_source_boundary(self):
        keys = set(p2.pins())
        self.assertEqual(len(keys), 18)
        self.assertEqual(
            {k for k in keys if not k.endswith("/zarr.json")},
            {
                p2.PREFIX + f"{name}.zarr/{level}/c/0/0"
                for name in p2.SUPPORT
                for level in range(3)
            },
        )
        with TemporaryDirectory() as tmp, patch.object(p2, "_get") as get:
            for key in (
                p2.CLASS_KEY,
                "../other",
                p2.PREFIX + "supervision.zarr/3/c/0/0",
            ):
                with self.assertRaisesRegex(ValueError, "Unknown"):
                    p2.read(tmp, key, True)
            for args in [("inklabels", 2), ("supervision", True), ("validation", 3)]:
                with self.assertRaisesRegex(ValueError, "support mask"):
                    p2.source(tmp, *args, True)
            key = p2.PREFIX + "validation.zarr/2/c/0/0"
            with self.assertRaises(FileNotFoundError):
                p2.read(tmp, key)
            path = Path(tmp) / key
            path.parent.mkdir(parents=True)
            path.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "Changed"):
                p2.read(tmp, key, True)
            path.unlink()
            path.symlink_to("absent")
            with self.assertRaisesRegex(ValueError, "symlink"):
                p2.read(tmp, key, True)
            get.assert_not_called()

    def test_schema_and_pinned_cache(self):
        key = p2.PREFIX + "supervision.zarr/zarr.json"
        multi = {
            "axes": [{"name": k, "type": "space", "unit": "micrometer"} for k in "yx"],
            "datasets": [
                {
                    "path": str(i),
                    "coordinateTransformations": [{"type": "scale", "scale": [p, p]}],
                }
                for i, p in enumerate(p2.PITCH)
            ],
        }
        attrs = {
            "ome": {"multiscales": [multi]},
            "source_image": "unneeded",
            "canvas_size": [24760, 13880],
            "ink_republish": {
                "atlas_sample": "PHerc0500P2",
                "atlas_segment": "20250825181859--1",
                "resolution_um": 2.215,
                "canvas_offset_yx": [32.4, 34.0],
                "asset": "supervision",
            },
        }
        group = {"attributes": attrs, "node_type": "group", "zarr_format": 3}
        raw = json.dumps(group).encode()
        stamp = sha256(raw).hexdigest()
        with (
            TemporaryDirectory() as tmp,
            patch.object(p2, "pins", return_value={key: stamp}),
            patch.object(p2, "_get") as get,
        ):
            get.return_value = b"wrong response"
            with self.assertRaisesRegex(ValueError, "Unexpected public"):
                p2.read(tmp, key, True)
            self.assertFalse(any(Path(tmp).rglob("*")))
            get.return_value = raw
            self.assertEqual(p2.read(tmp, key, True), stamp.encode())
            self.assertEqual(p2.read(tmp, key), stamp.encode())
            self.assertEqual(get.call_count, 2)
            self.assertFalse((Path(tmp) / key).exists())
        multi["axes"].reverse()
        with self.assertRaisesRegex(ValueError, "axes"):
            p2._schema(json.dumps(group), "supervision")

    def test_intersection_mixed_regions_sparse_and_partial(self):
        v = np.ones((262, 275), bool)
        s = np.zeros_like(v)
        s[5, 126:132] = True
        s[6, 125] = True  # Only diagonal contact
        s[129, 129] = True
        v[129, 129] = False
        s[-1, -1] = True
        row = p2.roster(v, s)
        self.assertEqual(row["incomplete_tail_rc"], [6, 19])
        self.assertEqual(
            row["counts"]["intersection"]["pixels_in_incomplete_border"], 1
        )
        self.assertEqual([r["regions"] for r in row["sites"]], [[1, 2], [1]])
        self.assertEqual([r["tiles"] for r in row["regions"]], [2, 1, 0])
        self.assertEqual(row["occupancy"]["centers"], 7)
        self.assertEqual(row["occupancy"]["median"], 3.5)
        self.assertEqual(row["regions"][0]["bounds_rc_half_open"], [[5, 126], [6, 132]])
        empty = p2.roster(v, ~v)
        self.assertEqual(empty["sites"], [])
        self.assertIsNone(empty["occupancy"]["median"])

    def test_synthetic_raw_values_and_hash(self):
        # Exercise decoding in memory only, without calling the class loader.
        data = np.zeros((640, 560), np.uint8)
        data[1, 2], data[-1, -1] = 1, 177
        hdr, raw = _encoded(data)
        arr, stamp = p2._decode_marks(hdr, raw, sha256(raw).hexdigest())
        np.testing.assert_array_equal(arr, data)
        self.assertEqual(stamp["array_sha256"], sha256(data.tobytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            p2._decode_marks(hdr, raw + b"x", stamp["sha256"])
        with self.assertRaisesRegex(ValueError, "CRC32C"):
            p2._decode_marks(hdr, raw[:-1] + bytes([raw[-1] ^ 1]), None)

    def test_public_roster_contract(self):
        report = json.loads((p2.ROOT / "support.json").read_bytes())
        self.assertEqual(report["source_hashes_sha256"], p2.SOURCES)
        self.assertFalse(report["classes_read"])
        rows = report["level2_tiling"]["sites"]
        origins = [tuple(row["origin_rc"]) for row in rows]
        self.assertEqual(origins, sorted(set(origins)))
        self.assertEqual(len(origins), 248)
        self.assertEqual(sum(row["evaluation"] for row in rows), 2830770)
        self.assertTrue(all(len(row["regions"]) == 1 for row in rows))
        for level in report["levels"]:
            self.assertEqual(level["supervision_only"], 0)
            errors = np.array(level["supervision"]["mismatches_vs_level2_by_phase_rc"])
            np.testing.assert_array_equal(np.argwhere(errors == 0), [[0, 0]])

    @unittest.skipUnless(
        os.environ.get("P2_LABEL_CACHE"), "Set P2_LABEL_CACHE to check cached support"
    )
    def test_real_support_offline(self):
        with patch.object(p2, "_get", side_effect=AssertionError("offline only")):
            rebuilt = p2.report(os.environ["P2_LABEL_CACHE"])
        self.assertEqual(rebuilt, json.loads((p2.ROOT / "support.json").read_bytes()))
        # Independent occupancy test on the union of whole parent rectangles.
        rows = rebuilt["level2_tiling"]["sites"]
        origins = [row["origin_rc"] for row in rows]
        v, s = p2.masks(os.environ["P2_LABEL_CACHE"])
        parents = np.zeros_like(v)
        for y, x in origins:
            parents[y : y + 128, x : x + 128] = True
        counts = np.zeros(v.shape, np.uint8)
        keep = set()
        for y in range(0, v.shape[0] - 127, 64):
            for x in range(0, v.shape[1] - 127, 64):
                box = np.s_[y : y + 128, x : x + 128]
                if parents[box].all():
                    keep.add((y, x))
                    counts[box] += 1
        self.assertEqual(len(keep), 842)
        self.assertEqual(keep, set(windows(origins)))
        self.assertEqual(
            np.bincount(counts[v & s]).tolist(), [0, 965, 151288, 101492, 2577025]
        )


if __name__ == "__main__":
    unittest.main()
