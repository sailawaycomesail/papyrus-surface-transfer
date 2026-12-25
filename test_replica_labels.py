"""Offline class-free tests. Set REPLICA_SUPPORT_CACHE to verify publisher bytes.

Only the separate REPLICA_INK_CACHE opt-in enables checks on ink values.
"""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numcodecs import blosc
from scipy.ndimage import distance_transform_cdt

import replica_labels as labels

SUPPORT = os.environ.get("REPLICA_SUPPORT_CACHE")
CLASSES = os.environ.get("REPLICA_INK_CACHE")


def source_plane(cache, name):
    """Independent dense decoder checking all 459 logical indices and edge padding."""
    root = Path(cache)
    index = json.loads((root / (name + ".all.json")).read_bytes())
    result = np.zeros((17 * 128, 27 * 128), np.uint8)
    decoded = {}
    for row, col in np.ndindex(17, 27):
        _, xid = index[f"0.{row}.{col}"]
        if xid not in decoded:
            raw = (root / "46527-label-files" / xid).read_bytes()
            full = np.frombuffer(blosc.decompress(raw), np.uint8).reshape(21, 128, 128)
            np.testing.assert_equal(np.count_nonzero(full), np.count_nonzero(full[10]))
            decoded[xid] = full[10].copy()
        result[128 * row : 128 * row + 128, 128 * col : 128 * col + 128] = decoded[xid]
    np.testing.assert_equal(result[2130:].sum() + result[:, 3455:].sum(), 0)
    return result[:2130, :3455].astype(bool)


class GeometryTests(unittest.TestCase):
    def test_complete_index_required(self):
        pin = labels.read(labels.SOURCE)["arrays"]["validation_mask"]
        with self.assertRaisesRegex(ValueError, "index"):
            labels.validate_index({"0.0.0": [1, "0" * 64]}, pin)

    def test_boundary_is_inclusive_and_diagonal(self):
        v = np.zeros((128, 128), bool)
        v[0, 0] = True
        for point, expected in [
            ((0, 0), True),
            ((1, 1), False),
            ((127, 0), True),
            ((127, 1), False),
        ]:
            t = np.zeros_like(v)
            t[point] = True
            a = labels.conservative(v, {(0, 0): t}, (1, 1))
            self.assertEqual(bool(a[0, 0]), expected)

    def test_origin_order(self):
        v = np.eye(128, dtype=bool)
        rc = labels.origins(
            {(15, 3): v, (12, 6): v, (15, 2): v, (15, 4): np.zeros_like(v)}
        )
        self.assertEqual(rc.tolist(), [[1536, 768], [1920, 256], [1920, 384]])


@unittest.skipUnless(SUPPORT, "set REPLICA_SUPPORT_CACHE to check private support")
class SupportTests(unittest.TestCase):
    def test_support_never_reads_class_index(self):
        original = Path.read_bytes
        paths = []

        def guard(path):
            paths.append(path.name)
            if "inklabels" in path.name or "46527_ink" in path.name:
                self.fail("Attempted an ink read before scoring")
            return original(path)

        with patch.object(Path, "read_bytes", guard):
            rc = labels.plan(SUPPORT)
            self.assertFalse(any("supervision" in s for s in paths))
            arrays, report = labels.support(SUPPORT)
        np.testing.assert_array_equal(rc, arrays["origin_rc"])
        self.assertEqual(rc.shape, (17, 2))
        self.assertEqual(report["partial_canvas_tiles"], [])
        self.assertEqual(report["training_pixels"], 428993)
        self.assertEqual(report["validation_pixels"], 161051)
        self.assertEqual(report["strict_pixels"], 77225)
        self.assertEqual(report["strict_nonempty_tiles"], 10)

    def test_dense_chessboard_reference(self):
        validation = source_plane(SUPPORT, "validation_mask")
        training = source_plane(SUPPORT, "supervision_mask")
        self.assertFalse(np.any(validation & training))
        dist = distance_transform_cdt(~training, metric="chessboard")
        arrays, _ = labels.support(SUPPORT)
        for key, want in [
            ("validation", validation),
            ("strict", validation & (dist >= 128)),
        ]:
            actual = np.zeros_like(want)
            for (r, c), tile in zip(arrays["origin_rc"], arrays[key], strict=True):
                actual[r : r + 128, c : c + 128] = tile
            np.testing.assert_array_equal(actual, want)


@unittest.skipUnless(CLASSES, "set REPLICA_INK_CACHE separately to check classes")
class ClassTests(unittest.TestCase):
    def test_direct_class_alignment(self):
        ink = source_plane(CLASSES, "inklabels")
        support, _ = labels.support(CLASSES)
        arrays, report = labels.build(CLASSES)
        self.assertEqual(report["training_marked_ink"], 127043)
        for name, expected in [
            ("validation", (161051, 60127, 11)),
            ("conservative", (77225, 38061, 8)),
        ]:
            self.assertEqual(
                tuple(
                    report[name][k] for k in ("pixels", "marked_ink", "two_class_tiles")
                ),
                expected,
            )
        np.testing.assert_array_equal(arrays["origin_rc"], support["origin_rc"])
        for label, mask in [("truth", "validation"), ("strict_truth", "strict")]:
            self.assertEqual(arrays[label].dtype, np.int8)
            self.assertEqual(arrays[label].shape, (17, 128, 128))
            for i, (r, c) in enumerate(arrays["origin_rc"]):
                expected = np.where(
                    support[mask][i], ink[r : r + 128, c : c + 128].astype(np.int8), -1
                )
                np.testing.assert_array_equal(arrays[label][i], expected)
        self.assertEqual(
            report["training_marked_ink"] + report["validation"]["marked_ink"],
            int(ink.sum()),
        )


if __name__ == "__main__":
    unittest.main()
