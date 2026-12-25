"""Synthetic PHerc0814 calibration and surface tests. No cache or network needed."""

import unittest
from unittest.mock import patch

import numpy as np

from replica_geometry import (
    EXTENT,
    FIXED,
    SHAPE,
    ReplicaRevision2,
    diagnostic,
    original,
)
from test_cross_geometry import example


class ReplicaGeometryTests(unittest.TestCase):
    def test_direction_and_kernel(self):
        record = example()
        with self.assertRaises(ValueError):
            ReplicaRevision2(record)
        record["fixed_volume"] = FIXED
        reg = ReplicaRevision2(record, batch=1)
        np.testing.assert_allclose(
            reg([[1, 2, 3], [7, 10, 3]]), [[6, 4, 9], [17, 19, 9]]
        )
        np.testing.assert_allclose(reg.inverse([5, 4, 9]), [3, 2, 4])
        record["deformation"]["kernel"] = "+r"
        with self.assertRaises(ValueError):
            ReplicaRevision2(record)

    def test_checker_rejects_mask_or_coordinate_change(self):
        reg = ReplicaRevision2({**example(), "fixed_volume": FIXED})
        g = np.array([[[1, 2, 3], [-1, -1, -1], [7, 10, 3]]], np.float32)
        t2 = np.array([[[6, 4, 9], [-1, -1, -1], [17, 19, 9]]], np.float32)
        d = diagnostic(g, t2, reg)
        self.assertEqual((d["valid_vertices"], d["missing_vertices"]), (2, 1))
        changed = t2.copy()
        changed[0, 0, 2] = np.nextafter(changed[0, 0, 2], np.float32(10))
        with self.assertRaisesRegex(ValueError, "vertices differ"):
            diagnostic(g, changed, reg)
        t2[0, 1] = 0
        with self.assertRaisesRegex(ValueError, "masks"):
            diagnostic(g, t2, reg)

    @patch("replica_geometry.fetch", return_value=b"wrong calibration")
    def test_hash_fail_closed(self, fetch):
        with self.assertRaisesRegex(ValueError, "Changed geometry"):
            original()
        fetch.assert_called_once()

    def test_pooled_uv(self):
        self.assertEqual(EXTENT, (2130, 3455))
        np.testing.assert_array_equal(np.asarray(SHAPE) * 5, EXTENT)
        # A pooled center is the mean of four native pixel centers in grid units.
        p = np.arange(EXTENT[1])
        centers = (4 * p[:, None] + np.arange(4) + 0.5).mean(1) / 20
        np.testing.assert_allclose(centers, (p + 0.5) / 5)
