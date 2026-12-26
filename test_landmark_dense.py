# SPDX-License-Identifier: MIT
"""Dense atlas checks with analytic meshes and published rejection tables."""

import json
import unittest

import landmark_dense as d
import landmark_map as m
import numpy as np
from test_landmark_map import box, plane, simple_map


class DenseTests(unittest.TestCase):
    def test_offset_convention_and_nonplanar_splits(self):
        rc, w = d.offsets()
        np.testing.assert_array_equal(rc[0, 0], [0.025, 0.025])
        np.testing.assert_array_equal(rc[-1, -1], [0.975, 0.975])
        np.testing.assert_allclose(w.sum(-1), 1)
        self.assertGreaterEqual(w.min(), -1e-15)
        # A unit lift at bottom right gives analytically different heights.
        z = w @ np.array([0, 0, 1, 0])
        self.assertAlmostEqual(z[0, 11, 13], 0.575)
        self.assertAlmostEqual(z[1, 11, 13], 0.25)
        self.assertAlmostEqual(z[1, 0, 0], 0)
        identity = w @ np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
        np.testing.assert_allclose(identity[0], rc)
        np.testing.assert_allclose(identity[1], rc)

    def test_five_sites_can_miss_a_bend(self):
        # Endpoints and the center coincide exactly. A ridge runs along
        # the near edge of the higher-resolution submission mesh.
        submission = plane(3, 3)
        historical = submission[::2, ::2].copy()
        submission[0, 1, 2] += 5
        grid = simple_map(historical, submission)
        self.assertEqual(grid["codes"].item(), 0)
        r = d.audit(submission, historical, grid["accepted"], [box()])
        self.assertEqual(len(r["accepted"]), 0)
        self.assertTrue(((r["codes"] & 4) != 0).any())
        self.assertTrue(((r["codes"] & 8) != 0).any())
        self.assertTrue(((r["codes"] & 16) != 0).any())
        self.assertFalse(r["codes"][:, :, -1].any())

    def test_same_cell_preserves_each_membership_and_strict_inset(self):
        grid = plane(2, 2)
        members = np.array([[0, 0, 1], [0, 0, 2]], np.int32)
        boxes = [box(), box(2, (-0.4999, -0.4999, 21, 21))]
        # Deliberately inject a second membership only for the boundary test.
        a = d.audit(grid, grid, members, boxes, batch=1)
        self.assertEqual(a["cells"].shape, (1, 2))
        self.assertFalse(a["codes"].any())
        self.assertFalse(a["failures"][0].any())
        np.testing.assert_array_equal(a["failures"][1, :, 0, :], 1024)
        np.testing.assert_array_equal(a["failures"][1, :, :, 0], 1024)
        np.testing.assert_array_equal(a["failures"][1, :, 1:, 1:], 0)
        np.testing.assert_array_equal(a["accepted"], [[0, 0, 1]])
        doc = d.summary(a, boxes)
        self.assertEqual(doc["accepted_cells"], 1)
        self.assertEqual(doc["accepted_memberships"], 1)
        self.assertEqual(doc["rows"][1]["failed"], [39, 39])

    def test_exact_inset_boundary(self):
        codes = np.zeros((1, 2, 1, 1), np.uint16)
        uv = np.full((1, 2, 1, 1, 2, 2), 0.125)
        # Coordinates 2.5,2.5 exactly. One raw pixel from the left edge.
        result = d.check_inset(codes, uv, [[1.5, 1, 20, 20]])
        np.testing.assert_array_equal(result, 1024)

    def test_published_denominators_and_every_site(self):
        folder = m.RESULTS
        doc = json.loads((folder / "dense.json").read_bytes())
        addresses = json.loads(
            m.local_source.checked(folder / "cells.json", d.CELLS_PIN)
        )
        with np.load(folder / "dense.npz", allow_pickle=False) as f:
            data = dict(f)
        np.testing.assert_array_equal(data["members"], addresses["accepted"])
        cells, index = np.unique(data["members"][:, :2], axis=0, return_inverse=True)
        np.testing.assert_array_equal(cells, data["cells"])
        np.testing.assert_array_equal(
            data["failures"] & 1023, data["codes"][index.ravel()]
        )
        keep = np.all(data["failures"] == 0, axis=(1, 2, 3))
        np.testing.assert_array_equal(data["members"][keep], data["accepted"])
        self.assertEqual(data["codes"].shape, (1332, 2, 20, 20))
        self.assertEqual(len(np.unique(data["accepted"][:, :2], axis=0)), 1097)
        self.assertEqual(d.summary(data, addresses["boxes"]), doc)
        self.assertEqual(
            doc["geometry"]["splits"]["nw_se"]["any"], {"cells": 178, "sites": 6132}
        )
        self.assertEqual(
            doc["geometry"]["splits"]["ne_sw"]["any"], {"cells": 195, "sites": 8597}
        )


if __name__ == "__main__":
    unittest.main()
