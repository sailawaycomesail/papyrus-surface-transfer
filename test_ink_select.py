"""Selection replay uses no CT, class labels or remote services."""

import unittest
from unittest.mock import patch

import numpy as np
from ink import sampling_points
from ink_select import (
    apply_blank_veto,
    candidates,
    constraints,
    footprint,
    qualified,
    replay,
)
from ink_split import OUT, actual_chunks, read


class InkSelectionTests(unittest.TestCase):
    def test_complete_half_supervised_windows(self):
        mask = np.zeros((145, 151), bool)
        mask[:64] = True
        self.assertEqual(list(qualified(mask)), [([0, 0], 8192), ([0, 16], 8192)])
        mask[0, 0] = False
        self.assertEqual(list(qualified(mask)), [([0, 16], 8192)])

    def test_footprint_matches_full_depth_on_sloped_surface(self):
        y, x = np.mgrid[:9, :9]
        grid = np.stack((20 * x + 190, 20 * y + 195, 130 + 0.04 * x * y), axis=-1)
        origin = (18, 10)
        self.assertEqual(
            footprint(grid, origin), actual_chunks(sampling_points(grid, origin))
        )

    def test_implicit_blank_projection(self):
        rows = [
            [0, 0, 0, 8192, [], [], [[1, 2, 3]]],
            [0, 0, 128, 8192, [], [], [[2, 3, 4]]],
        ]
        ledger = {
            "candidate_count": 2,
            "union_chunk_count": 2,
            "possible_blank_chunks_zyx": [[2, 3, 4]],
        }
        self.assertEqual(apply_blank_veto(rows, ledger), rows[:1])
        ledger["possible_blank_chunks_zyx"] = [[0, 0, 0]]
        with self.assertRaises(ValueError):
            apply_blank_veto(rows, ledger)

    def test_three_conflicts_and_strict_twelve_voxel_gap(self):
        # Against row zero, conflict by CT, shared native tile, then padded box.
        rows = [
            [0, 0, 0, 8192, [0] * 3, [100] * 3, [[1, 2, 3]]],
            [1, 0, 0, 8192, [300] * 3, [400] * 3, [[1, 2, 3]]],
            [0, 0, 16, 8192, [600] * 3, [700] * 3, [[3, 4, 5]]],
            [2, 0, 0, 8192, [112] * 3, [140] * 3, [[4, 5, 6]]],
            [3, 0, 0, 8192, [113] * 3, [140] * 3, [[5, 6, 7]]],
        ]
        mat = constraints(rows)
        self.assertEqual(
            [bool(np.any(mat[:, [0, j]].sum(axis=1) > 1)) for j in range(1, 5)],
            [True, True, True, False],
        )

    @patch(
        "socket.socket.connect", side_effect=AssertionError("Unexpected network access")
    )
    def test_replay_frozen_maximum(self, _):
        rows = candidates()
        self.assertEqual(
            np.bincount([r[0] for r in rows]).tolist(), [1103, 20, 639, 13, 595]
        )
        test = read(OUT / "test.json")
        self.assertEqual(sum(x["n_supervised"] for x in test), 825681)
        maximum, _ = replay(rows, test)
        self.assertEqual(maximum, 59)
