"""Synthetic checks for complete-context overlap on a sparse field mosaic."""

import unittest
from itertools import product

import numpy as np

from nine_overlap import assemble, combine, windows


def _taper():
    a = np.hanning(128)
    return np.maximum(np.outer(a, a) / a.max() ** 2, 0.001).astype("f4")


def _complete(origins):
    """Dense occupancy oracle independent of quadrant addressing."""
    h = max(r for r, _ in origins) + 128
    w = max(c for _, c in origins) + 128
    seen = np.zeros((h, w), bool)
    for r, c in origins:
        seen[r : r + 128, c : c + 128] = True
    return [
        (r, c)
        for r in range(0, h - 127, 64)
        for c in range(0, w - 127, 64)
        if seen[r : r + 128, c : c + 128].all()
    ]


class CompleteContexts(unittest.TestCase):
    def test_every_partial_two_by_three_mosaic(self):
        sites = list(product((128, 256), (256, 384, 512)))
        for occupancy in range(1, 1 << len(sites)):
            origins = [
                rc for j, rc in enumerate(reversed(sites)) if occupancy & (1 << j)
            ]
            actual = windows(origins)
            self.assertEqual(list(actual), _complete(origins))
            for i, rc in enumerate(origins):
                self.assertEqual(
                    actual[rc], [(i, 0, 0), (i, 0, 64), (i, 64, 0), (i, 64, 64)]
                )
        # Diagonal neighbors alone cannot supply a center window.
        self.assertEqual(list(windows([(0, 0), (128, 128)])), [(0, 0), (128, 128)])
        self.assertEqual(list(windows([(256, 0), (0, 0)])), [(0, 0), (256, 0)])

    def test_four_quadrants_and_no_padding(self):
        # Shuffle the input order and use distinct samples in every channel.
        origins = [(256, 512), (128, 384), (256, 384), (128, 512)]
        rng = np.random.default_rng(819)
        canvas = rng.integers(1, 256, (3, 5, 256, 256), dtype=np.uint8)
        ct = [canvas[..., r - 128 : r, c - 384 : c - 256] for r, c in origins]
        roster = windows(origins)
        self.assertEqual(len(roster), 9)
        self.assertEqual(
            roster[192, 448], [(1, 64, 64), (3, 64, 0), (2, 0, 64), (0, 0, 0)]
        )
        for (r, c), parts in roster.items():
            block = assemble(ct, parts)
            self.assertTrue(block.all())
            np.testing.assert_array_equal(
                block, canvas[..., r - 128 : r, c - 384 : c - 256]
            )
        # Removing just one parent removes the intersection and both incident bridges.
        self.assertEqual(len(windows(origins[1:])), 5)
        self.assertNotIn((192, 448), windows(origins[1:]))

    def test_integer_origins(self):
        self.assertEqual(windows([[0, 128]]), windows([(np.int64(0), np.int32(128))]))
        for value in (False, np.bool_(False), 0.0, np.float32(128)):
            with self.assertRaises(ValueError):
                windows([(0, value)])
        for bad in ([(0,)], [(0, 128, 0)], [(0, 0), [0, 0]]):
            with self.assertRaises(ValueError):
                windows(bad)

    def test_malformed_inputs(self):
        for origins in ([], [(0, 0), (0, 0)], [(64, 0)], [(0, -128)], [(0, 1)]):
            with self.assertRaises(ValueError):
                windows(origins)
        tile = np.ones((2, 128, 128), np.uint8)
        for n in (3, 5):
            with self.assertRaises(ValueError):
                assemble([tile], [(0, 0, 0)] * n)


class WeightedPooling(unittest.TestCase):
    def test_dense_independent_sum_irregular_edges_and_exact_ties(self):
        origins = [
            (256, 384),
            (128, 128),
            (256, 128),
            (128, 384),
            (128, 256),
            (256, 256),
            (384, 128),
            (640, 384),
        ]
        taper = _taper()
        keys = _complete(origins)
        gy, gx = np.indices((128, 128))
        valid = np.ones((len(origins), 4, 128, 128), bool)
        valid[:, 1] = (gy + 3 * gx) % 5 != 0
        valid[:, 2] = gy <= gx
        valid[1, 3] = False
        valid[3, 3, 64, 64] = False
        rng = np.random.default_rng(103)
        tiles = {}
        # Build a materialized global mosaic in float64. Handle holes only when
        # reading a parent, separately from the per-window weighted sums.
        total = np.zeros((4, 768, 512), np.float64)
        mass = np.zeros((768, 512), np.float64)
        count = np.zeros_like(mass, dtype="u1")
        for j, (r, c) in enumerate(reversed(keys)):
            x = rng.random((4, 128, 128), dtype=np.float32)
            x[0] = (j + 1) / (len(keys) + 1)
            x[1] = (2 * gy + gx) / 381
            x[2] = 0.5
            tiles[r, c] = x
            total[:, r : r + 128, c : c + 128] += x.astype(float) * taper
            mass[r : r + 128, c : c + 128] += taper
            count[r : r + 128, c : c + 128] += 1
        result, hits = combine(origins, valid, tiles, taper)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(hits.dtype, np.uint8)
        self.assertEqual(set(np.unique(hits)), {1, 2, 3, 4})
        for i, (r, c) in enumerate(origins):
            box = np.s_[r : r + 128, c : c + 128]
            expected = total[:, r : r + 128, c : c + 128] / mass[box]
            np.testing.assert_array_equal(hits[i], count[box])
            np.testing.assert_allclose(
                result[i], np.where(valid[i], expected, 0), rtol=0, atol=2.5e-7
            )
        self.assertTrue((result[~valid] == 0).all())
        self.assertTrue((result[:, 2][valid[:, 2]] == 0.5).all())
        self.assertTrue((hits[-1] == 1).all())

    def test_hand_merge_at_join_and_outer_boundary(self):
        origins = [(0, 0), (0, 128)]
        taper = np.ones((128, 128), np.float32)
        # Unequal local weights in the same global column.
        taper[:, 64:] = 3
        tiles = {
            (0, c): np.full((1, 128, 128), p, np.float32)
            for c, p in [(128, 1.0), (64, 0.5), (0, 0.0)]
        }
        valid = np.ones((2, 1, 128, 128), bool)
        score, count = combine(origins, valid, tiles, taper)
        np.testing.assert_array_equal(
            np.hstack(score[:, 0])[:, ::64], np.tile([0.0, 0.125, 0.625, 1.0], (128, 1))
        )
        np.testing.assert_array_equal(
            np.hstack(count)[:, ::64], np.tile([1, 2, 2, 1], (128, 1))
        )

    def test_unsigned_coordinates_do_not_wrap_at_the_last_parent(self):
        keys = [(0, 0), (0, 64), (0, 128)]
        gate = np.ones((2, 1, 128, 128), bool)
        marks = {
            k: np.full((1, 128, 128), i / 2, np.float32) for i, k in enumerate(keys)
        }
        for dtype in (np.uint8, np.uint16, np.uint64):
            origins = np.array([(0, 0), (0, 128)], dtype=dtype)
            with np.errstate(over="raise"):
                self.assertEqual(list(windows(origins)), keys)
                score, hits = combine(
                    origins, gate, marks, np.ones((128, 128), np.float32)
                )
            np.testing.assert_array_equal(
                np.hstack(hits)[:, ::64], np.tile([1, 2, 2, 1], (128, 1))
            )
            np.testing.assert_array_equal(
                np.hstack(score[:, 0])[:, ::64], np.tile([0, 0.25, 0.75, 1], (128, 1))
            )

    def test_complete_roster_and_shape_contract(self):
        origins = [(0, 0), (128, 0)]
        valid = np.ones((2, 2, 128, 128), bool)
        x = np.ones((2, 128, 128), np.float32)
        tiles = {k: x for k in [(0, 0), (64, 0), (128, 0)]}
        for invalid in (
            valid[:1],
            valid[:, :0],
            valid[:, :, :, 1:],
            valid[0],
            valid.astype(np.uint8),
        ):
            with self.assertRaises(ValueError):
                combine(origins, invalid, tiles, _taper())
        for maps in (
            {(0, 0): x, (128, 0): x},
            tiles | {(0, 32): x},
            tiles | {(0, 0): x[:1]},
            tiles | {(0, 0): x[:, 1:]},
            tiles | {(0, 0): x.astype(float)},
        ):
            with self.assertRaises(ValueError):
                combine(origins, valid, maps, _taper())

    def test_invalid_probabilities_weights_and_reference(self):
        a = np.ones((1, 2, 128, 128), bool)
        x = np.full((2, 128, 128), 0.5, np.float32)
        for bad in (np.nan, np.inf, -0.1, 1.1):
            bad_view = x.copy()
            bad_view[1, 0, 0] = bad
            with self.assertRaises(ValueError):
                combine([(0, 0)], a, {(0, 0): bad_view}, _taper())
        for key in ("no_reference", "no_weight", "missing_scores", "wrong_dtype"):
            gate, taper, values = a.copy(), _taper(), x.copy()
            if key == "no_reference":
                gate[0, 0, 0, 0] = False
            elif key == "no_weight":
                taper[0, 0] = 0
            elif key == "missing_scores":
                values[1] = np.nan
            else:
                values = values.astype(float)
            with self.assertRaises(ValueError):
                combine([(0, 0)], gate, {(0, 0): values}, taper)
