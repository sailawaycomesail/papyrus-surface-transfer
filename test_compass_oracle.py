# SPDX-License-Identifier: MIT
import unittest

import numpy as np

from compass_oracle import OPEN, REQUIRED, answer, crop, evaluate, rectangles, supported


class Exhaustive(unittest.TestCase):
    def test_extent(self):
        lattice = (8, 11)
        sizes = ((5, 7), (5, 5), (3, 9), (6, 5), (9, 6))
        for r, c in np.ndindex(lattice):
            truth = {
                (i, j, i + h, j + w)
                for h, w in sizes
                for i in range(8 - h + 1)
                for j in range(11 - w + 1)
                if i < r < i + h - 1 and j < c < j + w - 1
            }
            got = list(rectangles(lattice, (r, c), sizes))
            self.assertEqual(truth, set(got))
            self.assertEqual(len(truth), len(got))

    def test_blocked_corners_and_cells(self):
        flags = np.full((7, 10), REQUIRED, dtype="u1")
        codes = np.full((6, 9), OPEN, dtype="u1")
        r = (0, 1, 5, 8)
        self.assertTrue(supported(flags, codes, r))
        flags[4, 7] = 0
        self.assertFalse(supported(flags, codes, r))
        flags[4, 7] = REQUIRED
        codes[3, 6] = 0
        self.assertFalse(supported(flags, codes, r))
        codes[3, 6] = OPEN
        codes[4, 7] = 0
        self.assertTrue(supported(flags, codes, r))
        self.assertFalse(supported(flags, codes, (0, 1, 5, 11)))

    def test_padded_bounds(self):
        a = np.asarray([[[100, 110, 120], [115, 130, 147.5]]], dtype="f4")
        self.assertEqual(crop(a, (1000, 1000, 1000)), ([76, 81, 95], [80, 80, 64]))
        self.assertEqual(crop(a, (175, 161, 140)), ([76, 81, 95], [80, 80, 64]))
        self.assertIsNone(crop(a, (174, 161, 140)))
        self.assertIsNone(crop(a - 80, (175, 161, 140)))
        self.assertIsNone(crop(a * 100, (10**6,) * 3))

    def test_size_and_product_limits_are_independent(self):
        def box(dx, dy, dz):
            a = np.array([[[100] * 3, [100 + dx, 100 + dy, 100 + dz]]], dtype="f4")
            return crop(a, [1000] * 3)

        self.assertEqual(box(591, 1, 1)[1], [64, 64, 640])
        self.assertIsNone(box(592, 1, 1))
        self.assertEqual(box(463, 463, 207)[1], [256, 512, 512])
        self.assertIsNone(box(463, 463, 208))


def plane(h=17, w=17, step=2):
    y, x = np.indices((h, w))
    xyz = np.stack(
        (100 + x * step, 120 + y * step, np.full_like(y, 140)), axis=2
    ).astype("f4")
    f = np.full((h, w), REQUIRED, dtype="u1")
    c = np.full((h - 1, w - 1), OPEN, dtype="u1")
    return xyz, f, c, [4096, 4096, 4096]


class Oracle(unittest.TestCase):
    def test_edge_and_size(self):
        self.assertIsNone(answer(*plane(), [1, 1]))
        self.assertEqual(answer(*plane(), [2, 2]), [4, 5, 5])
        self.assertEqual(answer(*plane(9, 9), [4, 4]), [3, 4, 4])
        self.assertEqual(answer(*plane(7, 7), [4, 4]), [2, 3, 3])
        self.assertIsNone(answer(*plane(6, 7), [3, 3]))
        self.assertEqual(answer(*plane(step=100), [8, 8]), [2, 8, 8])

    def test_ties_and_barriers(self):
        xyz, flags, codes, extent = plane()
        q = [8, 8]
        self.assertEqual(answer(xyz, flags, codes, extent, q), [4, 8, 8])
        flags[3, 3] = 0
        self.assertEqual(answer(xyz, flags, codes, extent, q), [4, 8, 9])
        flags[3, 3] = REQUIRED
        codes[12, 12] = 0
        self.assertEqual(answer(xyz, flags, codes, extent, q), [4, 7, 8])
        flags[8, 8] = 0
        self.assertIsNone(answer(xyz, flags, codes, extent, q))

    def test_query_type(self):
        for bad in [[1.1, 2], [True, 2], [-1, 4], [4, 17], [0], None]:
            with self.assertRaises(ValueError):
                answer(*plane(), bad)

    def test_audit_and_refusal_do_not_change_placement(self):
        xyz, f, c, dims = plane()

        def load(sample, segment, cells):
            return (
                {
                    "sample": sample,
                    "segment": segment,
                    "scale": [0.05, 0.05],
                    "target": "test",
                    "patch": {"start_rc": [0, 1]},
                },
                xyz,
                f,
                c,
            )

        doc = {
            "rows": [
                {"sample": "p", "segment": "s", "queries": [[8, 8], [1, 1], [8, 8]]}
            ]
        }

        def run():
            return evaluate(
                doc,
                loader=load,
                dimensions={"p": {"shape_zyx": dims, "volume": "test"}},
            )

        answers, audit = run()
        self.assertEqual(answers["rows"][0]["answers"], [[4, 8, 8], None, [4, 8, 8]])
        self.assertNotIn("answers", doc["rows"][0])
        self.assertEqual(audit["placement_failures"], [])
        self.assertFalse(any(audit["brush_refusals"].values()))
        xyz[..., 1] = 120
        xyz[..., 2] = np.arange(17)[:, None] * 0.25 + 140
        repeated, blocked = run()
        self.assertEqual(repeated, answers)
        self.assertEqual(blocked["placement_failures"], [])
        for cases in blocked["brush_refusals"].values():
            self.assertEqual(len(cases), 2)
            self.assertIn("reversed", cases[0]["reason"])


if __name__ == "__main__":
    unittest.main()
