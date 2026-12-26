# SPDX-License-Identifier: MIT
import unittest
import numpy as np

import contrast_catalog as catalog
import contrast_census as census
import contrast_probe as probe
import fieldmap_index as index
import fine_reader as raw


class CatalogTests(unittest.TestCase):
    def test_inventory(self):
        info, rows = catalog.inventory()
        self.assertEqual(len(rows), 397)
        self.assertEqual(
            info["all"],
            {
                "fields": 59682,
                "some_known": 16224,
                "all_known": 266,
                "flat_present": 257,
                "variation_throughout": 140,
                "flat_with_center_varying": 165,
                "flat_with_center_unknown": 56,
            },
        )
        self.assertEqual(info["constant_addresses"], 38)
        self.assertEqual(info["by_segment"]["20250904233748"]["flat_present"], 7)

    def test_complete_only(self):
        np.testing.assert_array_equal(
            catalog.coverage(
                np.array([[127, 127, 127], [66, 66, 66]]), {raw._key((0, 0, 0)): None}
            ),
            [False, True],
        )
        self.assertEqual(
            catalog.measure(np.array([1, -1]), np.array([True, False]))[0], "unresolved"
        )
        self.assertEqual(
            catalog.measure(np.array([-1, 0]), np.array([True, False]))[0],
            "flat present",
        )
        self.assertEqual(
            catalog.measure(np.array([1, 1]), np.array([True, False]))[0],
            "variation throughout",
        )

    def test_address_beyond_last_record(self):
        p = np.array([[20, 10, 12], [55, 56, 57]])
        np.testing.assert_array_equal(
            catalog.slots(
                [[1, 2, 3], [20, 10, 12], [30, 30, 30], [55, 56, 57], [60, 61, 63]], p
            ),
            [-1, 0, -1, 1, -1],
        )

    def test_all_census_addresses(self):
        pos, cubes = catalog.read()
        data, ref, _ = census.load()
        found = catalog.slots([d["zyx"] for d in data["addresses"]], pos)
        self.assertTrue((found >= 0).all())
        np.testing.assert_array_equal(ref, cubes[found])

    def test_scalar_rounding(self):
        table = index.load()
        for seg in index.SEGMENTS:
            rc, pts = catalog.candidates(table, seg)
            for i in (0, len(rc) // 2, -1):
                _, literal = probe.layout(seg, rc[i].tolist())
                np.testing.assert_array_equal(literal, pts[i])

    def test_partial_positive(self):
        record = catalog.lookup("20250904233748", [136, 52])
        self.assertEqual(record["flat"], 2)
        self.assertEqual(record["controls"][12]["status"], "varying")
        self.assertEqual(record["status"], "flat present")
        self.assertTrue(
            all(
                v["range"] == [31, 31]
                for v in record["controls"]
                if v["status"] == "flat"
            )
        )
        self.assertTrue(
            all(
                v["cube_index"] is None and v["range"] is None
                for v in record["controls"]
                if v["status"] == "unknown"
            )
        )

    def test_reject_outside_grid(self):
        with self.assertRaises(ValueError):
            catalog.lookup("20250511003658", [-1, 78])


if __name__ == "__main__":
    unittest.main()
